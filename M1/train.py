"""Top-level training entrypoint for M1 (with hardware detection, checkpointing, and resume)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from M1.configs.debug_config import get_debug_config
from M1.configs.m1_config import M1Config, get_m1_config
from M1.model.transformer import M1Transformer
from M1.parameter_count import format_parameter_report
from M1.tokenizer.tokenizer import M1Tokenizer
from M1.training.checkpoint import CheckpointManager
from M1.training.memory import (
    detect_hardware,
    profile_training_step_memory,
    recommend_t4_settings,
)
from M1.training.precision import select_device
from M1.training.trainer import BatchProvider, Trainer, set_seed


class PreTokenizedArrayBatchProvider:
    """Minimal batch provider wrapping an externally prepared .npy or .pt token tensor."""

    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
    ) -> None:
        if tokens.ndim != 1 or tokens.numel() <= seq_len:
            raise ValueError(
                f"Expected 1D token array longer than seq_len ({seq_len}), got shape {tuple(tokens.shape)}."
            )
        self.tokens = tokens.long()
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = torch.Generator().manual_seed(seed)

    def __call__(self) -> dict[str, torch.Tensor]:
        max_start = self.tokens.numel() - self.seq_len
        starts = torch.randint(0, max_start, (self.batch_size,), generator=self.rng)
        batch = torch.stack([self.tokens[s : s + self.seq_len] for s in starts])
        return {"input_ids": batch, "labels": batch}


def _load_external_tokens(path: str | Path) -> torch.Tensor:
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p, mmap_mode="r")
        return torch.from_numpy(np.asarray(arr, dtype=np.int64))
    if p.suffix == ".pt":
        obj = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(obj, torch.Tensor):
            raise TypeError(f"Expected Tensor in {p}, got {type(obj)}.")
        return obj.long()
    raise ValueError(f"Unsupported token file extension '{p.suffix}'; expected .npy or .pt.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M1 Python Language Model.")
    parser.add_argument("--mode", choices=["M1", "DEBUG"], default="DEBUG")
    parser.add_argument("--tokens-path", type=str, default=None, help="External .npy or .pt 1D token IDs.")
    parser.add_argument("--val-tokens-path", type=str, default=None, help="Optional external validation .npy/.pt.")
    parser.add_argument("--tokenizer-dir", type=str, default=None, help="Optional tokenizer directory to link with checkpoints.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--log-dir", type=str, default=None, help="Override log directory.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint dir to resume from (or 'latest').")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--profile-memory", action="store_true", help="Run 1-step memory profiler and exit.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Use fixed synthetic batch for smoke test.")
    args = parser.parse_args()

    cfg: M1Config = get_m1_config() if args.mode == "M1" else get_debug_config()
    if args.steps is not None:
        cfg.max_steps = args.steps
    if args.micro_batch is not None:
        cfg.micro_batch_size = args.micro_batch
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = args.grad_accum
    if args.precision is not None:
        cfg.precision = args.precision
    if args.no_grad_ckpt:
        cfg.gradient_checkpointing = False
    if args.checkpoint_dir is not None:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.log_dir is not None:
        cfg.log_dir = args.log_dir
    if args.eval_interval is not None:
        cfg.eval_interval = args.eval_interval
    if args.checkpoint_interval is not None:
        cfg.checkpoint_interval = args.checkpoint_interval
    if args.log_interval is not None:
        cfg.log_interval = args.log_interval
    cfg.validate()

    set_seed(cfg.seed)
    device = select_device()
    specs = detect_hardware(device)
    print(f"[hardware] {specs}")
    print(f"[hardware] Recommended conservative settings: {recommend_t4_settings(cfg, specs)}")
    print(format_parameter_report(cfg))

    tokenizer = M1Tokenizer.load(args.tokenizer_dir) if args.tokenizer_dir else None
    model = M1Transformer(cfg)

    if args.profile_memory:
        model = model.to(device)
        model.set_gradient_checkpointing(cfg.gradient_checkpointing)
        stats = profile_training_step_memory(model, cfg, device)
        print(f"[memory_profile] {stats}")
        return

    if args.tokens_path is not None:
        train_tokens = _load_external_tokens(args.tokens_path)
        train_provider: BatchProvider = PreTokenizedArrayBatchProvider(
            train_tokens, cfg.micro_batch_size, cfg.context_length, seed=cfg.seed
        )
        val_provider: BatchProvider | None = None
        if args.val_tokens_path is not None:
            val_tokens = _load_external_tokens(args.val_tokens_path)
            val_provider = PreTokenizedArrayBatchProvider(
                val_tokens, cfg.micro_batch_size, cfg.context_length, seed=cfg.seed + 1
            )
    elif args.synthetic_smoke:
        fixed = torch.randint(0, cfg.vocab_size, (cfg.micro_batch_size, min(cfg.context_length, 64)))
        train_provider = lambda: {"input_ids": fixed, "labels": fixed}
        val_provider = None
    else:
        raise ValueError("Provide --tokens-path <file.npy|.pt> or --synthetic-smoke (or --profile-memory).")

    ckpt_mgr = CheckpointManager(cfg, tokenizer=tokenizer)
    trainer = Trainer(
        cfg,
        model,
        train_provider=train_provider,
        val_provider=val_provider,
        device=device,
        checkpoint_hook=lambda tr, st, vl: ckpt_mgr.save(tr, st, vl, save_periodic=True),
    )

    if args.resume is not None:
        resume_dir = ckpt_mgr.latest_dir if args.resume == "latest" else Path(args.resume)
        ckpt_mgr.load_into_trainer(trainer, resume_dir)

    trainer.train(max_steps=cfg.max_steps)


if __name__ == "__main__":
    main()
