"""Supervised Fine-Tuning (SFT) script for M1 with -100 prompt masking."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from M1.configs.debug_config import get_debug_config
from M1.configs.m1_config import M1Config, get_m1_config
from M1.data.sft_batch_provider import SFTBatchProvider
from M1.model.transformer import M1Transformer
from M1.parameter_count import format_parameter_report
from M1.tokenizer.tokenizer import M1Tokenizer
from M1.training.checkpoint import CheckpointManager, validate_checkpoint_compatibility
from M1.training.memory import detect_hardware, recommend_t4_settings
from M1.training.precision import select_device
from M1.training.trainer import Trainer, set_seed


def run_sft_training(
    cfg: M1Config,
    train_pt: str | Path,
    val_pt: str | Path | None = None,
    base_checkpoint: str | Path | None = None,
    resume_checkpoint: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> Trainer:
    """Run Supervised Fine-Tuning with prompt tokens masked as -100."""
    set_seed(cfg.seed)
    target_device = device or select_device()

    tok_path: Path | None = Path(tokenizer_dir) if tokenizer_dir is not None else None
    if tok_path is None and base_checkpoint is not None:
        cand = Path(base_checkpoint) / "tokenizer"
        if cand.exists():
            tok_path = cand
    if tok_path is None and resume_checkpoint is not None:
        cand = Path(resume_checkpoint) / "tokenizer"
        if cand.exists():
            tok_path = cand
    tokenizer = M1Tokenizer.load(tok_path) if tok_path is not None and tok_path.exists() else None

    model = M1Transformer(cfg)
    if base_checkpoint is not None and resume_checkpoint is None:
        ckpt_dir = Path(base_checkpoint)
        validate_checkpoint_compatibility(
            ckpt_dir, cfg, tokenizer.metadata() if tokenizer is not None else None
        )
        state = torch.load(ckpt_dir / "model_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"[train_sft] Loaded pretrained weights from {ckpt_dir}")

    train_provider = SFTBatchProvider.from_pt(
        train_pt, batch_size=cfg.micro_batch_size, seed=cfg.seed, shuffle=True
    )
    val_provider = (
        SFTBatchProvider.from_pt(
            val_pt, batch_size=cfg.micro_batch_size, seed=cfg.seed + 1, shuffle=False
        )
        if val_pt is not None
        else None
    )

    ckpt_mgr = CheckpointManager(cfg, tokenizer=tokenizer)
    trainer = Trainer(
        cfg=cfg,
        model=model,
        train_provider=train_provider,
        val_provider=val_provider,
        device=target_device,
        checkpoint_hook=lambda tr, st, vl: ckpt_mgr.save(tr, st, vl, save_periodic=True),
    )

    if resume_checkpoint is not None:
        res_dir = ckpt_mgr.latest_dir if str(resume_checkpoint) == "latest" else Path(resume_checkpoint)
        ckpt_mgr.load_into_trainer(trainer, res_dir)

    trainer.train(max_steps=cfg.max_steps)
    return trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised Fine-Tuning (SFT) for M1 Python LLM.")
    parser.add_argument("--mode", choices=["M1", "DEBUG"], default="M1")
    parser.add_argument("--sft-train-pt", type=str, required=True, help="Packed SFT train .pt file.")
    parser.add_argument("--sft-val-pt", type=str, default=None, help="Optional packed SFT val .pt file.")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Pretrained M1 checkpoint dir.")
    parser.add_argument("--resume", type=str, default=None, help="Resume SFT from checkpoint dir or 'latest'.")
    parser.add_argument("--tokenizer-dir", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/M1_SFT")
    parser.add_argument("--log-dir", type=str, default="logs/M1_SFT")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--checkpoint-interval", type=int, default=200)
    parser.add_argument("--log-interval", type=int, default=10)
    args = parser.parse_args()

    cfg: M1Config = get_m1_config() if args.mode == "M1" else get_debug_config()
    cfg.learning_rate = args.lr
    cfg.min_learning_rate = args.min_lr
    cfg.max_steps = args.steps
    cfg.warmup_steps = args.warmup_steps
    cfg.checkpoint_dir = args.checkpoint_dir
    cfg.log_dir = args.log_dir
    cfg.eval_interval = args.eval_interval
    cfg.checkpoint_interval = args.checkpoint_interval
    cfg.log_interval = args.log_interval
    if args.micro_batch is not None:
        cfg.micro_batch_size = args.micro_batch
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = args.grad_accum
    if args.precision is not None:
        cfg.precision = args.precision
    cfg.validate()

    device = select_device()
    specs = detect_hardware(device)
    print(f"[hardware] {specs}")
    print(f"[hardware] Recommended conservative settings: {recommend_t4_settings(cfg, specs)}")
    print(format_parameter_report(cfg))

    run_sft_training(
        cfg=cfg,
        train_pt=args.sft_train_pt,
        val_pt=args.sft_val_pt,
        base_checkpoint=args.base_checkpoint,
        resume_checkpoint=args.resume,
        tokenizer_dir=args.tokenizer_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
