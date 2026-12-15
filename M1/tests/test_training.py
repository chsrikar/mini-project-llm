"""Unit tests for M1 training engine (optimizer, scheduler, grad accum, clipping, precision, smoke run)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from M1.configs.debug_config import get_debug_config
from M1.model import M1Transformer
from M1.training import (
    Trainer,
    WarmupCosineLRScheduler,
    build_optimizer,
    create_grad_scaler,
    resolve_precision,
    set_seed,
    validate_batch,
)


def test_optimizer_weight_decay_exclusions() -> None:
    cfg = get_debug_config(weight_decay=0.1)
    model = M1Transformer(cfg)
    opt = build_optimizer(model, cfg)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0

    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(model.tok_embeddings.embedding.weight) in no_decay_ids
    assert id(model.final_norm.weight) in no_decay_ids
    assert id(model.layers[0].attn_norm.weight) in no_decay_ids


def test_warmup_cosine_scheduler() -> None:
    p = torch.nn.Parameter(torch.zeros(2, 2))
    opt = torch.optim.AdamW([p], lr=1e-3)
    sched = WarmupCosineLRScheduler(
        optimizer=opt, peak_lr=1e-3, min_lr=1e-4, warmup_steps=4, max_steps=14
    )
    lrs = [sched.get_last_lr()[0]]
    for _ in range(16):
        lrs.append(sched.step())

    assert math.isclose(lrs[0], 2.5e-4, rel_tol=1e-6)
    assert math.isclose(lrs[3], 1e-3, rel_tol=1e-6)
    assert math.isclose(lrs[4], 1e-3, rel_tol=1e-6)
    assert math.isclose(lrs[14], 1e-4, rel_tol=1e-6)
    assert math.isclose(lrs[15], 1e-4, rel_tol=1e-6)

    state = sched.state_dict()
    sched2 = WarmupCosineLRScheduler(opt, peak_lr=1e-3, min_lr=1e-4, warmup_steps=4, max_steps=14)
    sched2.load_state_dict(state)
    assert sched2.current_step == sched.current_step
    assert sched2.get_last_lr() == sched.get_last_lr()


def test_precision_resolution_and_scaler() -> None:
    cpu = torch.device("cpu")
    mode, dtype = resolve_precision("auto", cpu)
    assert mode == "fp32" and dtype == torch.float32
    scaler = create_grad_scaler(mode, cpu)
    assert not scaler.is_enabled()

    # Verify CUDA fp16 scaler config logic
    cuda_dev = torch.device("cuda", 0)
    scaler_cuda = create_grad_scaler("fp16", cuda_dev)
    assert scaler_cuda.is_enabled() == torch.cuda.is_available()


def test_batch_validation_errors() -> None:
    with pytest.raises(KeyError):
        validate_batch({"input_ids": torch.zeros((2, 8), dtype=torch.long)}, 16, 100)
    with pytest.raises(ValueError, match="Shape mismatch"):
        validate_batch(
            {
                "input_ids": torch.zeros((2, 8), dtype=torch.long),
                "labels": torch.zeros((2, 6), dtype=torch.long),
            },
            16,
            100,
        )
    with pytest.raises(ValueError, match="context_length"):
        validate_batch(
            {
                "input_ids": torch.zeros((2, 20), dtype=torch.long),
                "labels": torch.zeros((2, 20), dtype=torch.long),
            },
            16,
            100,
        )


def test_gradient_accumulation_equivalence_and_clipping(tmp_path: Path) -> None:
    set_seed(99)
    cfg_full = get_debug_config(
        micro_batch_size=4,
        gradient_accumulation_steps=1,
        grad_clip=0.5,
        log_dir=str(tmp_path / "full"),
        checkpoint_dir=str(tmp_path / "ckpt_full"),
    )
    cfg_accum = get_debug_config(
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        grad_clip=0.5,
        log_dir=str(tmp_path / "accum"),
        checkpoint_dir=str(tmp_path / "ckpt_accum"),
    )

    m_full = M1Transformer(cfg_full)
    m_accum = M1Transformer(cfg_accum)
    m_accum.load_state_dict(m_full.state_dict())

    x = torch.randint(0, cfg_full.vocab_size, (4, 32))
    micro_batches = [
        {"input_ids": x[:2], "labels": x[:2]},
        {"input_ids": x[2:], "labels": x[2:]},
    ]
    idx = {"i": 0}

    def accum_provider() -> dict[str, torch.Tensor]:
        b = micro_batches[idx["i"] % 2]
        idx["i"] += 1
        return b

    t_full = Trainer(cfg_full, m_full, train_provider=lambda: {"input_ids": x, "labels": x})
    t_accum = Trainer(cfg_accum, m_accum, train_provider=accum_provider)

    met_full = t_full.train_step()
    met_accum = t_accum.train_step()

    assert torch.allclose(
        torch.tensor(met_full.train_loss), torch.tensor(met_accum.train_loss), atol=1e-5
    )
    assert torch.allclose(
        m_full.tok_embeddings.weight, m_accum.tok_embeddings.weight, atol=1e-5
    )


def test_debug_training_run_decreasing_loss(tmp_path: Path) -> None:
    set_seed(7)
    cfg = get_debug_config(
        vocab_size=256,
        hidden_dim=128,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=32,
        intermediate_dim=256,
        context_length=64,
        micro_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=5e-3,
        min_learning_rate=5e-4,
        warmup_steps=5,
        max_steps=60,
        eval_interval=20,
        log_interval=20,
        log_dir=str(tmp_path / "logs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    model = M1Transformer(cfg)
    fixed_batch = torch.randint(0, cfg.vocab_size, (2, 48))
    provider = lambda: {"input_ids": fixed_batch, "labels": fixed_batch}

    trainer = Trainer(cfg, model, train_provider=provider, val_provider=provider)
    history = trainer.train(max_steps=60, eval_batches=2)

    assert len(history) == 60
    assert history[-1].train_loss < 0.1
    assert history[-1].train_loss < history[0].train_loss * 0.05
    assert history[-1].val_loss is not None
    assert (tmp_path / "logs" / "metrics.csv").exists()
    assert (tmp_path / "logs" / "metrics.jsonl").exists()
