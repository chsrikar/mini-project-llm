"""Unit tests for M1 CheckpointManager (save, reload, resume, best guard, compatibility)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from M1.configs.debug_config import get_debug_config
from M1.model import M1Transformer
from M1.tokenizer.train_tokenizer import train_tokenizer_from_iterator
from M1.training import (
    CheckpointManager,
    Trainer,
    load_model_from_checkpoint,
    set_seed,
)


def test_checkpoint_save_best_guard_and_periodic_pruning(tmp_path: Path) -> None:
    set_seed(10)
    cfg = get_debug_config(
        vocab_size=300,
        checkpoint_dir=str(tmp_path / "ckpts" / "DEBUG"),
        log_dir=str(tmp_path / "logs"),
        keep_periodic_checkpoints=2,
        checkpoint_interval=5,
        eval_interval=5,
        log_interval=5,
        max_steps=15,
    )
    tok = train_tokenizer_from_iterator(
        [f"def fn_{i}(x):\n    return x + {i}\n" for i in range(60)],
        vocab_size=300,
        min_frequency=1,
    )
    model = M1Transformer(cfg)
    batch = torch.randint(0, 300, (2, 32))
    trainer = Trainer(cfg, model, train_provider=lambda: {"input_ids": batch, "labels": batch})
    mgr = CheckpointManager(cfg, tokenizer=tok)

    # Save step 5 with val_loss=2.0 -> becomes best
    trainer.step = 5
    mgr.save(trainer, step=5, val_loss=2.0, save_periodic=True)
    assert (mgr.latest_dir / "model_state.pt").exists()
    assert (mgr.best_dir / "model_state.pt").exists()
    assert (mgr.best_dir / "tokenizer" / "tokenizer.json").exists()
    best_meta_1 = json.loads((mgr.best_dir / "metadata.json").read_text(encoding="utf-8"))
    assert best_meta_1["step"] == 5 and best_meta_1["val_loss"] == 2.0

    # Save step 10 with WORSE val_loss=2.5 -> best MUST NOT be overwritten
    trainer.step = 10
    mgr.save(trainer, step=10, val_loss=2.5, save_periodic=True)
    best_meta_2 = json.loads((mgr.best_dir / "metadata.json").read_text(encoding="utf-8"))
    assert best_meta_2["step"] == 5 and best_meta_2["val_loss"] == 2.0
    latest_meta = json.loads((mgr.latest_dir / "metadata.json").read_text(encoding="utf-8"))
    assert latest_meta["step"] == 10

    # Save step 15 -> periodic pruning keeps only last 2 (step_000010, step_000015)
    trainer.step = 15
    mgr.save(trainer, step=15, val_loss=1.2, save_periodic=True)
    periodic_dirs = sorted(p.name for p in mgr.periodic_dir.iterdir() if p.is_dir())
    assert periodic_dirs == ["step_000010", "step_000015"]
    best_meta_3 = json.loads((mgr.best_dir / "metadata.json").read_text(encoding="utf-8"))
    assert best_meta_3["step"] == 15 and best_meta_3["val_loss"] == 1.2

    # Standalone safe loading works
    loaded_model, loaded_cfg, loaded_meta = load_model_from_checkpoint(mgr.best_dir)
    assert loaded_cfg.vocab_size == 300
    assert loaded_meta["step"] == 15
    assert torch.equal(
        loaded_model.tok_embeddings.weight.detach().cpu(),
        model.tok_embeddings.weight.detach().cpu(),
    )


def test_checkpoint_compatibility_validation(tmp_path: Path) -> None:
    set_seed(20)
    cfg = get_debug_config(
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
    )
    model = M1Transformer(cfg)
    batch = torch.randint(0, cfg.vocab_size, (2, 16))
    trainer = Trainer(cfg, model, train_provider=lambda: {"input_ids": batch, "labels": batch})
    mgr = CheckpointManager(cfg, tokenizer_metadata={"tokenizer_sha256": "abc123"})
    trainer.step = 1
    mgr.save(trainer, step=1, val_loss=1.0, save_periodic=False)

    # Architecture mismatch fails loudly
    bad_cfg = get_debug_config(
        hidden_dim=256,
        head_dim=64,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
    )
    bad_model = M1Transformer(bad_cfg)
    bad_trainer = Trainer(bad_cfg, bad_model, train_provider=lambda: {"input_ids": batch, "labels": batch})
    bad_mgr = CheckpointManager(bad_cfg)
    with pytest.raises(ValueError, match="architecture mismatch"):
        bad_mgr.load_into_trainer(bad_trainer, mgr.latest_dir)

    # Tokenizer hash mismatch fails loudly
    mismatch_mgr = CheckpointManager(cfg, tokenizer_metadata={"tokenizer_sha256": "different"})
    with pytest.raises(ValueError, match="Tokenizer mismatch"):
        mismatch_mgr.load_into_trainer(trainer, mgr.latest_dir)


def test_stop_and_resume_exact_parity(tmp_path: Path) -> None:
    def make_provider(vocab_size: int, seed: int):
        g = torch.Generator().manual_seed(seed)

        def _next():
            x = torch.randint(0, vocab_size, (2, 32), generator=g)
            return {"input_ids": x, "labels": x}

        return _next

    # 1) Uninterrupted 20-step run
    set_seed(123)
    cfg_full = get_debug_config(
        max_steps=20,
        warmup_steps=5,
        eval_interval=10,
        log_interval=5,
        checkpoint_interval=10,
        checkpoint_dir=str(tmp_path / "full_ckpt"),
        log_dir=str(tmp_path / "full_log"),
    )
    m_full = M1Transformer(cfg_full)
    t_full = Trainer(
        cfg_full,
        m_full,
        train_provider=make_provider(cfg_full.vocab_size, 999),
        val_provider=make_provider(cfg_full.vocab_size, 888),
    )
    hist_full = t_full.train(max_steps=20, eval_batches=2)

    # 2) Interrupted after 10 steps, then resumed to step 20 in fresh Trainer
    set_seed(123)
    cfg_res = get_debug_config(
        max_steps=20,
        warmup_steps=5,
        eval_interval=10,
        log_interval=5,
        checkpoint_interval=10,
        checkpoint_dir=str(tmp_path / "res_ckpt"),
        log_dir=str(tmp_path / "res_log"),
    )
    m_part1 = M1Transformer(cfg_res)
    mgr = CheckpointManager(cfg_res)
    prov_part1 = make_provider(cfg_res.vocab_size, 999)
    val_part1 = make_provider(cfg_res.vocab_size, 888)
    t_part1 = Trainer(
        cfg_res,
        m_part1,
        train_provider=prov_part1,
        val_provider=val_part1,
        checkpoint_hook=lambda tr, st, vl: mgr.save(tr, st, vl, save_periodic=True),
    )
    t_part1.train(max_steps=10, eval_batches=2)

    # Fresh model, optimizer, scheduler, and trainer resuming from step 10
    m_part2 = M1Transformer(cfg_res)
    t_part2 = Trainer(
        cfg_res,
        m_part2,
        train_provider=prov_part1,
        val_provider=val_part1,
        checkpoint_hook=lambda tr, st, vl: mgr.save(tr, st, vl, save_periodic=True),
    )
    mgr.load_into_trainer(t_part2, mgr.latest_dir)
    assert t_part2.step == 10
    hist_part2 = t_part2.train(max_steps=20, eval_batches=2)

    assert len(hist_part2) == 10
    for m_expected, m_resumed in zip(hist_full[10:], hist_part2):
        assert m_expected.step == m_resumed.step
        assert math.isclose(m_expected.train_loss, m_resumed.train_loss, rel_tol=1e-6, abs_tol=1e-6)
        assert math.isclose(m_expected.lr, m_resumed.lr, rel_tol=1e-9)

    for p1, p2 in zip(m_full.unique_parameters(), m_part2.unique_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)
