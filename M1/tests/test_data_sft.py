"""Unit and integration tests for M1 HF data ingestion, sequence packing, and SFT masking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from M1.configs.debug_config import get_debug_config
from M1.data import (
    PretrainBatchProvider,
    SFTBatchProvider,
    build_sft_example,
    pack_pretrain_tokens,
    pack_sft_examples,
    tokenize_pretrain_jsonl,
    tokenize_sft_jsonl,
)
from M1.data.prepare_hf_data import prepare_pretrain_records, prepare_sft_records
from M1.data.tokenize_datasets import train_or_load_tokenizer
from M1.model import M1Transformer
from M1.training.checkpoint import CheckpointManager
from M1.training.train_sft import run_sft_training
from M1.training.trainer import Trainer, validate_batch


def test_hf_record_prep_tokenization_and_pretrain_packing(tmp_path: Path) -> None:
    raw_pretrain = [
        {"id": f"p_{i}", "language": "Python", "code": f"def add_{i}(a, b):\n    return a + b + {i}\n"}
        for i in range(40)
    ] + [
        {"id": "skip_js", "language": "JavaScript", "code": "function f() { return 1; }"}
    ]
    pre_stats = prepare_pretrain_records(
        raw_pretrain,
        output_dir=tmp_path / "raw_pre",
        text_field="code",
        language_filter="python",
        val_ratio=0.2,
    )
    assert pre_stats["train_docs"] + pre_stats["val_docs"] == 40
    assert pre_stats["skipped"] == 1

    tok_dir = tmp_path / "tok"
    tok = train_or_load_tokenizer(
        tokenizer_dir=tok_dir,
        corpus_jsonl=[pre_stats["train_path"]],
        vocab_size=320,
    )
    tok_stats = tokenize_pretrain_jsonl(
        pre_stats["train_path"], tok, tmp_path / "pre_tok.jsonl"
    )
    assert tok_stats["docs"] == pre_stats["train_docs"]

    npy_path = tmp_path / "pretrain.npy"
    pack_stats = pack_pretrain_tokens(tmp_path / "pre_tok.jsonl", npy_path, vocab_size=tok.vocab_size)
    arr = np.load(npy_path)
    assert arr.dtype == np.uint16
    assert int(arr.size) == pack_stats["tokens"]

    provider = PretrainBatchProvider.from_file(npy_path, batch_size=2, seq_len=32, seed=42)
    b = provider()
    assert b["input_ids"].shape == (2, 32)


def test_sft_prompt_masking_minus_100_loss_exactness(tmp_path: Path) -> None:
    cfg = get_debug_config(vocab_size=320, context_length=64)
    model = M1Transformer(cfg)
    model.eval()

    prompt_ids = [2, 10, 20, 30, 40]
    response_ids = [50, 60, 70, 3]  # ends with eos_id=3
    built = build_sft_example(prompt_ids, response_ids, context_length=64, eos_id=3)
    assert built is not None
    inp, lbl = built
    assert inp == prompt_ids + response_ids
    assert lbl[: len(prompt_ids)] == [-100] * len(prompt_ids)
    assert lbl[len(prompt_ids) :] == response_ids

    x = torch.tensor([inp], dtype=torch.long)
    y = torch.tensor([lbl], dtype=torch.long)
    out = model(x, labels=y)
    assert out.loss is not None

    # Verify loss is computed ONLY over the 4 response tokens (50, 60, 70, 3)
    # predicted at indices len(prompt_ids)-1 .. len(inp)-2
    with torch.no_grad():
        logits = out.logits
        start = len(prompt_ids) - 1
        resp_logits = logits[0, start:-1, :].float()
        resp_targets = torch.tensor(response_ids, dtype=torch.long)
        manual_loss = F.cross_entropy(resp_logits, resp_targets)
    assert torch.allclose(out.loss, manual_loss, atol=1e-6)


def test_sft_end_to_end_pipeline_and_training(tmp_path: Path) -> None:
    sft_rows = [
        {
            "id": f"sft_{i}",
            "instruction": f"Write a Python function fn_{i} returning {i}.",
            "input": "",
            "output": f"def fn_{i}():\n    return {i}\n",
        }
        for i in range(30)
    ]
    sft_stats = prepare_sft_records(sft_rows, output_dir=tmp_path / "raw_sft", val_ratio=0.1)
    assert sft_stats["train_examples"] + sft_stats["val_examples"] == 30

    tok = train_or_load_tokenizer(
        tokenizer_dir=tmp_path / "tok_sft",
        corpus_jsonl=[sft_stats["train_path"]],
        vocab_size=320,
    )
    tokenize_sft_jsonl(sft_stats["train_path"], tok, tmp_path / "sft_train_tok.jsonl")
    tokenize_sft_jsonl(sft_stats["val_path"], tok, tmp_path / "sft_val_tok.jsonl")

    train_pt = tmp_path / "sft_train.pt"
    val_pt = tmp_path / "sft_val.pt"
    pack_stats = pack_sft_examples(
        tmp_path / "sft_train_tok.jsonl",
        train_pt,
        context_length=128,
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
        pack=True,
    )
    pack_sft_examples(
        tmp_path / "sft_val_tok.jsonl",
        val_pt,
        context_length=128,
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
        pack=False,
    )
    assert pack_stats["supervised_tokens"] > 0

    provider = SFTBatchProvider.from_pt(train_pt, batch_size=2, seed=42)
    sample = provider()
    validate_batch(sample, context_length=128, vocab_size=tok.vocab_size)
    assert (sample["labels"] == -100).any()
    assert (sample["labels"] >= 0).any()

    # Save a base debug checkpoint first, then run SFT from it
    cfg_base = get_debug_config(
        vocab_size=tok.vocab_size,
        context_length=128,
        checkpoint_dir=str(tmp_path / "base_ckpt"),
        log_dir=str(tmp_path / "base_log"),
    )
    base_model = M1Transformer(cfg_base)
    base_mgr = CheckpointManager(cfg_base, tokenizer=tok)
    base_trainer = Trainer(cfg_base, base_model, train_provider=provider)
    base_mgr.save(base_trainer, step=0, val_loss=5.0, save_periodic=False)

    cfg_sft = get_debug_config(
        vocab_size=tok.vocab_size,
        context_length=128,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=3,
        max_steps=20,
        eval_interval=10,
        checkpoint_interval=10,
        log_interval=10,
        micro_batch_size=2,
        gradient_accumulation_steps=1,
        checkpoint_dir=str(tmp_path / "sft_ckpt"),
        log_dir=str(tmp_path / "sft_log"),
    )
    sft_trainer = run_sft_training(
        cfg=cfg_sft,
        train_pt=train_pt,
        val_pt=val_pt,
        base_checkpoint=base_mgr.best_dir,
        tokenizer_dir=tmp_path / "tok_sft",
    )
    assert len(sft_trainer.history) == 20
    assert sft_trainer.history[-1].train_loss < sft_trainer.history[0].train_loss
    assert (tmp_path / "sft_ckpt" / "best" / "model_state.pt").exists()


def test_colab_notebook_valid_json() -> None:
    nb_path = Path("notebooks/M1_Colab_T4_Training.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
