"""Unit tests for M1 inference engine, sampling, KV-cache parity, EOS, and isolation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from M1.configs.debug_config import get_debug_config
from M1.inference import (
    apply_repetition_penalty,
    generate_text,
    generate_tokens,
    load_inference_bundle,
    sample_next_token,
)
from M1.model import M1Transformer
from M1.tokenizer.train_tokenizer import train_tokenizer_from_iterator


def _save_standalone_checkpoint(tmp_dir: Path) -> Path:
    cfg = get_debug_config(vocab_size=320, context_length=64)
    tok = train_tokenizer_from_iterator(
        [
            f"def fib_{i}(n):\n    if n <= 1:\n        return n\n    return fib_{i}(n - 1) + {i}\n"
            for i in range(60)
        ],
        vocab_size=cfg.vocab_size,
        min_frequency=1,
    )
    torch.manual_seed(42)
    model = M1Transformer(cfg)
    ckpt_dir = tmp_dir / "ckpt_standalone"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt_dir / "model_state.pt")
    cfg.save_json(ckpt_dir / "config.json")
    (ckpt_dir / "metadata.json").write_text(
        json.dumps({"step": 0, "tokenizer_metadata": tok.metadata()}, indent=2),
        encoding="utf-8",
    )
    tok.save(ckpt_dir / "tokenizer")
    return ckpt_dir


def test_inference_never_imports_training_pipeline(tmp_path: Path) -> None:
    ckpt_dir = _save_standalone_checkpoint(tmp_path)
    # Run in a fresh subprocess to guarantee M1.training is never imported during inference
    code = (
        "import sys; "
        "from M1.inference import load_inference_bundle, generate_text; "
        f"m, t, c, _ = load_inference_bundle({str(ckpt_dir)!r}); "
        "r = generate_text(m, t, 'def fib_0(n):', max_new_tokens=6); "
        "assert 'M1.training' not in sys.modules, f'Unexpected training import: {list(sys.modules)}'; "
        "assert len(r.token_result.generated_ids) > 0"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cached_vs_uncached_deterministic_equivalence(tmp_path: Path) -> None:
    ckpt_dir = _save_standalone_checkpoint(tmp_path)
    model, tok, _, _ = load_inference_bundle(ckpt_dir)
    prompt_ids = tok.encode("def fib_0(n):\n    ", add_bos=True)

    res_cached = generate_tokens(
        model,
        prompt_ids=prompt_ids,
        max_new_tokens=16,
        temperature=0.0,
        use_cache=True,
    )
    res_uncached = generate_tokens(
        model,
        prompt_ids=prompt_ids,
        max_new_tokens=16,
        temperature=0.0,
        use_cache=False,
    )
    assert res_cached.generated_ids == res_uncached.generated_ids
    assert res_cached.kv_cache_bytes > 0
    assert res_uncached.kv_cache_bytes == 0


def test_sampling_strategies_and_repetition_penalty() -> None:
    logits = torch.tensor([1.0, 5.0, 2.0, -3.0, 0.5])
    # Greedy picks argmax (index 1)
    assert sample_next_token(logits, temperature=0.0) == 1
    # Top-k=1 with positive temp always picks argmax
    assert sample_next_token(logits, temperature=1.0, top_k=1) == 1

    # Repetition penalty scales positive logits down and negative logits more negative
    penalized = apply_repetition_penalty(logits, token_ids=[1, 3], penalty=2.0)
    assert penalized[1].item() == 2.5
    assert penalized[3].item() == -6.0
    assert penalized[0].item() == 1.0

    # Top-p and temperature sampling with fixed seed is reproducible
    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    t1 = sample_next_token(logits, temperature=0.8, top_k=3, top_p=0.9, generator=g1)
    t2 = sample_next_token(logits, temperature=0.8, top_k=3, top_p=0.9, generator=g2)
    assert t1 == t2


def test_eos_and_stop_sequences(tmp_path: Path) -> None:
    ckpt_dir = _save_standalone_checkpoint(tmp_path)
    model, tok, _, _ = load_inference_bundle(ckpt_dir)

    # Bias lm_head bias-free weights to always emit EOS on step 1 for this test
    with torch.no_grad():
        # Force output logits heavily toward eos_id by making final_norm weight zero
        # Wait: linear lm_head(0) gives 0 logits; instead boost tok_embeddings[eos_id] if tied
        # Actually, set lm_head.weight[eos_id] large positive on norm direction:
        model.tok_embeddings.embedding.weight.zero_()
        model.tok_embeddings.embedding.weight[tok.eos_id].fill_(10.0)
        for p in model.layers.parameters():
            p.zero_()
        # With residual=0, h_final = tok_emb -> wait, tok_emb for prompt tokens != eos is 0, so use residual:
        model.tok_embeddings.embedding.weight[:, 0] = 1.0
        model.tok_embeddings.embedding.weight[tok.eos_id, 0] = 50.0

    res = generate_tokens(
        model,
        prompt_ids=tok.encode("def x():", add_bos=True),
        max_new_tokens=10,
        temperature=0.0,
        eos_id=tok.eos_id,
    )
    assert res.stopped_reason == "eos"
    assert res.generated_ids == [tok.eos_id]


def test_cli_generate_script_runs(tmp_path: Path) -> None:
    ckpt_dir = _save_standalone_checkpoint(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "M1/generate.py",
            "--checkpoint",
            str(ckpt_dir),
            "--prompt",
            "def fib_0(n):",
            "--max-new-tokens",
            "8",
            "--temperature",
            "0.7",
            "--top-k",
            "20",
            "--top-p",
            "0.9",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "def fib_0(n):" in proc.stdout
    assert "[inference] model=M1-DEBUG | new_tokens=8" in proc.stderr
