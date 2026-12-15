"""Unit tests for M1 evaluation metrics, code checks, perplexity, and report generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from M1.configs.debug_config import get_debug_config
from M1.evaluation import (
    check_bracket_balance,
    check_indentation,
    check_python_syntax,
    compute_perplexity,
    compute_repetition_metrics,
    inspect_python_code,
    run_evaluation,
    run_functional_test_case,
)
from M1.model import M1Transformer
from M1.tokenizer.train_tokenizer import train_tokenizer_from_iterator


def test_python_syntax_indentation_brackets_and_repetition() -> None:
    good = (
        "def foo(x: int) -> list[int]:\n"
        "    # comment with unmatched (\n"
        "    s = 'string with [unmatched'\n"
        "    return [i * 2 for i in range(x)]\n"
    )
    res_good = inspect_python_code(good)
    assert res_good.syntax_valid is True
    assert res_good.indentation_valid is True
    assert res_good.brackets_balanced is True
    assert res_good.repetition_score == 0.0

    bad_syntax = "def foo(x:\n    return x\n"
    assert check_python_syntax(bad_syntax)[0] is False

    bad_indent = "def foo():\n    x = 1\n\ty = 2\n    return x + y\n"
    assert check_indentation(bad_indent)[0] is False

    bad_brackets = "def foo(x):\n    return [1, 2\n"
    assert check_bracket_balance(bad_brackets) is False

    repetitive = "x = x + 1\n" * 6
    rep_score, consec = compute_repetition_metrics(repetitive, ngram_size=4)
    assert rep_score > 0.5
    assert consec == 6


def test_functional_check_distinct_from_syntax() -> None:
    # Syntactically valid, functionally wrong
    wrong_impl = "def add(a: int, b: int) -> int:\n    return a - b\n"
    assert check_python_syntax(wrong_impl)[0] is True
    passed, detail = run_functional_test_case(wrong_impl, "assert add(2, 3) == 5\n")
    assert passed is False
    assert "AssertionError" in detail

    right_impl = "def add(a: int, b: int) -> int:\n    return a + b\n"
    passed_ok, _ = run_functional_test_case(right_impl, "assert add(2, 3) == 5\n")
    assert passed_ok is True


def test_perplexity_and_full_evaluation_report(tmp_path: Path) -> None:
    torch.manual_seed(5)
    cfg = get_debug_config(vocab_size=320, context_length=64)
    tok = train_tokenizer_from_iterator(
        [
            f"def add_{i}(a, b):\n    return a + b + {i}\n"
            for i in range(60)
        ],
        vocab_size=cfg.vocab_size,
        min_frequency=1,
    )
    model = M1Transformer(cfg)

    x = torch.randint(4, cfg.vocab_size, (2, 24))
    mask = torch.ones_like(x)
    mask[:, 16:] = 0
    batches = [{"input_ids": x, "labels": x, "attention_mask": mask}]

    ppl_res = compute_perplexity(model, batches, precision="fp32")
    assert ppl_res.total_tokens == 2 * (16 - 1)  # shifted & excluding masked padding
    assert math.isclose(ppl_res.perplexity, math.exp(ppl_res.val_loss), rel_tol=1e-5)

    # Save checkpoint and run full evaluation report
    ckpt_dir = tmp_path / "eval_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt_dir / "model_state.pt")
    cfg.save_json(ckpt_dir / "config.json")
    (ckpt_dir / "metadata.json").write_text(json.dumps({"step": 10}), encoding="utf-8")
    tok.save(ckpt_dir / "tokenizer")

    report_path = tmp_path / "eval_report.json"
    report = run_evaluation(
        checkpoint_dir=ckpt_dir,
        val_batches=batches,
        max_new_tokens=16,
        temperature=0.0,
        report_out=report_path,
    )
    assert report_path.exists()
    assert report.parameter_count == model.num_parameters()
    assert report.val_loss is not None
    assert math.isclose(report.val_loss, ppl_res.val_loss, rel_tol=1e-6, abs_tol=1e-6)
    assert len(report.completions) == 3
    md = report.to_markdown()
    print("\n" + md)
    assert "Evaluation Report" in md
