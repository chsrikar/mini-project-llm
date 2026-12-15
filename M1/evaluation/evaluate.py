"""Comprehensive evaluation pipeline and honest reporting for M1."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from M1.evaluation.code_metrics import (
    DEFAULT_PYTHON_TEST_CASES,
    FunctionalTestCase,
    inspect_python_code,
    run_functional_test_case,
)
from M1.evaluation.perplexity import PerplexityResult, compute_perplexity
from M1.inference.generate import generate_text, load_inference_bundle
from M1.model.transformer import M1Transformer
from M1.tokenizer.tokenizer import M1Tokenizer
from M1.training.memory import get_gpu_memory_stats


@dataclass
class CompletionEvalItem:
    name: str
    prompt: str
    completion: str
    syntax_valid: bool
    indentation_valid: bool
    brackets_balanced: bool
    repetition_score: float
    functional_passed: bool
    functional_detail: str
    generated_tokens: int
    latency_sec: float


@dataclass
class EvaluationReport:
    model_name: str
    mode: str
    parameter_count: int
    checkpoint_step: int | None
    train_loss_from_metadata: float | None
    val_loss: float | None
    perplexity: float | None
    eval_tokens_per_sec: float | None
    gpu_mem_mb: float
    mean_generation_latency_sec: float
    generation_tokens_per_sec: float
    syntax_valid_rate: float
    indentation_valid_rate: float
    bracket_balanced_rate: float
    mean_repetition_score: float
    functional_pass_rate: float
    completions: list[CompletionEvalItem]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"# Evaluation Report — {self.model_name} (mode={self.mode})",
            "",
            "> Note: Syntactic validity (`ast.parse()`) and functional correctness (unit tests) are reported separately.",
            "",
            "## General Metrics",
            f"- **Parameter count**: {self.parameter_count:,}",
            f"- **Checkpoint step**: {self.checkpoint_step}",
            f"- **Validation loss**: {f'{self.val_loss:.4f}' if self.val_loss is not None else 'N/A (no validation batches supplied)'}",
            f"- **Perplexity**: {f'{self.perplexity:.2f}' if self.perplexity is not None else 'N/A'}",
            f"- **Eval throughput**: {f'{self.eval_tokens_per_sec:,.1f} tok/s' if self.eval_tokens_per_sec is not None else 'N/A'}",
            f"- **Peak GPU memory**: {self.gpu_mem_mb:.1f} MB",
            f"- **Mean generation latency**: {self.mean_generation_latency_sec:.3f} s ({self.generation_tokens_per_sec:.1f} tok/s)",
            "",
            "## Python-Specific Metrics",
            f"- **Syntax valid rate (`ast.parse`)**: {self.syntax_valid_rate:.1%}",
            f"- **Indentation valid rate**: {self.indentation_valid_rate:.1%}",
            f"- **Bracket balanced rate**: {self.bracket_balanced_rate:.1%}",
            f"- **Mean 4-gram repetition score**: {self.mean_repetition_score:.3f}",
            f"- **Functional unit-test pass rate**: {self.functional_pass_rate:.1%}",
        ]
        return "\n".join(lines)


def evaluate_code_completions(
    model: M1Transformer,
    tokenizer: M1Tokenizer,
    cases: Sequence[FunctionalTestCase] = DEFAULT_PYTHON_TEST_CASES,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> list[CompletionEvalItem]:
    items: list[CompletionEvalItem] = []
    for case in cases:
        t0 = time.perf_counter()
        gen = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=case.prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_sequences=["\n\ndef ", "\n\nclass "],
            use_cache=True,
        )
        dt = time.perf_counter() - t0
        full_code = gen.full_text
        checks = inspect_python_code(full_code)
        func_ok, func_detail = run_functional_test_case(full_code, case.test_code)
        items.append(
            CompletionEvalItem(
                name=case.name,
                prompt=case.prompt,
                completion=gen.generated_text,
                syntax_valid=checks.syntax_valid,
                indentation_valid=checks.indentation_valid,
                brackets_balanced=checks.brackets_balanced,
                repetition_score=checks.repetition_score,
                functional_passed=func_ok,
                functional_detail=func_detail,
                generated_tokens=len(gen.token_result.generated_ids),
                latency_sec=dt,
            )
        )
    return items


def run_evaluation(
    checkpoint_dir: str | Path,
    tokenizer_dir: str | Path | None = None,
    val_batches: Iterable[dict[str, torch.Tensor]] | None = None,
    cases: Sequence[FunctionalTestCase] = DEFAULT_PYTHON_TEST_CASES,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    report_out: str | Path | None = None,
) -> EvaluationReport:
    """Load checkpoint + tokenizer and produce an honest measured EvaluationReport."""
    model, tokenizer, cfg, metadata = load_inference_bundle(
        checkpoint_dir=checkpoint_dir,
        tokenizer_dir=tokenizer_dir,
    )
    device = model.tok_embeddings.weight.device

    ppl_res: PerplexityResult | None = None
    if val_batches is not None:
        ppl_res = compute_perplexity(model, val_batches, device=device, precision=cfg.precision)

    items = evaluate_code_completions(
        model=model,
        tokenizer=tokenizer,
        cases=cases,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    n = max(1, len(items))
    total_gen_tokens = sum(it.generated_tokens for it in items)
    total_gen_time = max(sum(it.latency_sec for it in items), 1e-9)
    mem_mb = ppl_res.gpu_mem_mb if ppl_res is not None else get_gpu_memory_stats(device)["max_allocated_mb"]

    report = EvaluationReport(
        model_name=cfg.model_name,
        mode=cfg.mode,
        parameter_count=model.num_parameters(),
        checkpoint_step=metadata.get("step"),
        train_loss_from_metadata=metadata.get("train_loss"),
        val_loss=ppl_res.val_loss if ppl_res else metadata.get("val_loss"),
        perplexity=ppl_res.perplexity if ppl_res else None,
        eval_tokens_per_sec=ppl_res.tokens_per_sec if ppl_res else None,
        gpu_mem_mb=mem_mb,
        mean_generation_latency_sec=total_gen_time / float(n),
        generation_tokens_per_sec=float(total_gen_tokens) / total_gen_time,
        syntax_valid_rate=sum(1 for it in items if it.syntax_valid) / float(n),
        indentation_valid_rate=sum(1 for it in items if it.indentation_valid) / float(n),
        bracket_balanced_rate=sum(1 for it in items if it.brackets_balanced) / float(n),
        mean_repetition_score=sum(it.repetition_score for it in items) / float(n),
        functional_pass_rate=sum(1 for it in items if it.functional_passed) / float(n),
        completions=items,
    )

    if report_out is not None:
        out_path = Path(report_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report
