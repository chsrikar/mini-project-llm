"""Hugging Face dataset ingestion for M1 pretraining and SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def _assign_split(record_id: str, val_ratio: float) -> str:
    if val_ratio <= 0.0:
        return "train"
    if val_ratio >= 1.0:
        return "val"
    digest = hashlib.blake2b(record_id.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "little") / float(1 << 64)
    return "val" if bucket < val_ratio else "train"


def _make_record_id(row: dict[str, Any], id_field: str | None, fallback_text: str) -> str:
    if id_field and row.get(id_field) not in (None, ""):
        return str(row[id_field])
    for cand in ("id", "doc_id", "hexsha", "sha256", "task_id"):
        if row.get(cand) not in (None, ""):
            return str(row[cand])
    return hashlib.sha256(fallback_text.encode("utf-8", errors="replace")).hexdigest()


def _extract_pretrain_text(row: dict[str, Any], text_field: str) -> str | None:
    if text_field in row and isinstance(row[text_field], str):
        return row[text_field]
    for cand in ("content", "code", "text", "body", "func_code_string"):
        val = row.get(cand)
        if isinstance(val, str) and val:
            return val
    return None


def format_sft_prompt(instruction: str, extra_input: str = "") -> str:
    """Format an instruction (+ optional input context) into a canonical Python SFT prompt."""
    inst = instruction.strip()
    inp = extra_input.strip()
    if inp:
        return f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n"
    return f"### Instruction:\n{inst}\n\n### Response:\n"


def _extract_sft_pair(
    row: dict[str, Any],
    prompt_field: str = "instruction",
    input_field: str = "input",
    response_field: str = "output",
) -> tuple[str, str] | None:
    # 1. Explicit instruction / output schema (e.g., CodeAlpaca / Python-instructions)
    prompt_val = row.get(prompt_field)
    resp_val = row.get(response_field)
    if isinstance(prompt_val, str) and isinstance(resp_val, str) and prompt_val.strip() and resp_val.strip():
        extra = row.get(input_field)
        extra_str = extra if isinstance(extra, str) else ""
        return format_sft_prompt(prompt_val, extra_str), resp_val

    # 2. Common prompt/completion or question/answer aliases
    for p_key, r_key in (
        ("prompt", "completion"),
        ("prompt", "response"),
        ("question", "answer"),
        ("query", "code"),
    ):
        pv, rv = row.get(p_key), row.get(r_key)
        if isinstance(pv, str) and isinstance(rv, str) and pv.strip() and rv.strip():
            return format_sft_prompt(pv), rv

    # 3. Chat messages list [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list) and len(msgs) >= 2:
        user_parts: list[str] = []
        asst_text: str | None = None
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "").lower()
            content = m.get("content") or m.get("value")
            if not isinstance(content, str):
                continue
            if role in ("system", "user", "human"):
                user_parts.append(content.strip())
            elif role in ("assistant", "gpt", "model") and asst_text is None:
                asst_text = content
        if user_parts and asst_text and asst_text.strip():
            return format_sft_prompt("\n\n".join(user_parts)), asst_text

    return None


def _is_python_row(row: dict[str, Any], language_filter: str | None) -> bool:
    if not language_filter:
        return True
    for lang_key in ("language", "lang", "programming_language"):
        val = row.get(lang_key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower() == language_filter.lower()
    return True


def _load_hf_iterable(
    dataset_name: str,
    subset: str | None,
    split: str,
    streaming: bool,
) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset  # lazy import so core M1 works without datasets

    ds = load_dataset(dataset_name, name=subset, split=split, streaming=streaming)
    return iter(ds)


def prepare_pretrain_records(
    records: Iterable[dict[str, Any]],
    output_dir: str | Path,
    text_field: str = "content",
    id_field: str | None = None,
    language_filter: str | None = "python",
    val_ratio: float = 0.02,
    max_samples: int = 0,
    min_chars: int = 32,
) -> dict[str, Any]:
    """Filter, hash-split, and write raw pretraining Python documents to JSONL."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "pretrain_train.jsonl"
    val_path = out / "pretrain_val.jsonl"

    train_count = 0
    val_count = 0
    skipped = 0

    with (
        open(train_path, "w", encoding="utf-8") as f_train,
        open(val_path, "w", encoding="utf-8") as f_val,
    ):
        for row in records:
            if not _is_python_row(row, language_filter):
                skipped += 1
                continue
            text = _extract_pretrain_text(row, text_field)
            if not text or len(text) < min_chars:
                skipped += 1
                continue
            doc_id = _make_record_id(row, id_field, text)
            payload = json.dumps({"id": doc_id, "text": text}) + "\n"
            if _assign_split(doc_id, val_ratio) == "val":
                f_val.write(payload)
                val_count += 1
            else:
                f_train.write(payload)
                train_count += 1
            if max_samples > 0 and (train_count + val_count) >= max_samples:
                break

    stats = {
        "task": "pretrain",
        "train_docs": train_count,
        "val_docs": val_count,
        "skipped": skipped,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    print(f"[prepare_hf_data] Pretrain ready: {stats}")
    return stats


def prepare_sft_records(
    records: Iterable[dict[str, Any]],
    output_dir: str | Path,
    prompt_field: str = "instruction",
    input_field: str = "input",
    response_field: str = "output",
    id_field: str | None = None,
    language_filter: str | None = None,
    val_ratio: float = 0.05,
    max_samples: int = 0,
) -> dict[str, Any]:
    """Format instruction/response pairs and hash-split into SFT train/val JSONL."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "sft_train.jsonl"
    val_path = out / "sft_val.jsonl"

    train_count = 0
    val_count = 0
    skipped = 0

    with (
        open(train_path, "w", encoding="utf-8") as f_train,
        open(val_path, "w", encoding="utf-8") as f_val,
    ):
        for row in records:
            if not _is_python_row(row, language_filter):
                skipped += 1
                continue
            pair = _extract_sft_pair(
                row,
                prompt_field=prompt_field,
                input_field=input_field,
                response_field=response_field,
            )
            if pair is None:
                skipped += 1
                continue
            prompt_text, response_text = pair
            doc_id = _make_record_id(row, id_field, prompt_text + response_text)
            payload = (
                json.dumps({"id": doc_id, "prompt": prompt_text, "response": response_text})
                + "\n"
            )
            if _assign_split(doc_id, val_ratio) == "val":
                f_val.write(payload)
                val_count += 1
            else:
                f_train.write(payload)
                train_count += 1
            if max_samples > 0 and (train_count + val_count) >= max_samples:
                break

    stats = {
        "task": "sft",
        "train_examples": train_count,
        "val_examples": val_count,
        "skipped": skipped,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    print(f"[prepare_hf_data] SFT ready: {stats}")
    return stats


def prepare_hf_pretrain_dataset(
    dataset_name: str,
    output_dir: str | Path,
    subset: str | None = None,
    split: str = "train",
    streaming: bool = True,
    text_field: str = "content",
    id_field: str | None = None,
    language_filter: str | None = "python",
    val_ratio: float = 0.02,
    max_samples: int = 50000,
) -> dict[str, Any]:
    """Download/stream a Hugging Face Python code dataset into train/val JSONL."""
    records = _load_hf_iterable(dataset_name, subset=subset, split=split, streaming=streaming)
    return prepare_pretrain_records(
        records=records,
        output_dir=output_dir,
        text_field=text_field,
        id_field=id_field,
        language_filter=language_filter,
        val_ratio=val_ratio,
        max_samples=max_samples,
    )


def prepare_hf_sft_dataset(
    dataset_name: str,
    output_dir: str | Path,
    subset: str | None = None,
    split: str = "train",
    streaming: bool = True,
    prompt_field: str = "instruction",
    input_field: str = "input",
    response_field: str = "output",
    id_field: str | None = None,
    language_filter: str | None = None,
    val_ratio: float = 0.05,
    max_samples: int = 20000,
) -> dict[str, Any]:
    """Download/stream a Hugging Face instruction-response dataset into SFT JSONL."""
    records = _load_hf_iterable(dataset_name, subset=subset, split=split, streaming=streaming)
    return prepare_sft_records(
        records=records,
        output_dir=output_dir,
        prompt_field=prompt_field,
        input_field=input_field,
        response_field=response_field,
        id_field=id_field,
        language_filter=language_filter,
        val_ratio=val_ratio,
        max_samples=max_samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Hugging Face dataset for M1 pretraining or SFT.")
    parser.add_argument("--task", choices=["pretrain", "sft"], required=True)
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset repo ID.")
    parser.add_argument("--subset", type=str, default=None, help="Optional HF dataset config/name.")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output-dir", type=str, default="data/hf")
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--text-field", type=str, default="content")
    parser.add_argument("--prompt-field", type=str, default="instruction")
    parser.add_argument("--input-field", type=str, default="input")
    parser.add_argument("--response-field", type=str, default="output")
    parser.add_argument("--language", type=str, default=None, help="Optional language filter (e.g. python).")
    args = parser.parse_args()

    if args.task == "pretrain":
        prepare_hf_pretrain_dataset(
            dataset_name=args.dataset,
            output_dir=args.output_dir,
            subset=args.subset,
            split=args.split,
            streaming=not args.no_streaming,
            text_field=args.text_field,
            language_filter=args.language,
            val_ratio=args.val_ratio,
            max_samples=args.max_samples,
        )
    else:
        prepare_hf_sft_dataset(
            dataset_name=args.dataset,
            output_dir=args.output_dir,
            subset=args.subset,
            split=args.split,
            streaming=not args.no_streaming,
            prompt_field=args.prompt_field,
            input_field=args.input_field,
            response_field=args.response_field,
            language_filter=args.language,
            val_ratio=args.val_ratio,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
