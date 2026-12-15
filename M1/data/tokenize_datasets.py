"""Tokenize pretraining and SFT JSONL datasets with M1Tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

from M1.configs.m1_config import get_m1_config
from M1.tokenizer.tokenizer import M1Tokenizer
from M1.tokenizer.train_tokenizer import train_tokenizer_from_iterator


def _iter_jsonl_texts(paths: list[Path], fields: tuple[str, ...]) -> Iterator[str]:
    for p in paths:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                for f in fields:
                    val = obj.get(f)
                    if isinstance(val, str) and val:
                        yield val


def train_or_load_tokenizer(
    tokenizer_dir: str | Path,
    corpus_jsonl: list[str | Path] | None = None,
    vocab_size: int | None = None,
    force_retrain: bool = False,
) -> M1Tokenizer:
    """Load an existing M1Tokenizer or train one from scratch on local JSONL text."""
    tok_dir = Path(tokenizer_dir)
    if (tok_dir / "tokenizer.json").exists() and not force_retrain:
        tok = M1Tokenizer.load(tok_dir)
        print(f"[tokenize_datasets] Loaded existing tokenizer from {tok_dir} (vocab_size={tok.vocab_size})")
        return tok

    if not corpus_jsonl:
        raise ValueError("corpus_jsonl is required when training a new tokenizer.")
    cfg = get_m1_config()
    v_size = vocab_size if vocab_size is not None else cfg.vocab_size
    paths = [Path(p) for p in corpus_jsonl]
    tok = train_tokenizer_from_iterator(
        texts=_iter_jsonl_texts(paths, ("text", "prompt", "response")),
        vocab_size=v_size,
        min_frequency=2,
        save_dir=tok_dir,
    )
    print(f"[tokenize_datasets] Trained new tokenizer vocab_size={tok.vocab_size} -> {tok_dir}")
    return tok


def tokenize_pretrain_jsonl(
    input_jsonl: str | Path,
    tokenizer: M1Tokenizer,
    output_jsonl: str | Path,
) -> dict[str, int]:
    """Tokenize raw pretraining JSONL documents, appending eos_id to each document."""
    in_path = Path(input_jsonl)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    docs = 0
    total_tokens = 0
    with (
        open(in_path, "r", encoding="utf-8") as fin,
        open(out_path, "w", encoding="utf-8") as fout,
    ):
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text", "")
            if not isinstance(text, str) or not text:
                continue
            ids = tokenizer.encode(text, add_bos=False, add_eos=True)
            fout.write(json.dumps({"id": row.get("id", ""), "ids": ids}) + "\n")
            docs += 1
            total_tokens += len(ids)

    print(f"[tokenize_datasets] Pretrain {in_path.name}: {docs} docs, {total_tokens:,} tokens -> {out_path}")
    return {"docs": docs, "tokens": total_tokens}


def tokenize_sft_jsonl(
    input_jsonl: str | Path,
    tokenizer: M1Tokenizer,
    output_jsonl: str | Path,
) -> dict[str, int]:
    """Tokenize SFT prompt/response JSONL into separate prompt_ids (BOS) and response_ids (EOS)."""
    in_path = Path(input_jsonl)
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    examples = 0
    prompt_tokens = 0
    response_tokens = 0
    with (
        open(in_path, "r", encoding="utf-8") as fin,
        open(out_path, "w", encoding="utf-8") as fout,
    ):
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = row.get("prompt", "")
            response = row.get("response", "")
            if not prompt or not response:
                continue
            p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
            r_ids = tokenizer.encode(response, add_bos=False, add_eos=True)
            fout.write(
                json.dumps(
                    {
                        "id": row.get("id", ""),
                        "prompt_ids": p_ids,
                        "response_ids": r_ids,
                    }
                )
                + "\n"
            )
            examples += 1
            prompt_tokens += len(p_ids)
            response_tokens += len(r_ids)

    print(
        f"[tokenize_datasets] SFT {in_path.name}: {examples} examples, "
        f"prompt_tokens={prompt_tokens:,}, response_tokens={response_tokens:,} -> {out_path}"
    )
    return {
        "examples": examples,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/load M1Tokenizer and tokenize pretrain/SFT JSONL.")
    parser.add_argument("--task", choices=["pretrain", "sft"], required=True)
    parser.add_argument("--input", type=str, required=True, help="Input raw JSONL path.")
    parser.add_argument("--output", type=str, required=True, help="Output tokenized JSONL path.")
    parser.add_argument("--tokenizer-dir", type=str, default="checkpoints/M1/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--train-tokenizer", action="store_true")
    args = parser.parse_args()

    tok = train_or_load_tokenizer(
        tokenizer_dir=args.tokenizer_dir,
        corpus_jsonl=[args.input],
        vocab_size=args.vocab_size,
        force_retrain=args.train_tokenizer,
    )
    if args.task == "pretrain":
        tokenize_pretrain_jsonl(args.input, tok, args.output)
    else:
        tokenize_sft_jsonl(args.input, tok, args.output)


if __name__ == "__main__":
    main()
