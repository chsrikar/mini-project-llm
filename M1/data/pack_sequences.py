"""Sequence packing for M1 pretraining (.npy) and prompt-masked SFT (.pt)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch


IGNORE_INDEX = -100


def pack_pretrain_tokens(
    tokenized_jsonl: str | Path,
    output_npy: str | Path,
    vocab_size: int = 16384,
) -> dict[str, int]:
    """Concatenate tokenized pretraining documents into a 1D uint16 .npy array."""
    in_path = Path(tokenized_jsonl)
    out_path = Path(output_npy)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks: list[np.ndarray] = []
    docs = 0
    total_tokens = 0
    with open(in_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ids = row.get("ids", [])
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            if int(arr.max()) >= vocab_size:
                raise ValueError(f"Token ID {int(arr.max())} >= vocab_size {vocab_size}.")
            chunks.append(arr)
            docs += 1
            total_tokens += int(arr.size)

    merged = np.concatenate(chunks) if chunks else np.zeros((0,), dtype=np.uint16)
    np.save(out_path, merged)
    print(f"[pack_sequences] Wrote {total_tokens:,} uint16 tokens ({docs} docs) -> {out_path}")
    return {"docs": docs, "tokens": total_tokens}


def build_sft_example(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    context_length: int,
    eos_id: int,
) -> tuple[list[int], list[int]] | None:
    """Build (input_ids, labels) for one SFT pair with prompt masked as -100.

    Returns None if no supervised response tokens fit inside `context_length`.
    """
    p = [int(t) for t in prompt_ids]
    r = [int(t) for t in response_ids]
    if not r:
        return None

    full_len = len(p) + len(r)
    if full_len > context_length:
        # Keep full prompt if possible, truncating long response tail while preserving EOS;
        # if prompt itself is too long, keep at least 1/4 context for response.
        max_prompt = max(1, context_length - max(2, context_length // 4))
        if len(p) > max_prompt:
            p = p[-max_prompt:]
        avail_resp = context_length - len(p)
        if avail_resp < 2:
            return None
        r = r[: avail_resp - 1] + [eos_id]

    input_ids = p + r
    labels = [IGNORE_INDEX] * len(p) + r
    return input_ids, labels


def pack_sft_examples(
    tokenized_sft_jsonl: str | Path,
    output_pt: str | Path,
    context_length: int = 2048,
    pad_id: int = 0,
    eos_id: int = 3,
    pack: bool = True,
) -> dict[str, int]:
    """Pack or pad SFT examples into fixed [N, context_length] tensors with -100 prompt masking."""
    in_path = Path(tokenized_sft_jsonl)
    out_path = Path(output_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    examples: list[tuple[list[int], list[int]]] = []
    skipped = 0
    with open(in_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            built = build_sft_example(
                prompt_ids=row.get("prompt_ids", []),
                response_ids=row.get("response_ids", []),
                context_length=context_length,
                eos_id=eos_id,
            )
            if built is None:
                skipped += 1
            else:
                examples.append(built)

    if not examples:
        raise ValueError(f"No valid SFT examples produced from {in_path}.")

    rows_ids: list[list[int]] = []
    rows_labels: list[list[int]] = []
    rows_masks: list[list[int]] = []

    if pack:
        cur_ids: list[int] = []
        cur_labels: list[int] = []
        for ex_ids, ex_labels in examples:
            if cur_ids and len(cur_ids) + len(ex_ids) > context_length:
                pad_n = context_length - len(cur_ids)
                rows_ids.append(cur_ids + [pad_id] * pad_n)
                rows_labels.append(cur_labels + [IGNORE_INDEX] * pad_n)
                rows_masks.append([1] * len(cur_ids) + [0] * pad_n)
                cur_ids = []
                cur_labels = []
            cur_ids.extend(ex_ids)
            cur_labels.extend(ex_labels)
        if cur_ids:
            pad_n = context_length - len(cur_ids)
            rows_ids.append(cur_ids + [pad_id] * pad_n)
            rows_labels.append(cur_labels + [IGNORE_INDEX] * pad_n)
            rows_masks.append([1] * len(cur_ids) + [0] * pad_n)
    else:
        for ex_ids, ex_labels in examples:
            pad_n = context_length - len(ex_ids)
            rows_ids.append(ex_ids + [pad_id] * pad_n)
            rows_labels.append(ex_labels + [IGNORE_INDEX] * pad_n)
            rows_masks.append([1] * len(ex_ids) + [0] * pad_n)

    input_tensor = torch.tensor(rows_ids, dtype=torch.int32)
    label_tensor = torch.tensor(rows_labels, dtype=torch.int32)
    mask_tensor = torch.tensor(rows_masks, dtype=torch.uint8)

    supervised_tokens = int((label_tensor[:, 1:] != IGNORE_INDEX).sum().item())
    total_valid_tokens = int(mask_tensor.sum().item())

    payload = {
        "input_ids": input_tensor,
        "labels": label_tensor,
        "attention_mask": mask_tensor,
        "stats": {
            "num_examples": len(examples),
            "num_sequences": int(input_tensor.shape[0]),
            "context_length": context_length,
            "skipped": skipped,
            "total_valid_tokens": total_valid_tokens,
            "supervised_tokens": supervised_tokens,
            "packed": pack,
        },
    }
    torch.save(payload, out_path)
    print(
        f"[pack_sequences] Wrote SFT tensor {tuple(input_tensor.shape)} "
        f"(examples={len(examples)}, supervised_tokens={supervised_tokens:,}) -> {out_path}"
    )
    return payload["stats"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack pretraining (.npy) or prompt-masked SFT (.pt) sequences.")
    parser.add_argument("--task", choices=["pretrain", "sft"], required=True)
    parser.add_argument("--input", type=str, required=True, help="Tokenized JSONL path.")
    parser.add_argument("--output", type=str, required=True, help="Output .npy (pretrain) or .pt (sft).")
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--pad-id", type=int, default=0)
    parser.add_argument("--eos-id", type=int, default=3)
    parser.add_argument("--no-pack", action="store_true", help="Pad each SFT example individually without packing.")
    args = parser.parse_args()

    if args.task == "pretrain":
        pack_pretrain_tokens(args.input, args.output, vocab_size=args.vocab_size)
    else:
        pack_sft_examples(
            args.input,
            args.output,
            context_length=args.context_length,
            pad_id=args.pad_id,
            eos_id=args.eos_id,
            pack=not args.no_pack,
        )


if __name__ == "__main__":
    main()
