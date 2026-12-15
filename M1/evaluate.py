"""Top-level evaluation CLI entrypoint for M1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from M1.evaluation.evaluate import run_evaluation  # noqa: E402


def _iter_val_batches(tokens_path: str, seq_len: int = 256, batch_size: int = 2, max_batches: int = 20):
    p = Path(tokens_path)
    if p.suffix == ".npy":
        arr = torch.from_numpy(np.asarray(np.load(p, mmap_mode="r"), dtype=np.int64))
    elif p.suffix == ".pt":
        arr = torch.load(p, map_location="cpu", weights_only=True).long()
    else:
        raise ValueError(f"Unsupported validation tokens format: {p.suffix}")

    stride = seq_len * batch_size
    count = 0
    for start in range(0, arr.numel() - stride + 1, stride):
        chunk = arr[start : start + stride].view(batch_size, seq_len)
        yield {"input_ids": chunk, "labels": chunk}
        count += 1
        if count >= max_batches:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an M1 checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/M1/best")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--val-tokens-path", type=str, default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-val-batches", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--report-out", type=str, default="logs/eval_report.json")
    args = parser.parse_args()

    val_batches = (
        list(_iter_val_batches(args.val_tokens_path, args.seq_len, args.batch_size, args.max_val_batches))
        if args.val_tokens_path
        else None
    )
    report = run_evaluation(
        checkpoint_dir=args.checkpoint,
        tokenizer_dir=args.tokenizer,
        val_batches=val_batches,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        report_out=args.report_out,
    )
    print(report.to_markdown())


if __name__ == "__main__":
    main()
