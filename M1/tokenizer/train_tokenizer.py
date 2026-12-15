"""Train an independent Byte-Level BPE tokenizer from externally supplied text."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from M1.configs.m1_config import get_m1_config
from M1.tokenizer.special_tokens import ALL_SPECIAL_TOKENS, UNK_TOKEN
from M1.tokenizer.tokenizer import M1Tokenizer


def train_tokenizer_from_iterator(
    texts: Iterable[str],
    vocab_size: int = 16384,
    min_frequency: int = 2,
    save_dir: str | Path | None = None,
) -> M1Tokenizer:
    """Train a fresh byte-level BPE tokenizer on externally provided text."""
    if vocab_size < len(ALL_SPECIAL_TOKENS) + 256:
        raise ValueError(
            f"vocab_size ({vocab_size}) must be at least {len(ALL_SPECIAL_TOKENS) + 256} "
            "to hold special tokens and byte alphabet."
        )

    backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    # Do not normalize whitespace or strip indentation; ByteLevel preserves exact bytes.
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(ALL_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator(texts, trainer=trainer)

    tok = M1Tokenizer(backend)
    if save_dir is not None:
        tok.save(save_dir)
    return tok


def _iter_local_text_files(paths: list[str]) -> Iterable[str]:
    for item in paths:
        p = Path(item)
        if p.is_file():
            yield p.read_text(encoding="utf-8")
        elif p.is_dir():
            for f in sorted(p.rglob("*.py")):
                yield f.read_text(encoding="utf-8")
        else:
            raise FileNotFoundError(f"Input path not found: {p}")


def main() -> None:
    cfg = get_m1_config()
    parser = argparse.ArgumentParser(description="Train M1 16K Byte-Level BPE tokenizer.")
    parser.add_argument("--input", nargs="+", required=True, help="Local text/.py files or directories.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/M1/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=cfg.vocab_size)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    tok = train_tokenizer_from_iterator(
        texts=_iter_local_text_files(args.input),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        save_dir=args.output_dir,
    )
    print(f"[tokenizer] Trained M1Tokenizer vocab_size={tok.vocab_size}, saved to {args.output_dir}")


if __name__ == "__main__":
    main()
