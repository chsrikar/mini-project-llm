"""Explicit special token definitions for the M1 Python tokenizer."""

from __future__ import annotations

from dataclasses import dataclass


PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"

CODE_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|code|>",
    "<|python|>",
)

ALL_SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    *CODE_SPECIAL_TOKENS,
)


@dataclass(frozen=True)
class SpecialTokenIds:
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3


DEFAULT_SPECIAL_IDS = SpecialTokenIds()
