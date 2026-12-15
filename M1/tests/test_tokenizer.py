"""Unit tests for M1 Byte-Level BPE tokenizer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from M1.configs.m1_config import get_m1_config
from M1.tokenizer import (
    ALL_SPECIAL_TOKENS,
    M1Tokenizer,
    train_tokenizer_from_iterator,
)


def _collect_stdlib_python_sources(limit: int = 400) -> list[str]:
    stdlib_dir = Path(sys.prefix) / "Lib"
    texts: list[str] = []
    for p in sorted(stdlib_dir.glob("*.py")):
        try:
            content = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if content:
            texts.append(content)
            if len(texts) >= limit:
                break
    return texts


@pytest.fixture(scope="module")
def trained_m1_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> tuple[M1Tokenizer, Path]:
    texts = _collect_stdlib_python_sources(350)
    assert len(texts) >= 50
    cfg = get_m1_config()
    save_dir = tmp_path_factory.mktemp("m1_tok")
    tok = train_tokenizer_from_iterator(
        texts=texts,
        vocab_size=cfg.vocab_size,
        min_frequency=2,
        save_dir=save_dir,
    )
    return tok, save_dir


def test_vocab_size_and_special_tokens(trained_m1_tokenizer: tuple[M1Tokenizer, Path]) -> None:
    tok, save_dir = trained_m1_tokenizer
    assert tok.vocab_size == 16384
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3
    for sym in ALL_SPECIAL_TOKENS:
        assert tok.token_to_id(sym) is not None

    reloaded = M1Tokenizer.load(save_dir)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.metadata()["tokenizer_sha256"] == tok.metadata()["tokenizer_sha256"]


def test_python_constructs_roundtrip_and_whitespace(
    trained_m1_tokenizer: tuple[M1Tokenizer, Path],
) -> None:
    tok, _ = trained_m1_tokenizer
    cases = [
        # Functions & decorators
        "@staticmethod\ndef compute_gcd(a: int, b: int) -> int:\n    while b != 0:\n        a, b = b, a % b\n    return a\n",
        # Classes & conditionals
        "class Node:\n    def __init__(self, val: float = 0.0) -> None:\n        if val < 0:\n            self.val = -val\n        else:\n            self.val = val\n",
        # Nested loops & list comprehensions
        "matrix = [[r * c for c in range(1, 5)] for r in range(1, 5)]\nfor row in matrix:\n    for item in row:\n        if item % 2 == 0:\n            print(item)\n",
        # Multiline strings & comments
        'def doc_demo():\n    """Line one.\n    Line two.\n    """\n    # Inline comment with operators: += -= **= //= := ->\n    x = 10 // 3\n    return x\n',
        # Unicode identifiers & emojis in comments
        "αβγ_变量 = 42\nπ_approx = 3.14159\n# Rocket 🚀 café 日本語\n",
        # Complex indentation, tabs, and CRLF
        "def messy():\r\n    a = 1\r\n        b = 2\r\n            c = 3\r\n\treturn a + b + c\r\n",
        # Whitespace-only runs
        "    \n        \n            \n\t\t\n",
    ]
    for code in cases:
        ids = tok.encode(code)
        assert tok.unk_id not in ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert decoded == code, f"Mismatch for:\n{code!r}\ngot:\n{decoded!r}"


def test_batch_encode_padding_truncation(trained_m1_tokenizer: tuple[M1Tokenizer, Path]) -> None:
    tok, _ = trained_m1_tokenizer
    samples = [
        "x = 1",
        "def long_fn(a, b, c, d):\n    return a + b + c + d\n",
    ]
    batch = tok.batch_encode(
        samples,
        add_bos=True,
        add_eos=True,
        max_length=12,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    assert isinstance(batch.input_ids, torch.Tensor)
    assert isinstance(batch.attention_mask, torch.Tensor)
    assert batch.input_ids.shape[0] == 2
    assert batch.input_ids.shape[1] <= 12
    assert batch.input_ids[0, 0].item() == tok.bos_id
    # Shorter first sequence should have pad_id and mask 0 at the tail
    assert (batch.attention_mask[0] == 0).any()
    assert batch.input_ids[0, -1].item() == tok.pad_id
    assert (batch.attention_mask[1] == 1).all()
