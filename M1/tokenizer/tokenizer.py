"""Independent Byte-Level BPE tokenizer for M1."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from tokenizers import Tokenizer

from M1.tokenizer.special_tokens import (
    ALL_SPECIAL_TOKENS,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
)


@dataclass
class BatchEncoding:
    """Container returned by batch_encode."""

    input_ids: list[list[int]] | torch.Tensor
    attention_mask: list[list[int]] | torch.Tensor


class M1Tokenizer:
    """Byte-level BPE tokenizer preserving Python whitespace, indentation, and Unicode."""

    def __init__(self, backend: Tokenizer) -> None:
        self._tok = backend
        self.special_token_to_id: dict[str, int] = {}
        for tok in ALL_SPECIAL_TOKENS:
            tid = self._tok.token_to_id(tok)
            if tid is not None:
                self.special_token_to_id[tok] = int(tid)

        self.pad_token = PAD_TOKEN
        self.unk_token = UNK_TOKEN
        self.bos_token = BOS_TOKEN
        self.eos_token = EOS_TOKEN

        self.pad_id = self._require_id(PAD_TOKEN)
        self.unk_id = self._require_id(UNK_TOKEN)
        self.bos_id = self._require_id(BOS_TOKEN)
        self.eos_id = self._require_id(EOS_TOKEN)

    def _require_id(self, token: str) -> int:
        tid = self._tok.token_to_id(token)
        if tid is None:
            raise ValueError(f"Missing required special token '{token}' in tokenizer vocabulary.")
        return int(tid)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    def token_to_id(self, token: str) -> int | None:
        tid = self._tok.token_to_id(token)
        return None if tid is None else int(tid)

    def id_to_token(self, token_id: int) -> str | None:
        return self._tok.id_to_token(int(token_id))

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
        truncation: bool = False,
        padding: bool | str = False,
    ) -> list[int]:
        """Encode a single string to token IDs with optional special tokens, truncation, and padding."""
        ids = list(self._tok.encode(text).ids)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]

        if truncation and max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]

        if padding and max_length is not None and len(ids) < max_length:
            ids = ids + [self.pad_id] * (max_length - len(ids))

        return ids

    def decode(self, ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = False) -> str:
        """Decode token IDs back into Python source text."""
        if isinstance(ids, torch.Tensor):
            id_list = [int(x) for x in ids.tolist()]
        else:
            id_list = [int(x) for x in ids]
        return str(self._tok.decode(id_list, skip_special_tokens=skip_special_tokens))

    def batch_encode(
        self,
        texts: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
        truncation: bool = False,
        padding: bool | str = False,
        return_tensors: str | None = None,
    ) -> BatchEncoding:
        """Encode a batch of strings with optional padding, truncation, and tensor conversion."""
        encoded = [
            self.encode(
                t,
                add_bos=add_bos,
                add_eos=add_eos,
                max_length=max_length,
                truncation=truncation,
                padding=False,
            )
            for t in texts
        ]

        if padding == "max_length":
            if max_length is None:
                raise ValueError("padding='max_length' requires max_length to be set.")
            pad_len = max_length
        elif padding:
            pad_len = max((len(seq) for seq in encoded), default=0)
            if max_length is not None:
                pad_len = min(pad_len, max_length)
        else:
            pad_len = 0

        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for seq in encoded:
            mask = [1] * len(seq)
            if pad_len > len(seq):
                pad_count = pad_len - len(seq)
                seq = seq + [self.pad_id] * pad_count
                mask = mask + [0] * pad_count
            padded_ids.append(seq)
            masks.append(mask)

        if return_tensors == "pt":
            return BatchEncoding(
                input_ids=torch.tensor(padded_ids, dtype=torch.long),
                attention_mask=torch.tensor(masks, dtype=torch.long),
            )
        return BatchEncoding(input_ids=padded_ids, attention_mask=masks)

    def metadata(self) -> dict[str, Any]:
        serialized = self._tok.to_str()
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
        return {
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "unk_id": self.unk_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_token_to_id,
            "tokenizer_sha256": digest,
        }

    def save(self, directory: str | Path) -> Path:
        """Save tokenizer.json and tokenizer_meta.json to directory."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        tok_file = out_dir / "tokenizer.json"
        meta_file = out_dir / "tokenizer_meta.json"
        self._tok.save(str(tok_file))
        meta_file.write_text(json.dumps(self.metadata(), indent=2), encoding="utf-8")
        return tok_file

    @classmethod
    def load(cls, path: str | Path) -> "M1Tokenizer":
        """Load M1Tokenizer from a directory containing tokenizer.json or directly from a .json file."""
        p = Path(path)
        tok_file = p / "tokenizer.json" if p.is_dir() else p
        if not tok_file.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")
        backend = Tokenizer.from_file(str(tok_file))
        return cls(backend)
