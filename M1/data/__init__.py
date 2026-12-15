"""Hugging Face dataset ingestion, tokenization, sequence packing, and SFT batching for M1."""

from M1.data.pack_sequences import (
    build_sft_example,
    pack_pretrain_tokens,
    pack_sft_examples,
)
from M1.data.prepare_hf_data import (
    format_sft_prompt,
    prepare_hf_pretrain_dataset,
    prepare_hf_sft_dataset,
)
from M1.data.sft_batch_provider import PretrainBatchProvider, SFTBatchProvider
from M1.data.tokenize_datasets import (
    tokenize_pretrain_jsonl,
    tokenize_sft_jsonl,
)

__all__ = [
    "PretrainBatchProvider",
    "SFTBatchProvider",
    "build_sft_example",
    "format_sft_prompt",
    "pack_pretrain_tokens",
    "pack_sft_examples",
    "prepare_hf_pretrain_dataset",
    "prepare_hf_sft_dataset",
    "tokenize_pretrain_jsonl",
    "tokenize_sft_jsonl",
]
