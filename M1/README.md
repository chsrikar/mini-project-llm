# M1 — 150M-Parameter Python Language Model (From Scratch in PyTorch)

M1 is a Llama-style, decoder-only autoregressive Transformer language model built completely from scratch in PyTorch 2.x for Python code modeling and generation, targeting **NVIDIA T4 (16 GB VRAM)** training in Google Colab.

> **Important scope note:** M1 includes an independent 16K Byte-Level BPE tokenizer, Transformer model, training engine, checkpoint/resume system, standalone inference engine with KV cache, and evaluation framework. Data acquisition, cleaning, deduplication, and preprocessing are intentionally out of scope; tokenized batches are supplied externally.

---

## 1. Verified Parameter Count Report (`python -m M1.parameter_count`)

Configuration (`M1/configs/m1_config.py`):

| Hyperparameter | Value |
|---|---:|
| Vocabulary size | 16,384 |
| Hidden dimension | 768 |
| Transformer layers | 22 |
| Query attention heads | 12 |
| Key-value heads (GQA 3:1) | 4 |
| Head dimension | 64 |
| Intermediate FFN dimension (SwiGLU) | 2,048 |
| Training context length | 2,048 |
| Normalization | RMSNorm (`eps=1e-5`) |
| Positional encoding | Standard RoPE (`theta=10000.0`, no YaRN) |
| Linear biases | Disabled |
| Embeddings | Tied (`tie_word_embeddings=True`) |

Exact programmatic breakdown:

| Component | Parameter Count | Share |
|---|---:|---:|
| Token embeddings (`16384 × 768`) | 12,582,912 | 8.33% |
| Attention (`22 × (768² + 2×768×256 + 768²)`) | 34,603,008 | 22.91% |
| SwiGLU FFN (`22 × 3 × 768 × 2048`) | 103,809,024 | 68.73% |
| RMSNorm (`(2 × 22 + 1) × 768`) | 34,560 | 0.02% |
| Output projection (`lm_head`) | 0 (tied to embeddings) | 0.00% |
| **Total trainable parameters** | **151,029,504 (151.030M)** | **100%** |

- **Delta vs 150.0M target (tied)**: `+1,029,504` (**+0.69%**).
- **If untied (`tie_word_embeddings=False`)**: `163,612,416` (`+9.07%`). Keeping weight tying yields **151.03M** without altering any layer or head dimensions.

---

## 2. Technical Architecture & Initialization Choices

- **Pre-Norm Decoder Block (`M1/model/transformer_block.py`)**:
  `x = x + GQA(RMSNorm(x))` followed by `x = x + SwiGLU(RMSNorm(x))`, with separate `RMSNorm` modules for attention and FFN and a final `RMSNorm` before `lm_head`.
- **RMSNorm (`M1/model/rmsnorm.py`)**: Computes variance and normalization in `float32` before casting back to activation dtype (`fp16`/`bf16`), preventing `x²` overflow on T4 FP16.
- **RoPE (`M1/model/rope.py`)**: Standard `rotate_half` convention with `float64`-derived `float32` cos/sin caches, variable-length auto-extension, and explicit `position_ids` support for KV-cache decoding.
- **Grouped Query Attention (`M1/model/attention.py`)**: 12 query heads sharing 4 KV heads (3:1 grouping), expanded via zero-copy `.expand()` before `F.scaled_dot_product_attention` (with an explicit `float32`-softmax manual fallback). Reduces KV-cache memory by **3×** compared to MHA.
- **Initialization (`M1/model/transformer.py`)**:
  - Embeddings and projections initialized from $\mathcal{N}(0, 0.02)$.
  - Residual output projections (`o_proj`, `down_proj`) scaled by $0.02 / \sqrt{2 \times 22} \approx 0.003015$ to prevent residual stream variance growth across 22 layers.
  - Verified post-init forward diagnostics on M1 (151.03M): `embed_std=0.0200`, `last_layer_std=0.2081`, `logits_std=0.5531`, `init_loss=9.6849` (close to $\ln(16384) = 9.7041$), all finite.

---

## 3. Directory Structure

```text
M1/
├── configs/           # m1_config.py (150M) and debug_config.py (tiny test mode)
├── data/              # prepare_hf_data.py, tokenize_datasets.py, pack_sequences.py, sft_batch_provider.py
├── model/             # embeddings, rmsnorm, rope, attention, swiglu, transformer_block, transformer
├── tokenizer/         # independent 16K Byte-Level BPE tokenizer + special tokens
├── training/          # optimizer, scheduler, precision, memory, checkpoint, trainer, train_sft
├── inference/         # kv_cache, sampling, standalone generate (no M1.training imports)
├── evaluation/        # perplexity, AST/indent/bracket/repetition checks, functional runner, report
├── tests/             # unit & integration test modules
├── parameter_count.py # analytical & CLI parameter calculator
├── train.py           # pretraining CLI with hardware detection & resume
├── generate.py        # standalone CLI text/code generator
└── evaluate.py        # evaluation CLI

notebooks/
└── M1_Colab_T4_Training.ipynb # Complete Colab T4 HF ingestion -> pretrain -> SFT -> eval notebook
```

---

## 4. Usage

### Install Dependencies
```bash
pip install -r M1/requirements.txt
```

### Parameter Count Verification
```bash
python -m M1.parameter_count
python -m M1.parameter_count --untied
```

### Train Tokenizer from Local Python Files
```bash
python -m M1.tokenizer.train_tokenizer \
  --input path/to/python_corpus \
  --output-dir checkpoints/M1/tokenizer \
  --vocab-size 16384
```

### Hugging Face Dataset Ingestion & SFT Workflow

1. **Ingest Hugging Face Datasets** (pretraining Python code + instruction SFT pairs):
```bash
python -m M1.data.prepare_hf_data --task pretrain --dataset codeparrot/github-code-clean --subset Python-all --text-field code --max-samples 20000 --output-dir data/raw_pretrain
python -m M1.data.prepare_hf_data --task sft --dataset iamtarun/python_code_instructions_18k_alpaca --max-samples 18000 --output-dir data/raw_sft
```

2. **Train 16K Tokenizer & Tokenize**:
```bash
python -m M1.data.tokenize_datasets --task pretrain --input data/raw_pretrain/pretrain_train.jsonl --output data/pretrain_train_tok.jsonl --tokenizer-dir checkpoints/M1/tokenizer --train-tokenizer
python -m M1.data.tokenize_datasets --task sft --input data/raw_sft/sft_train.jsonl --output data/sft_train_tok.jsonl --tokenizer-dir checkpoints/M1/tokenizer
```

3. **Pack Sequences** (`.npy` for pretraining; `-100` prompt-masked `.pt` for SFT):
```bash
python -m M1.data.pack_sequences --task pretrain --input data/pretrain_train_tok.jsonl --output data/pretrain_train.npy
python -m M1.data.pack_sequences --task sft --input data/sft_train_tok.jsonl --output data/sft_train.pt --context-length 2048
```

4. **Pretrain & Supervised Fine-Tune (SFT)**:
```bash
python -m M1.train --mode M1 --tokens-path data/pretrain_train.npy --tokenizer-dir checkpoints/M1/tokenizer --checkpoint-dir checkpoints/M1
python -m M1.training.train_sft --mode M1 --sft-train-pt data/sft_train.pt --base-checkpoint checkpoints/M1/best --checkpoint-dir checkpoints/M1_SFT
```

See [notebooks/M1_Colab_T4_Training.ipynb](../notebooks/M1_Colab_T4_Training.ipynb) for the end-to-end Google Colab T4 notebook.

### Train M1 on Externally Tokenized `.npy` / `.pt` Arrays
```bash
python -m M1.train \
  --mode M1 \
  --tokens-path /path/to/train_tokens.npy \
  --val-tokens-path /path/to/val_tokens.npy \
  --tokenizer-dir checkpoints/M1/tokenizer \
  --checkpoint-dir checkpoints/M1
```

Resume after interruption:
```bash
python -m M1.train \
  --mode M1 \
  --tokens-path /path/to/train_tokens.npy \
  --val-tokens-path /path/to/val_tokens.npy \
  --tokenizer-dir checkpoints/M1/tokenizer \
  --checkpoint-dir checkpoints/M1 \
  --resume latest
```

### Standalone Inference (Does Not Import `M1.training`)
```bash
python M1/generate.py \
  --checkpoint checkpoints/M1/best \
  --prompt "def fibonacci(n):" \
  --max-new-tokens 128 \
  --temperature 0.7 \
  --top-k 40 \
  --top-p 0.9 \
  --repetition-penalty 1.1
```

### Evaluation
```bash
python M1/evaluate.py \
  --checkpoint checkpoints/M1/best \
  --val-tokens-path /path/to/val_tokens.npy \
  --report-out logs/M1/eval_report.json
```

---

## 5. Google Colab (NVIDIA T4 16 GB) Execution Instructions

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/your-repo
!pip install -q -r M1/requirements.txt

# 1. Inspect hardware & analytical VRAM footprint
!python -m M1.train --mode M1 --profile-memory --micro-batch 1

# 2. Train with FP16 autocast + GradScaler + activation checkpointing, saving to Drive
!python -m M1.train \
  --mode M1 \
  --tokens-path /content/drive/MyDrive/m1_data/train_tokens.npy \
  --val-tokens-path /content/drive/MyDrive/m1_data/val_tokens.npy \
  --tokenizer-dir /content/drive/MyDrive/m1_data/tokenizer \
  --checkpoint-dir /content/drive/MyDrive/m1_checkpoints \
  --micro-batch 1 \
  --grad-accum 32 \
  --precision fp16

# 3. Resume if Colab disconnects
!python -m M1.train \
  --mode M1 \
  --tokens-path /content/drive/MyDrive/m1_data/train_tokens.npy \
  --val-tokens-path /content/drive/MyDrive/m1_data/val_tokens.npy \
  --tokenizer-dir /content/drive/MyDrive/m1_data/tokenizer \
  --checkpoint-dir /content/drive/MyDrive/m1_checkpoints \
  --resume latest
```

---

## 6. Hardware Compatibility & Memory Report

- **NVIDIA T4 (16 GB VRAM, `sm_75`)**: No native BF16 tensor cores and no FlashAttention-2. `precision="auto"` automatically selects `fp16` + `GradScaler`, `F.scaled_dot_product_attention` uses PyTorch's memory-efficient SDPA kernel, and `gradient_checkpointing=True` keeps analytical footprint at **~2.52 GB** (`micro_batch=1`, `seq_len=2048`: `0.563 GB` fp32 params + `0.563 GB` grads + `1.125 GB` AdamW states + `~0.271 GB` activations) vs **~4.31 GB** at `micro_batch=2` without checkpointing.
- **NVIDIA A100 / H100 (40–80 GB VRAM, `sm_80+`)**: `precision="auto"` automatically selects `bf16` (no `GradScaler` needed) and supports larger micro-batches without gradient checkpointing.
- **CPU-only local machines**: `precision="auto"` selects `fp32`. Suitable for running the full `M1/tests/` suite (`DEBUG` mode) and 150M initialization/smoke verification; full 150M pretraining requires a GPU.

---

## 7. Known Limitations

1. **No dataset or pretraining corpus included**: M1 does not download, clean, or split datasets; actual Python generation quality depends entirely on training on an external high-quality Python corpus.
2. **Untrained checkpoints**: Out of the box, initialized M1 weights yield random-baseline perplexity ($\approx 16{,}384$) and 0% functional code pass rate until trained.
3. **Fixed 2,048 context window**: Default RoPE (`theta=10000.0`) without YaRN targets 2,048-token sequences; longer contexts are outside M1 scope.
4. **Syntactic vs. functional evaluation**: `ast.parse()` validates only Python syntax; functional correctness must be measured with the separate subprocess unit-test checks.

---

## 8. Running the Test Suite

```bash
python -m pytest -s -v M1/tests/
```
