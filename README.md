# mini-project-llm

From-scratch 150M-parameter Python-focused decoder-only Transformer (`M1`) implemented in PyTorch 2.x for training on Google Colab (NVIDIA T4, 16 GB VRAM).

See [M1/README.md](M1/README.md) for architecture details, verified parameter breakdown (**151,029,504** parameters), Colab T4 instructions, and usage.

## Quick Start

```bash
pip install -r M1/requirements.txt
python -m M1.parameter_count
python -m pytest -s -v M1/tests/
```
