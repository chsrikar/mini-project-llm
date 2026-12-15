"""Unit tests for M1 SwiGLU and parameter calculator."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from M1.configs.m1_config import get_m1_config
from M1.model.swiglu import SwiGLU
from M1.parameter_count import calculate_parameter_count


def test_swiglu_math_bias_free_and_gradients() -> None:
    torch.manual_seed(3)
    mlp = SwiGLU(hidden_dim=64, intermediate_dim=192, bias=False)
    assert mlp.gate_proj.bias is None
    assert mlp.up_proj.bias is None
    assert mlp.down_proj.bias is None

    x = torch.randn(2, 10, 64, requires_grad=True)
    y = mlp(x)
    assert y.shape == (2, 10, 64)

    expected = (F.silu(x @ mlp.gate_proj.weight.T) * (x @ mlp.up_proj.weight.T)) @ mlp.down_proj.weight.T
    assert torch.allclose(y, expected, atol=1e-6)

    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert mlp.gate_proj.weight.grad is not None
    assert mlp.up_proj.weight.grad is not None
    assert mlp.down_proj.weight.grad is not None


def test_m1_parameter_calculator_exact_counts() -> None:
    cfg = get_m1_config()
    bd = calculate_parameter_count(cfg)
    assert bd.tied_embeddings is True
    assert bd.embedding_params == 16384 * 768
    assert bd.attention_params == 22 * (768 * 768 + 768 * 256 + 768 * 256 + 768 * 768)
    assert bd.ffn_params == 22 * (3 * 768 * 2048)
    assert bd.norm_params == (2 * 22 + 1) * 768
    assert bd.output_projection_params == 0
    assert bd.total_trainable_params == 151_029_504
