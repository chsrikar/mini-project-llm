"""Unit tests for M1 RMSNorm."""

from __future__ import annotations

import torch
import torch.nn as nn

from M1.model.rmsnorm import RMSNorm


def test_rmsnorm_shape_and_reference_match() -> None:
    torch.manual_seed(0)
    dim = 128
    eps = 1e-5
    norm = RMSNorm(dim, eps=eps)
    x = torch.randn(3, 16, dim, dtype=torch.float32)

    y = norm(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype

    # Compare against explicit mathematical formula and PyTorch built-in nn.RMSNorm
    ref_math = (x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)) * norm.weight
    assert torch.allclose(y, ref_math, atol=1e-6)

    if hasattr(nn, "RMSNorm"):
        pt_norm = nn.RMSNorm(dim, eps=eps)
        with torch.no_grad():
            pt_norm.weight.copy_(norm.weight)
        assert torch.allclose(y, pt_norm(x), atol=1e-6)


def test_rmsnorm_fp16_stability_and_gradients() -> None:
    torch.manual_seed(1)
    norm = RMSNorm(64, eps=1e-5)
    # Large magnitude inputs in fp16 can overflow naive x^2 unless computed in fp32
    x_fp16 = (torch.randn(2, 8, 64) * 500.0).to(torch.float16).requires_grad_(True)
    y_fp16 = norm(x_fp16)
    assert y_fp16.dtype == torch.float16
    assert torch.isfinite(y_fp16).all()

    y_fp16.float().sum().backward()
    assert x_fp16.grad is not None and torch.isfinite(x_fp16.grad).all()
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()
