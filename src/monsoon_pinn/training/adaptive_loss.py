"""Adaptive loss weighting strategies and per-term gradient diagnostics."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional

import torch
import torch.nn as nn


def compute_gradient_norms(
    losses: Mapping[str, torch.Tensor],
    parameters: Iterable[torch.nn.Parameter],
) -> Dict[str, float]:
    """Measure L2 gradient norm induced by each loss term without mutating .grad buffers."""
    params = [p for p in parameters if p.requires_grad]
    if not params:
        return {k: 0.0 for k in losses}

    norms: Dict[str, float] = {}
    for name, loss_val in losses.items():
        if not isinstance(loss_val, torch.Tensor) or not loss_val.requires_grad:
            norms[name] = 0.0
            continue
        grads = torch.autograd.grad(
            loss_val,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        total_sq = 0.0
        for g in grads:
            if g is not None:
                total_sq += float(g.detach().pow(2).sum().item())
        norms[name] = total_sq ** 0.5
    return norms


class FixedLossWeighter(nn.Module):
    """Static configurable weights for data, physics, and regularization terms."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__()
        self.weights = {k: float(v) for k, v in weights.items()}

    def forward(
        self,
        losses: Mapping[str, torch.Tensor],
        availability: Mapping[str, bool],
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        total = None
        effective_weights: Dict[str, float] = {}
        for name, loss_val in losses.items():
            is_avail = availability.get(name, True)
            w = self.weights.get(name, 1.0) if is_avail else 0.0
            effective_weights[name] = w
            term = w * loss_val
            total = term if total is None else (total + term)
        if total is None:
            raise ValueError("No losses provided to FixedLossWeighter.")
        return total, effective_weights


class UncertaintyLossWeighter(nn.Module):
    """Homoscedastic uncertainty-based adaptive multi-task loss weighting (Kendall et al.)."""

    def __init__(self, term_names: Iterable[str], init_weights: Optional[Mapping[str, float]] = None) -> None:
        super().__init__()
        self.term_names = list(term_names)
        init_log_vars = {}
        for name in self.term_names:
            w = float((init_weights or {}).get(name, 1.0))
            w = max(w, 1e-4)
            # 1 / (2 * sigma^2) ~= w  => log(sigma^2) = -log(2w)
            init_log_vars[name] = float(-torch.log(torch.tensor(2.0 * w)).item())
        self.log_vars = nn.ParameterDict(
            {name: nn.Parameter(torch.tensor(val, dtype=torch.float32)) for name, val in init_log_vars.items()}
        )

    def forward(
        self,
        losses: Mapping[str, torch.Tensor],
        availability: Mapping[str, bool],
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        total = None
        effective_weights: Dict[str, float] = {}
        for name, loss_val in losses.items():
            if not availability.get(name, True):
                effective_weights[name] = 0.0
                continue
            if name not in self.log_vars:
                effective_weights[name] = 1.0
                term = loss_val
            else:
                log_var = torch.clamp(self.log_vars[name], min=-6.0, max=6.0)
                precision = torch.exp(-log_var)
                term = 0.5 * precision * loss_val + 0.5 * log_var
                effective_weights[name] = float((0.5 * precision).detach().item())
            total = term if total is None else (total + term)
        if total is None:
            raise ValueError("No available losses to combine.")
        return total, effective_weights


class GradNormLossWeighter(nn.Module):
    """Gradient-norm adaptive loss balancing across active data and physics terms."""

    def __init__(
        self,
        term_names: Iterable[str],
        init_weights: Optional[Mapping[str, float]] = None,
        alpha: float = 1.5,
    ) -> None:
        super().__init__()
        self.term_names = list(term_names)
        self.alpha = float(alpha)
        self.raw_weights = nn.ParameterDict(
            {
                name: nn.Parameter(torch.tensor(max(float((init_weights or {}).get(name, 1.0)), 1e-4)))
                for name in self.term_names
            }
        )
        self.register_buffer("_initial_losses_recorded", torch.tensor(False))
        self.initial_losses: Dict[str, float] = {}

    def forward(
        self,
        losses: Mapping[str, torch.Tensor],
        availability: Mapping[str, bool],
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        active_names = [n for n in losses if availability.get(n, True)]
        if not active_names:
            raise ValueError("GradNormLossWeighter requires at least one available loss term.")

        # Record baseline initial losses on first call
        if not bool(self._initial_losses_recorded.item()):
            for n in active_names:
                self.initial_losses[n] = max(float(losses[n].detach().item()), 1e-8)
            self._initial_losses_recorded.fill_(True)

        total = None
        effective_weights: Dict[str, float] = {}
        for name, loss_val in losses.items():
            if not availability.get(name, True):
                effective_weights[name] = 0.0
                continue
            w = torch.clamp(self.raw_weights[name], min=1e-4, max=100.0).detach() if name in self.raw_weights else 1.0
            w_val = float(w.item()) if isinstance(w, torch.Tensor) else float(w)
            effective_weights[name] = w_val
            term = w * loss_val
            total = term if total is None else (total + term)
        return total, effective_weights

    def update_weights_from_grad_norms(
        self,
        losses: Mapping[str, torch.Tensor],
        availability: Mapping[str, bool],
        shared_parameters: Iterable[torch.nn.Parameter],
        lr: float = 0.025,
    ) -> Dict[str, float]:
        """Adjust positive weights using relative inverse training rates and gradient norms.

        Note: Must be called BEFORE backward() on the composite loss, passing the last shared
        representation parameters (e.g., feature_fusion or prediction_head parameters).
        """
        active = {n: losses[n] for n in losses if availability.get(n, True) and n in self.raw_weights}
        if len(active) < 2:
            return {}

        grad_norms = compute_gradient_norms(active, shared_parameters)
        weighted_norms = {
            n: float(torch.clamp(self.raw_weights[n], min=1e-4).detach().item()) * grad_norms[n]
            for n in active
        }
        mean_norm = sum(weighted_norms.values()) / max(len(weighted_norms), 1)
        if mean_norm <= 1e-12:
            return grad_norms

        rel_rates = {
            n: max(float(active[n].detach().item()), 1e-8) / self.initial_losses.get(n, 1.0)
            for n in active
        }
        mean_rate = sum(rel_rates.values()) / max(len(rel_rates), 1)
        with torch.no_grad():
            for n in active:
                r_i = rel_rates[n] / max(mean_rate, 1e-8)
                target_norm = mean_norm * (r_i ** self.alpha)
                diff = weighted_norms[n] - target_norm
                updated = torch.clamp(self.raw_weights[n] - lr * diff / max(mean_norm, 1e-8), min=1e-4, max=10.0)
                self.raw_weights[n].copy_(updated)
        return grad_norms
