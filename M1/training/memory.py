"""Hardware detection, VRAM monitoring, and T4 memory profiling utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from M1.configs.m1_config import M1Config
from M1.model.transformer import M1Transformer
from M1.parameter_count import calculate_parameter_count


@dataclass
class HardwareSpecs:
    device_type: str
    device_name: str
    vram_total_gb: float
    compute_capability: str | None
    bf16_supported: bool
    cpu_count: int


def detect_hardware(device: torch.device | None = None) -> HardwareSpecs:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpus = os.cpu_count() or 1
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index or 0
        props = torch.cuda.get_device_properties(idx)
        return HardwareSpecs(
            device_type="cuda",
            device_name=props.name,
            vram_total_gb=props.total_memory / (1024.0 ** 3),
            compute_capability=f"{props.major}.{props.minor}",
            bf16_supported=bool(torch.cuda.is_bf16_supported()),
            cpu_count=cpus,
        )
    return HardwareSpecs(
        device_type="cpu",
        device_name="CPU",
        vram_total_gb=0.0,
        compute_capability=None,
        bf16_supported=False,
        cpu_count=cpus,
    )


def get_gpu_memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0}
    idx = device.index or 0
    return {
        "allocated_mb": torch.cuda.memory_allocated(idx) / (1024.0 ** 2),
        "reserved_mb": torch.cuda.memory_reserved(idx) / (1024.0 ** 2),
        "max_allocated_mb": torch.cuda.max_memory_allocated(idx) / (1024.0 ** 2),
    }


def estimate_memory_breakdown_gb(cfg: M1Config, micro_batch_size: int | None = None) -> dict[str, float]:
    """Analytical VRAM breakdown in GB for mixed-precision AdamW training."""
    n_params = calculate_parameter_count(cfg).total_trainable_params
    bsz = micro_batch_size or cfg.micro_batch_size
    seq = cfg.context_length

    # Mixed-precision training: fp32 master copy (4B) or fp16 params (2B) + fp32 AdamW m,v (8B) + grads (2B/4B)
    # Standard AMP with fp32 model params + fp32 AdamW states + fp32 grads = 16 bytes/param;
    # Keeping fp16 model + grads with fp32 optimizer states = ~12 bytes/param.
    model_fp32_gb = (n_params * 4.0) / (1024.0 ** 3)
    grads_gb = (n_params * 4.0) / (1024.0 ** 3)
    adam_states_gb = (n_params * 8.0) / (1024.0 ** 3)

    # Rough activation estimate per layer (residual + QKV + attn + MLP intermediates in fp16)
    bytes_per_elem = 2.0
    per_layer_act = bsz * seq * (6 * cfg.hidden_dim + 3 * cfg.intermediate_dim) * bytes_per_elem
    if cfg.gradient_checkpointing:
        # Store only layer input checkpoints + 1 active layer during backward + logits
        act_bytes = (cfg.num_layers * bsz * seq * cfg.hidden_dim * bytes_per_elem) + (2.0 * per_layer_act)
    else:
        act_bytes = cfg.num_layers * per_layer_act
    logits_bytes = bsz * seq * cfg.vocab_size * 4.0  # fp32 CE logits
    act_gb = (act_bytes + logits_bytes) / (1024.0 ** 3)

    total_gb = model_fp32_gb + grads_gb + adam_states_gb + act_gb
    return {
        "params_fp32_gb": round(model_fp32_gb, 3),
        "grads_fp32_gb": round(grads_gb, 3),
        "adam_states_gb": round(adam_states_gb, 3),
        "activations_est_gb": round(act_gb, 3),
        "total_est_gb": round(total_gb, 3),
    }


def recommend_t4_settings(cfg: M1Config, specs: HardwareSpecs) -> dict[str, Any]:
    """Recommend conservative memory-safe training settings based on detected VRAM."""
    vram = specs.vram_total_gb
    if specs.device_type != "cuda":
        return {
            "precision": "fp32",
            "micro_batch_size": 1 if cfg.mode == "M1" else cfg.micro_batch_size,
            "gradient_checkpointing": cfg.mode == "M1",
            "note": "CPU mode detected; use DEBUG mode for fast local validation.",
        }

    # On 16GB T4: fp16 + gradient checkpointing + micro_batch_size 1 or 2 keeps peak VRAM comfortably < 12GB.
    rec_precision = "bf16" if specs.bf16_supported else "fp16"
    rec_micro_batch = 1 if vram <= 16.5 else 2
    rec_grad_ckpt = True if vram <= 24.0 else cfg.gradient_checkpointing
    return {
        "precision": rec_precision,
        "micro_batch_size": rec_micro_batch,
        "gradient_accumulation_steps": max(1, (cfg.micro_batch_size * cfg.gradient_accumulation_steps) // rec_micro_batch),
        "gradient_checkpointing": rec_grad_ckpt,
        "est_vram_gb": estimate_memory_breakdown_gb(cfg, micro_batch_size=rec_micro_batch),
    }


def profile_training_step_memory(
    model: M1Transformer,
    cfg: M1Config,
    device: torch.device,
    batch_size: int | None = None,
    seq_len: int | None = None,
) -> dict[str, float]:
    """Run one measured forward+backward step and report actual memory usage."""
    bsz = batch_size or cfg.micro_batch_size
    t_len = seq_len or cfg.context_length
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    x = torch.randint(0, cfg.vocab_size, (bsz, t_len), device=device)
    from M1.training.precision import autocast_context, resolve_precision

    _, dtype = resolve_precision(cfg.precision, device)
    with autocast_context(device, dtype):
        out = model(x, labels=x)
        assert out.loss is not None
    out.loss.backward()
    model.zero_grad(set_to_none=True)

    stats = get_gpu_memory_stats(device)
    stats["batch_size"] = float(bsz)
    stats["seq_len"] = float(t_len)
    return stats
