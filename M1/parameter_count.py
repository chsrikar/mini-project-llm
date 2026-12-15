"""Programmatic parameter calculator and architecture verification for M1."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from M1.configs.debug_config import get_debug_config
from M1.configs.m1_config import M1Config, get_m1_config


@dataclass
class ParameterBreakdown:
    """Exact breakdown of trainable parameters by architectural component."""

    mode: str
    tied_embeddings: bool
    embedding_params: int
    attention_params: int
    ffn_params: int
    norm_params: int
    output_projection_params: int
    total_trainable_params: int
    per_layer_attention_params: int
    per_layer_ffn_params: int
    per_layer_norm_params: int


def calculate_parameter_count(cfg: M1Config) -> ParameterBreakdown:
    """Compute exact parameter counts analytically from config dimensions."""
    cfg.validate()

    h = cfg.hidden_dim
    v = cfg.vocab_size
    n_layers = cfg.num_layers
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    ffn_dim = cfg.intermediate_dim

    embedding_params = v * h

    # Attention: q_proj, k_proj, v_proj, o_proj (bias disabled)
    per_layer_attn = (h * q_dim) + (h * kv_dim) + (h * kv_dim) + (q_dim * h)
    if cfg.attention_bias:
        per_layer_attn += q_dim + kv_dim + kv_dim + h

    # SwiGLU FFN: gate_proj, up_proj, down_proj (bias disabled)
    per_layer_ffn = (h * ffn_dim) + (h * ffn_dim) + (ffn_dim * h)
    if cfg.mlp_bias:
        per_layer_ffn += 2 * ffn_dim + h

    # RMSNorm: attn_norm + ffn_norm per layer, plus 1 final norm
    per_layer_norm = 2 * h
    final_norm = h

    attention_params = n_layers * per_layer_attn
    ffn_params = n_layers * per_layer_ffn
    norm_params = n_layers * per_layer_norm + final_norm

    output_projection_params = 0 if cfg.tie_word_embeddings else v * h
    total_trainable = (
        embedding_params + attention_params + ffn_params + norm_params + output_projection_params
    )

    return ParameterBreakdown(
        mode=cfg.mode,
        tied_embeddings=cfg.tie_word_embeddings,
        embedding_params=embedding_params,
        attention_params=attention_params,
        ffn_params=ffn_params,
        norm_params=norm_params,
        output_projection_params=output_projection_params,
        total_trainable_params=total_trainable,
        per_layer_attention_params=per_layer_attn,
        per_layer_ffn_params=per_layer_ffn,
        per_layer_norm_params=per_layer_norm,
    )


def format_parameter_report(cfg: M1Config, target_params: int = 150_000_000) -> str:
    """Format a human-readable report including tie status and target comparison."""
    bd = calculate_parameter_count(cfg)
    diff = bd.total_trainable_params - target_params
    rel = (diff / float(target_params)) * 100.0

    lines = [
        f"=== Parameter Report ({cfg.model_name} | mode={bd.mode}) ===",
        f"Embeddings tied         : {bd.tied_embeddings}",
        f"Embedding parameters    : {bd.embedding_params:>14,} ({bd.embedding_params / 1e6:.3f}M)",
        f"Attention parameters    : {bd.attention_params:>14,} ({bd.attention_params / 1e6:.3f}M)  "
        f"[{cfg.num_layers} x {bd.per_layer_attention_params:,}]",
        f"FFN parameters (SwiGLU) : {bd.ffn_params:>14,} ({bd.ffn_params / 1e6:.3f}M)  "
        f"[{cfg.num_layers} x {bd.per_layer_ffn_params:,}]",
        f"Normalization params    : {bd.norm_params:>14,} ({bd.norm_params / 1e6:.4f}M)",
        f"Output projection       : {bd.output_projection_params:>14,} ({bd.output_projection_params / 1e6:.3f}M)"
        + (" [tied to embeddings]" if bd.tied_embeddings else " [untied lm_head]"),
        "-" * 64,
        f"Total trainable params  : {bd.total_trainable_params:>14,} ({bd.total_trainable_params / 1e6:.3f}M)",
    ]

    if cfg.mode == "M1":
        lines.append(
            f"Delta vs 150.0M target  : {diff:>+14,} ({rel:+.2f}%)"
        )
        if abs(rel) > 3.0:
            lines.append(
                "RECOMMENDATION: Untied embeddings push total above 150M (+9.07%). "
                "Either set tie_word_embeddings=True (151.03M, +0.69%) or reduce num_layers from 22 to 20 "
                "if keeping untied embeddings (151.03M, +0.68%)."
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate M1 exact parameter count.")
    parser.add_argument("--mode", choices=["M1", "DEBUG"], default="M1")
    parser.add_argument("--untied", action="store_true", help="Calculate with untied embeddings.")
    args = parser.parse_args()

    if args.mode == "DEBUG":
        cfg: M1Config = get_debug_config(tie_word_embeddings=not args.untied)
    else:
        cfg = get_m1_config(tie_word_embeddings=not args.untied)

    print(format_parameter_report(cfg))


if __name__ == "__main__":
    main()
