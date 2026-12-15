"""Complete M1 decoder-only autoregressive Transformer model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from M1.configs.m1_config import M1Config
from M1.model.embeddings import TokenEmbeddings
from M1.model.rmsnorm import RMSNorm
from M1.model.rope import RotaryPositionalEmbedding
from M1.model.transformer_block import TransformerBlock
from M1.parameter_count import calculate_parameter_count

if TYPE_CHECKING:
    from M1.inference.kv_cache import KVCache


@dataclass
class M1Output:
    """Forward output container supporting logits, optional loss, and optional KV cache."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    past_key_values: KVCache | None = None


class M1Transformer(nn.Module):
    """Llama-style decoder-only Transformer for M1 Python language modeling."""

    def __init__(self, cfg: M1Config, use_sdpa: bool = True) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.gradient_checkpointing = False

        self.tok_embeddings = TokenEmbeddings(
            vocab_size=cfg.vocab_size,
            hidden_dim=cfg.hidden_dim,
            init_std=cfg.init_std,
        )
        self.rotary = RotaryPositionalEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.context_length,
            theta=cfg.rope_theta,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(cfg, layer_idx=i, rotary=self.rotary, use_sdpa=use_sdpa)
                for i in range(cfg.num_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)

        self._init_weights()
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.embedding.weight

        expected_params = calculate_parameter_count(cfg).total_trainable_params
        actual_params = self.num_parameters()
        if actual_params != expected_params:
            raise RuntimeError(
                f"Instantiated parameter count ({actual_params:,}) does not match "
                f"analytical calculation ({expected_params:,})."
            )

    def _init_weights(self) -> None:
        """Initialize weights with normal(0, init_std) and 1/sqrt(2*L) residual scaling."""
        std = self.cfg.init_std
        res_std = (
            std / math.sqrt(2.0 * self.cfg.num_layers)
            if self.cfg.scale_residual_init
            else std
        )

        self.tok_embeddings.reset_parameters()
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if module is self.lm_head:
                    continue
                if name.endswith(".o_proj") or name.endswith(".down_proj"):
                    nn.init.normal_(module.weight, mean=0.0, std=res_std)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def unique_parameters(self) -> list[nn.Parameter]:
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        return params

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.unique_parameters())

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    def create_kv_cache(self) -> "KVCache":
        from M1.inference.kv_cache import KVCache

        return KVCache(self.cfg.num_layers)

    def parameter_groups_for_adamw(self, weight_decay: float) -> list[dict[str, Any]]:
        """Exclude 1D norms and embeddings from weight decay; decay >=2D linear weights."""
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        emb_id = id(self.tok_embeddings.embedding.weight)

        for p in self.unique_parameters():
            if not p.requires_grad:
                continue
            if id(p) == emb_id or p.ndim < 2:
                no_decay.append(p)
            else:
                decay.append(p)

        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values: KVCache | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> M1Output:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape (batch_size, seq_len), got {tuple(input_ids.shape)}.")

        bsz, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("input_ids sequence length must be >= 1.")

        cache = past_key_values
        if use_cache and cache is None:
            cache = self.create_kv_cache()

        past_len = cache.seq_len if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(
                past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long
            ).unsqueeze(0)

        h = self.tok_embeddings(input_ids)

        for block in self.layers:
            if self.training and self.gradient_checkpointing and cache is None:
                def _ckpt_fn(
                    hidden_states: torch.Tensor,
                    mask: torch.Tensor | None,
                    pos_ids: torch.Tensor,
                    blk: TransformerBlock = block,
                ) -> torch.Tensor:
                    out, _ = blk(
                        hidden_states,
                        attention_mask=mask,
                        position_ids=pos_ids,
                        past_key_values=None,
                        use_cache=False,
                    )
                    return out

                h = checkpoint(_ckpt_fn, h, attention_mask, position_ids, use_reentrant=False)
            else:
                h, _ = block(
                    h,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=use_cache,
                )

        h = self.final_norm(h)
        logits = self.lm_head(h)

        loss: torch.Tensor | None = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError(
                    f"labels shape {tuple(labels.shape)} must match input_ids shape {tuple(input_ids.shape)}."
                )
            if seq_len < 2:
                raise ValueError("Need sequence length >= 2 to compute shifted next-token loss.")

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if attention_mask is not None and attention_mask.ndim == 2:
                shift_mask = attention_mask[:, 1:]
                shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)

            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return M1Output(
            logits=logits,
            loss=loss,
            past_key_values=cache if use_cache else None,
        )

    @torch.no_grad()
    def run_init_diagnostics(self, seq_len: int = 32, batch_size: int = 2) -> dict[str, float]:
        """Run a forward pass after initialization and report activation/logit stability metrics."""
        was_training = self.training
        self.eval()
        device = self.tok_embeddings.weight.device
        x = torch.randint(0, self.cfg.vocab_size, (batch_size, seq_len), device=device)

        layer_stds: list[float] = []
        h = self.tok_embeddings(x)
        layer_stds.append(float(h.float().std().item()))
        pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        for block in self.layers:
            h, _ = block(h, position_ids=pos_ids)
            layer_stds.append(float(h.float().std().item()))

        h_final = self.final_norm(h)
        logits = self.lm_head(h_final)
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, self.cfg.vocab_size).float(),
            x[:, 1:].reshape(-1),
        )

        if was_training:
            self.train()

        return {
            "embed_std": layer_stds[0],
            "last_layer_std": layer_stds[-1],
            "max_layer_std": max(layer_stds),
            "logits_std": float(logits.float().std().item()),
            "init_loss": float(loss.item()),
            "expected_random_loss": math.log(self.cfg.vocab_size),
            "all_finite": float(torch.isfinite(logits).all().item()),
        }
