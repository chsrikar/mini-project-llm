"""Standalone autoregressive inference engine for M1 (no training imports)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from M1.configs.m1_config import M1Config
from M1.inference.kv_cache import KVCache
from M1.inference.sampling import sample_next_token
from M1.model.transformer import M1Transformer
from M1.tokenizer.tokenizer import M1Tokenizer


@dataclass
class GenerationResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    full_ids: list[int]
    stopped_reason: str
    elapsed_sec: float
    kv_cache_bytes: int


@dataclass
class TextGenerationResult:
    prompt: str
    generated_text: str
    full_text: str
    token_result: GenerationResult


def load_inference_bundle(
    checkpoint_dir: str | Path,
    tokenizer_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[M1Transformer, M1Tokenizer, M1Config, dict[str, Any]]:
    """Load M1 model, config, and tokenizer independently of the training package."""
    ckpt_path = Path(checkpoint_dir)
    cfg_file = ckpt_path / "config.json"
    model_file = ckpt_path / "model_state.pt"
    meta_file = ckpt_path / "metadata.json"

    if not cfg_file.exists() or not model_file.exists():
        raise FileNotFoundError(
            f"Checkpoint directory '{ckpt_path}' must contain config.json and model_state.pt."
        )

    cfg = M1Config.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
    metadata = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = M1Transformer(cfg)
    state_dict = torch.load(model_file, map_location=target_device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(target_device)
    model.eval()

    tok_path = Path(tokenizer_dir) if tokenizer_dir is not None else (ckpt_path / "tokenizer")
    tokenizer = M1Tokenizer.load(tok_path)
    return model, tokenizer, cfg, metadata


@torch.no_grad()
def generate_tokens(
    model: M1Transformer,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    eos_id: int | None = None,
    use_cache: bool = True,
    stream_callback: Callable[[int], None] | None = None,
    generator: torch.Generator | None = None,
    stop_check_fn: Callable[[list[int]], bool] | None = None,
) -> GenerationResult:
    """Autoregressively generate token IDs from `prompt_ids`."""
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least 1 token.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0.")

    model.eval()
    device = model.tok_embeddings.weight.device
    max_ctx = model.cfg.context_length

    prompt_list = [int(t) for t in prompt_ids]
    if len(prompt_list) > max_ctx:
        prompt_list = prompt_list[-max_ctx:]

    generated: list[int] = []
    full_ids = list(prompt_list)
    stopped_reason = "max_new_tokens"

    t0 = time.perf_counter()
    cache: KVCache | None = model.create_kv_cache() if use_cache else None

    if max_new_tokens == 0:
        return GenerationResult(
            prompt_ids=prompt_list,
            generated_ids=[],
            full_ids=full_ids,
            stopped_reason="max_new_tokens",
            elapsed_sec=0.0,
            kv_cache_bytes=0,
        )

    # Prefill step
    inp = torch.tensor([prompt_list], dtype=torch.long, device=device)
    out = model(inp, use_cache=use_cache, past_key_values=cache)
    next_logits = out.logits[0, -1, :]

    for step in range(max_new_tokens):
        if len(full_ids) >= max_ctx:
            stopped_reason = "context_length"
            break

        next_tok = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generated_ids=full_ids,
            generator=generator,
        )
        generated.append(next_tok)
        full_ids.append(next_tok)

        if stream_callback is not None:
            stream_callback(next_tok)

        if eos_id is not None and next_tok == eos_id:
            stopped_reason = "eos"
            break

        if stop_check_fn is not None and stop_check_fn(generated):
            stopped_reason = "stop_sequence"
            break

        if step + 1 >= max_new_tokens or len(full_ids) >= max_ctx:
            if len(full_ids) >= max_ctx and step + 1 < max_new_tokens:
                stopped_reason = "context_length"
            break

        if use_cache:
            step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            step_out = model(step_inp, use_cache=True, past_key_values=cache)
        else:
            step_inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            step_out = model(step_inp, use_cache=False)
        next_logits = step_out.logits[0, -1, :]

    elapsed = time.perf_counter() - t0
    cache_bytes = cache.memory_bytes() if cache is not None else 0
    return GenerationResult(
        prompt_ids=prompt_list,
        generated_ids=generated,
        full_ids=full_ids,
        stopped_reason=stopped_reason,
        elapsed_sec=elapsed,
        kv_cache_bytes=cache_bytes,
    )


def generate_text(
    model: M1Transformer,
    tokenizer: M1Tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    stop_sequences: Sequence[str] | None = None,
    use_cache: bool = True,
    add_bos: bool = True,
    stream: bool = False,
    seed: int | None = None,
) -> TextGenerationResult:
    """High-level Python text generation with stop-sequence and EOS handling."""
    prompt_ids = tokenizer.encode(prompt, add_bos=add_bos)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    gen = None
    if seed is not None:
        device = model.tok_embeddings.weight.device
        gen = torch.Generator(device=device).manual_seed(seed)

    stops = [s for s in (stop_sequences or ()) if s]

    def _hit_stop(gen_ids: list[int]) -> bool:
        if not stops:
            return False
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return any(s in text for s in stops)

    stream_cb: Callable[[int], None] | None = None
    if stream:
        prev_len = {"n": 0}
        buf: list[int] = []

        def _on_tok(tid: int) -> None:
            buf.append(tid)
            decoded = tokenizer.decode(buf, skip_special_tokens=True)
            chunk = decoded[prev_len["n"] :]
            if chunk:
                print(chunk, end="", flush=True)
                prev_len["n"] = len(decoded)

        stream_cb = _on_tok

    tok_res = generate_tokens(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_id=tokenizer.eos_id,
        use_cache=use_cache,
        stream_callback=stream_cb,
        generator=gen,
        stop_check_fn=_hit_stop if stops else None,
    )
    if stream:
        print()

    gen_text = tokenizer.decode(tok_res.generated_ids, skip_special_tokens=True)
    if stops:
        earliest: int | None = None
        for s in stops:
            idx = gen_text.find(s)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            gen_text = gen_text[:earliest]

    return TextGenerationResult(
        prompt=prompt,
        generated_text=gen_text,
        full_text=prompt + gen_text,
        token_result=tok_res,
    )
