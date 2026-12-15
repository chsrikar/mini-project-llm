"""Standalone CLI inference script for M1 (never imports M1.training)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support direct execution via `python M1/generate.py` or `python generate.py` inside M1/
_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

from M1.inference.generate import generate_text, load_inference_bundle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Python code using trained M1 checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/M1/best", help="Checkpoint directory.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional tokenizer directory override.")
    parser.add_argument("--prompt", type=str, required=True, help="Python code prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding.")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--stop", action="append", default=None, help="Stop sequence (repeatable).")
    parser.add_argument("--no-cache", action="store_true", help="Disable KV cache.")
    parser.add_argument("--stream", action="store_true", help="Stream generated tokens.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model, tokenizer, cfg, _ = load_inference_bundle(
        checkpoint_dir=args.checkpoint,
        tokenizer_dir=args.tokenizer,
    )
    res = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_sequences=args.stop,
        use_cache=not args.no_cache,
        stream=args.stream,
        seed=args.seed,
    )
    if not args.stream:
        print(res.full_text)
    tok_count = len(res.token_result.generated_ids)
    tps = tok_count / max(res.token_result.elapsed_sec, 1e-9)
    print(
        f"\n[inference] model={cfg.model_name} | new_tokens={tok_count} | "
        f"reason={res.token_result.stopped_reason} | time={res.token_result.elapsed_sec:.3f}s ({tps:.1f} tok/s)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
