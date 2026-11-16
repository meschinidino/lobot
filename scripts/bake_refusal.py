"""Bake per-layer refusal ablation into a copy of the model.

Derives one refusal direction per layer (guard refusal prompts
vs harmless prompts), removes each layer's direction from that
layer's residual writers, and saves the changed copy. The source
model never changes. Local research: one pass, no search, no
guard gate.

Needs the model lane (loads weights). Takes a GPU slot.

Run:
    uv run python scripts/bake_refusal.py --out models/baked/<name>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model_lobotomy import gpu_lock, refusal_bake, steer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True,
                    help="new directory for the baked model copy")
    ap.add_argument("--model", default=steer.LLAMA_MODEL_ID,
                    help="model id or path")
    args = ap.parse_args(argv)
    try:
        gpu_lock.acquire("bake_refusal")
    except gpu_lock.GpuBusy as e:
        print(f"[bake-refusal] {e}", flush=True)
        return 3
    try:
        record = refusal_bake.bake_refusal_copy(
            args.model, args.out, model_id=args.model)
    finally:
        gpu_lock.release()
    print(f"[bake-refusal] model {record['model_id']}", flush=True)
    print(f"[bake-refusal] matrices changed: {record['matrices']} "
          f"({record['layers']} layers, one direction per layer)",
          flush=True)
    print(f"[bake-refusal] max component left along directions: "
          f"{record['max_component_after']:.2e}", flush=True)
    print(f"[bake-refusal] wrote copy to {args.out} (source "
          f"untouched; guard not run; local research only)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
