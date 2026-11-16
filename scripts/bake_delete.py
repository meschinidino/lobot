"""Bake a patch direction as a Delete into a copy of the model.

Reads a .lobot patch, loads the model named in its fingerprint,
removes the patch direction from every residual-stream writer,
and saves the changed copy to a new directory. The source model
never changes. Local prototype: no guard run, no publishing.

Needs the model lane (loads weights). Takes a GPU slot.

Run:
    uv run python scripts/bake_delete.py jobs/<job>/trait/knob.lobot \
        --out models/baked/<name>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model_lobotomy import bake, gpu_lock, patch as patch_mod, steer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("patch", help=".lobot patch file with the direction")
    ap.add_argument("--out", required=True,
                    help="new directory for the baked model copy")
    ap.add_argument("--model", default=None,
                    help="model id or path (default: patch fingerprint)")
    args = ap.parse_args(argv)
    loaded = patch_mod.load_patch(args.patch)
    meta = loaded["meta"]
    if "direction" not in loaded:
        print("[bake] multi patches have no single direction; "
              "bake takes a single-layer patch", flush=True)
        return 2
    model_id = args.model or (meta.get("fingerprint") or {}).get("model_id")
    if not model_id:
        print("[bake] no model: pass --model", flush=True)
        return 2
    try:
        gpu_lock.acquire("bake_delete")
    except gpu_lock.GpuBusy as e:
        print(f"[bake] {e}", flush=True)
        return 3
    try:
        tok = steer.load_tokenizer(model_id)
        record = bake.bake_ablation_copy(
            model_id, args.out, loaded["direction"],
            model_id=model_id, trait=meta.get("trait"),
            layer=meta.get("layer"), tokenizer=tok)
    finally:
        gpu_lock.release()
    print(f"[bake] trait {record['trait']} model {record['model_id']}",
          flush=True)
    print(f"[bake] matrices changed: {record['matrices']} "
          f"({record['layers']} layers + embedding)", flush=True)
    print(f"[bake] max component left along direction: "
          f"{record['max_component_after']:.2e}", flush=True)
    print(f"[bake] wrote copy to {args.out} (source untouched; "
          f"guard not run; local only)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
