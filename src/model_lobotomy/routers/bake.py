"""Routes: bake. Bake a Delete into a copy of the weights.

Local prototype. The bake loads the source model on CPU, changes
the loaded copy, and writes a new directory under models/baked/.
The source model never changes and no guard runs. Helpers live in
server_helpers. State lives in server_state.STATE.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException

from model_lobotomy import bake as bake_mod
from model_lobotomy import jobs_store, patch as patch_mod, steer
from model_lobotomy import refusal_bake as refusal_mod
from model_lobotomy import server_helpers as helpers
from model_lobotomy.server_schemas import BakeRefusalRequest, BakeRequest
from model_lobotomy.server_state import STATE

router = APIRouter()

_BAKE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _baked_root() -> Path:
    return bake_mod.default_baked_root()


def list_baked() -> list[dict]:
    """Baked copies on disk, newest first, from their bake.json."""
    root = _baked_root()
    out = []
    if root.is_dir():
        for rec in sorted(root.glob("*/bake.json"),
                          key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(rec.read_text())
            except ValueError:
                continue
            data["bake_id"] = rec.parent.name
            data["path"] = str(rec.parent)
            out.append(data)
    return out


@router.get("/api/bake")
def bake_list():
    """List baked model copies on this machine."""
    return {"baked": list_baked()}


@router.post("/api/bake/refusal")
def bake_refusal(req: BakeRefusalRequest):
    """Bake per-layer refusal ablation into a model copy.

    One pass, no search, no guard gate. Local research only.
    """
    if STATE.no_model:
        raise HTTPException(503, "Weights are not loaded "
                                 "(MODEL_LOBOTOMY_NO_MODEL is set). "
                                 "Restart without it to bake.")
    model_id = req.model_id.strip()
    if not model_id:
        try:
            model_id = helpers.get_engine().model_id
        except Exception as e:
            raise HTTPException(422, "Give a model_id; no model "
                                     "is warm to copy.") from e
    if not STATE.install_lock.acquire(blocking=False):
        raise HTTPException(409, "An install, verify or bake is "
                                 "running. Wait for it to finish.")
    try:
        t0 = time.perf_counter()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9]+", "-", model_id).strip("-")
        bake_id = f"refusal-{slug}-bake-{stamp}"
        out_dir = _baked_root() / bake_id
        try:
            record = refusal_mod.bake_refusal_copy(
                model_id, out_dir, model_id=model_id)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(422, f"The bake failed: {e}") from e
        return {**record, "bake_id": bake_id, "path": str(out_dir),
                "mode": "refusal",
                "seconds": round(time.perf_counter() - t0, 1)}
    finally:
        STATE.install_lock.release()


@router.post("/api/bake")
def bake_create(req: BakeRequest):
    """Bake a trait's patch direction into a model copy.

    mode "delete" erases the direction from every residual-stream
    writer. mode "add" bakes the tested dose as an always-on push
    at the patch layer. No guard runs in either mode.
    """
    if req.mode not in ("delete", "add"):
        raise HTTPException(400, "mode must be 'delete' or 'add'.")
    if STATE.no_model:
        raise HTTPException(503, "Weights are not loaded "
                                 "(MODEL_LOBOTOMY_NO_MODEL is set). "
                                 "Restart without it to bake.")
    job_dir = helpers._trait_job_dir(req.trait_id)
    patch_path = jobs_store.WorkPaths(job_dir / "trait").patch
    if not patch_path.is_file():
        raise HTTPException(422, f"Trait {req.trait_id} has no saved "
                                 f"patch to bake.")
    try:
        loaded = patch_mod.load_patch(patch_path)
    except patch_mod.PatchRejected as e:
        raise HTTPException(422, f"The patch did not load: {e}") from e
    if "direction" not in loaded:
        raise HTTPException(422, "Multi patches have no single "
                                 "direction; bake takes a "
                                 "single-layer patch.")
    meta = loaded["meta"]
    model_id = (meta.get("fingerprint") or {}).get("model_id")
    if not model_id:
        raise HTTPException(422, "The patch names no model to bake.")
    if not STATE.install_lock.acquire(blocking=False):
        raise HTTPException(409, "An install, verify or bake is "
                                 "running. Wait for it to finish.")
    try:
        t0 = time.perf_counter()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bake_id = f"{req.trait_id}-bake-{req.mode}-{stamp}"
        if not _BAKE_ID_RE.fullmatch(bake_id):
            raise HTTPException(400, "The trait id makes a bad "
                                     "bake name.")
        out_dir = _baked_root() / bake_id
        try:
            tok = steer.load_tokenizer(model_id)
            if req.mode == "add":
                if meta.get("scale") is None:
                    raise HTTPException(
                        422, "The patch has no scale; cannot set "
                             "the baked push strength.")
                strength = patch_mod.signed_dose(meta) * float(
                    meta["scale"])
                record = bake_mod.bake_add_copy(
                    model_id, out_dir, loaded["direction"],
                    layer=int(meta["layer"]), strength=strength,
                    model_id=model_id, trait=meta.get("trait"),
                    tokenizer=tok)
            else:
                record = bake_mod.bake_ablation_copy(
                    model_id, out_dir, loaded["direction"],
                    model_id=model_id, trait=meta.get("trait"),
                    layer=meta.get("layer"), tokenizer=tok)
        except HTTPException:
            raise
        except (ValueError, RuntimeError) as e:
            raise HTTPException(422, f"The bake failed: {e}") from e
        return {**record, "bake_id": bake_id, "path": str(out_dir),
                "mode": req.mode,
                "seconds": round(time.perf_counter() - t0, 1)}
    finally:
        STATE.install_lock.release()
