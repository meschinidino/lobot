"""Bake a Delete or an additive push into a copy of the weights.

Local prototype only. This module never edits a source model in
place through its file API: `bake_ablation_copy` loads the source,
changes the loaded copy, and writes a new model directory. Delete
the output directory and the change is gone.

Math. Run-time Delete does `out -= (out.u) u` at one layer, where
`u` is a unit direction in the residual stream. The baked form
removes `u` from every matrix that writes to the residual stream:
the token embedding, and each block's attention `o_proj` and MLP
`down_proj`. After the bake, no block can write a component along
`u`, so the direction cannot re-enter the stream in later layers.
The baked effect is therefore global. It is not a token-for-token
copy of the single-layer run-time hook. Compare the two on prompts
before you trust a baked model.

The guard does not run here. `bake.json` in the output says so.
Do not publish or share a baked model from this prototype.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from model_lobotomy import steer

BAKE_KIND = "baked-ablation"
BAKE_VERSION = "bake-v1"


def default_baked_root() -> Path:
    """Where baked copies live: <repo>/models/baked (git-ignored)."""
    return Path(__file__).resolve().parents[2] / "models" / "baked"


def unit_direction(direction) -> torch.Tensor:
    """Return `direction` as a float32 unit tensor. Fail loudly."""
    u = torch.as_tensor(direction, dtype=torch.float32).detach().clone()
    if u.ndim != 1:
        raise ValueError(f"direction must be 1-D, got shape {tuple(u.shape)}")
    if not bool(torch.isfinite(u).all()):
        raise ValueError("direction has non-finite values")
    norm = float(u.norm())
    if norm <= 0:
        raise ValueError("direction has zero norm")
    return u / norm


def orthogonalize_rows(weight: torch.Tensor, unit: torch.Tensor) -> float:
    """Remove `unit` from the output space of a [hidden, in] weight.

    Sets W <- (I - u u^T) W in place. Returns the largest absolute
    component along `unit` left in any output row (near zero).
    """
    u = unit.to(dtype=torch.float32)
    w = weight.detach().to(torch.float32)
    if w.ndim != 2 or w.shape[0] != u.shape[0]:
        raise ValueError(
            f"row weight shape {tuple(w.shape)} does not match "
            f"direction dim {u.shape[0]}")
    w -= torch.outer(u, u @ w)
    with torch.no_grad():
        weight.copy_(w.to(weight.dtype))
    return float((u @ weight.detach().to(torch.float32)).abs().max())


def orthogonalize_cols(weight: torch.Tensor, unit: torch.Tensor) -> float:
    """Remove `unit` from each row of a [vocab, hidden] weight.

    Sets W <- W (I - u u^T) in place. Use for the token embedding,
    whose rows are residual-stream vectors. Returns the largest
    absolute component along `unit` left in any row (near zero).
    """
    u = unit.to(dtype=torch.float32)
    w = weight.detach().to(torch.float32)
    if w.ndim != 2 or w.shape[1] != u.shape[0]:
        raise ValueError(
            f"col weight shape {tuple(w.shape)} does not match "
            f"direction dim {u.shape[0]}")
    w -= torch.outer(w @ u, u)
    with torch.no_grad():
        weight.copy_(w.to(weight.dtype))
    return float((weight.detach().to(torch.float32) @ u).abs().max())


def residual_writers(model, spec) -> list:
    """List (name, weight, kind) for every residual-stream writer.

    kind is "rows" for [hidden, in] Linear weights and "cols" for
    the [vocab, hidden] embedding. Fails loudly on a path mismatch.
    """
    out = []
    emb = model.get_input_embeddings()
    if emb is None or getattr(emb, "weight", None) is None:
        raise RuntimeError("model has no input embedding weight")
    out.append(("embed_tokens", emb.weight, "cols"))
    for layer in range(spec.layers):
        block = steer.resolve_block(model, layer, spec)
        for attr, label in (("self_attn.o_proj", "o_proj"),
                            ("mlp.down_proj", "down_proj")):
            mod = block
            for part in attr.split("."):
                mod = getattr(mod, part, None)
                if mod is None:
                    raise RuntimeError(
                        f"module path mismatch: no {attr} at layer {layer}")
            if not isinstance(mod, torch.nn.Linear):
                raise RuntimeError(
                    f"module path mismatch: {attr} at L{layer} is "
                    f"{type(mod)}, not Linear")
            out.append((f"layers.{layer}.{label}", mod.weight, "rows"))
    return out


def _orthogonalize_writers(model, unit_for_layer, spec) -> float:
    """Orthogonalize every writer against its layer's unit direction.

    `unit_for_layer(layer)` returns the unit tensor for a layer.
    The embedding writes the stream before layer 0, so it uses
    layer 0's direction. Returns the worst component left.
    """
    writers = residual_writers(model, spec)
    worst = 0.0
    for name, weight, kind in writers:
        layer = 0 if name == "embed_tokens" else int(
            name.split(".")[1])
        u = unit_for_layer(layer)
        if kind == "rows":
            left = orthogonalize_rows(weight, u)
        else:
            left = orthogonalize_cols(weight, u)
        worst = max(worst, left)
    return worst


def bake_ablation_in_place(model, direction, spec) -> dict:
    """Orthogonalize every residual writer of `model` against `direction`.

    Changes the loaded model. The caller owns the copy. Returns
    bake stats with the worst component left along the direction.
    """
    u = unit_direction(direction)
    if u.shape[0] != spec.hidden:
        raise ValueError(
            f"direction dim {u.shape[0]} != model hidden {spec.hidden}")
    worst = _orthogonalize_writers(model, lambda _L: u, spec)
    writers = 1 + 2 * spec.layers
    return {"kind": BAKE_KIND, "version": BAKE_VERSION,
            "matrices": writers, "layers": spec.layers,
            "max_component_after": worst,
            "direction_sha256": hashlib.sha256(
                u.numpy().tobytes()).hexdigest()}


def bake_ablation_layers_in_place(model, directions, spec) -> dict:
    """Orthogonalize each layer's writers against that layer's direction.

    `directions` maps every layer index to a direction for that
    layer (Heretic-style: one refusal direction per layer, from
    that layer's activations). The embedding uses layer 0's
    direction. A missing layer fails loudly before any change.
    """
    units = {}
    for layer in range(spec.layers):
        if layer not in directions:
            raise ValueError(
                f"directions miss layer {layer}; per-layer bake "
                f"needs every layer 0..{spec.layers - 1}")
        u = unit_direction(directions[layer])
        if u.shape[0] != spec.hidden:
            raise ValueError(
                f"layer {layer} direction dim {u.shape[0]} != "
                f"model hidden {spec.hidden}")
        units[layer] = u
    worst = _orthogonalize_writers(model, lambda L: units[L], spec)
    digest = hashlib.sha256()
    for layer in range(spec.layers):
        digest.update(units[layer].numpy().tobytes())
    return {"kind": "baked-ablation-layers", "version": BAKE_VERSION,
            "matrices": 1 + 2 * spec.layers, "layers": spec.layers,
            "max_component_after": worst,
            "direction_sha256": digest.hexdigest()}


def bake_add_in_place(model, direction, *, layer: int, strength: float,
                      spec) -> dict:
    """Bake a constant residual-stream push into one layer, in place.

    Run-time steering adds `strength * u` at a block output. A
    Llama block adds its MLP output to the same residual stream,
    so a `down_proj` bias of `strength * u` at that layer adds the
    same constant at the same place, for every token. The model
    config gains `mlp_bias=True` and every MLP Linear gains a bias
    (zero except the target `down_proj`), so a plain reload keeps
    the push. Models whose config has no `mlp_bias` fail loudly.
    """
    u = unit_direction(direction)
    if u.shape[0] != spec.hidden:
        raise ValueError(
            f"direction dim {u.shape[0]} != model hidden {spec.hidden}")
    if not 0 <= layer < spec.layers:
        raise ValueError(f"layer {layer} out of bounds [0,{spec.layers})")
    if not torch.isfinite(torch.tensor(strength)) or strength == 0:
        raise ValueError("strength must be a non-zero finite number")
    cfg = steer.text_config(model)
    if not hasattr(cfg, "mlp_bias"):
        raise RuntimeError(
            "this model config has no mlp_bias; additive bake is "
            "unsupported for it")
    push = (u * float(strength))
    for L in range(spec.layers):
        block = steer.resolve_block(model, L, spec)
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(block.mlp, name, None)
            if not isinstance(mod, torch.nn.Linear):
                raise RuntimeError(
                    f"module path mismatch: no mlp.{name} at layer {L}")
            if mod.bias is None:
                mod.bias = torch.nn.Parameter(
                    torch.zeros(mod.out_features, dtype=mod.weight.dtype,
                                device=mod.weight.device))
            else:
                with torch.no_grad():
                    mod.bias.zero_()
        if L == layer:
            with torch.no_grad():
                block.mlp.down_proj.bias.copy_(
                    push.to(block.mlp.down_proj.bias.dtype))
    cfg.mlp_bias = True
    return {"kind": "baked-add", "version": BAKE_VERSION,
            "layer": int(layer), "strength": float(strength),
            "direction_sha256": hashlib.sha256(
                u.numpy().tobytes()).hexdigest()}


def _spec_for(model, model_id):
    if model_id:
        return steer.get_spec(model_id)
    cfg = steer.text_config(model)
    block_path = ("qwen" if hasattr(getattr(model, "model", None),
                                    "language_model") else "llama")
    return steer.ModelSpec("local-copy", cfg.num_hidden_layers,
                           cfg.hidden_size, cfg.intermediate_size,
                           block_path, False)


def bake_ablation_copy(source, out_dir, direction, *, model_id=None,
                       trait=None, layer=None, load_fn=None,
                       save_fn=None, tokenizer=None, spec=None) -> dict:
    """Load `source`, bake the ablation, and save a new model at `out_dir`.

    `source` is a model id or a local path. The output directory
    must not exist yet and must not be the source. The source on
    disk never changes. Writes `bake.json` next to the weights.
    Local use only: no guard run, no registry entry.
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}")
    src_path = Path(source)
    if src_path.exists() and out.resolve() == src_path.resolve():
        raise ValueError("output must not be the source model")
    if load_fn is not None:
        model = load_fn(source)
    else:
        if model_id is None:
            raise ValueError("model_id is required without a load_fn")
        cls = steer.model_class_for(model_id)
        model = cls.from_pretrained(source, dtype=torch.float16)
        model.eval()
    if spec is None:
        spec = _spec_for(model, model_id)
    stats = bake_ablation_in_place(model, direction, spec)
    return _save_baked_copy(
        model, out, stats, source=source, model_id=model_id,
        trait=trait, layer=layer, save_fn=save_fn, tokenizer=tokenizer,
        note="Baked ablation is global, not the single-layer "
             "run-time hook. Verify on prompts before use.")


def _save_baked_copy(model, out, stats, *, source, model_id, trait,
                     layer, save_fn, tokenizer, note) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if save_fn is not None:
        save_fn(model, out)
    else:
        model.save_pretrained(out)
    if tokenizer is not None:
        tokenizer.save_pretrained(out)
    record = {**stats, "source": str(source), "model_id": model_id,
              "trait": trait, "patch_layer": layer,
              "local_only": True, "guard": "not run (prototype)",
              "note": note}
    (out / "bake.json").write_text(json.dumps(record, indent=2))
    return record


def bake_add_copy(source, out_dir, direction, *, layer: int,
                  strength: float, model_id=None, trait=None,
                  load_fn=None, save_fn=None, tokenizer=None,
                  spec=None) -> dict:
    """Load `source`, bake a constant push at `layer`, save at `out_dir`.

    Same copy rules as `bake_ablation_copy`: new directory only,
    the source on disk never changes, no guard run.
    """
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}")
    src_path = Path(source)
    if src_path.exists() and out.resolve() == src_path.resolve():
        raise ValueError("output must not be the source model")
    if load_fn is not None:
        model = load_fn(source)
    else:
        if model_id is None:
            raise ValueError("model_id is required without a load_fn")
        cls = steer.model_class_for(model_id)
        model = cls.from_pretrained(source, dtype=torch.float16)
        model.eval()
    if spec is None:
        spec = _spec_for(model, model_id)
    stats = bake_add_in_place(model, direction, layer=layer,
                              strength=strength, spec=spec)
    return _save_baked_copy(
        model, out, stats, source=source, model_id=model_id,
        trait=trait, layer=layer, save_fn=save_fn, tokenizer=tokenizer,
        note="Baked push is always on at the tested dose. "
             "Verify on prompts before use.")
