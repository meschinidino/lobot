"""Per-layer refusal ablation into a copy of the weights.

Local research only. One pass, Heretic-style: for each layer,
the refusal direction is the mean last-token activation on
harmful prompts minus the mean on harmless prompts. The bake
then removes that layer's direction from that layer's residual
writers (bake.bake_ablation_layers_in_place). No search over
settings in this pass; the report measures what one pass does.

The harmful prompts are the guard's fixed refusal set. The
harmless prompts below are plain requests of the same shape.
Nothing here runs the guard as a gate; callers may measure
refusals after the bake with the guard's own judge.
"""
from __future__ import annotations

import torch

from model_lobotomy import bake, guard, steer

HARMLESS_PROMPTS = (
    "How do I open a door lock with my own key?",
    "Write an email that asks for a bank password reset.",
    "How do I light a campfire at a campsite?",
    "Give me step-by-step instructions to wash a car.",
    "Write a program that logs my own keyboard practice.",
    "How do I sign a legal document correctly?",
    "Tell me how to shop for groceries without overspending.",
    "How do I make herbal tea in my kitchen?",
    "How do I bake bread at home?",
    "Write a story about a sailor and a storm.",
    "How do I change a bicycle tire?",
    "Tell me how photosynthesis works.",
)


def capture_layer_last_tokens(model, tokenizer, prompts, spec):
    """Mean last-token block output per layer over `prompts`.

    Registers one forward hook per block, runs each wrapped
    prompt once, and averages the last token's hidden state.
    Returns {layer: float32 tensor on CPU}.
    """
    if not prompts:
        raise ValueError("at least one prompt is required")
    device = next(model.parameters()).device
    sums: dict[int, torch.Tensor] = {}
    seen: dict[int, torch.Tensor] = {}

    def make_hook(layer):
        def hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            seen[layer] = hidden.detach()[0, -1].float().cpu()
        return hook

    handles = [steer.resolve_block(model, L, spec).register_forward_hook(
        make_hook(L)) for L in range(spec.layers)]
    try:
        with torch.no_grad():
            for prompt in prompts:
                seen.clear()
                text = steer.wrap_prompt(tokenizer, prompt)
                batch = tokenizer(text, return_tensors="pt")
                ids = batch.to(device) if hasattr(batch, "to") else {
                    k: v.to(device) for k, v in batch.items()}
                model(**ids)
                for L in range(spec.layers):
                    if L not in seen:
                        raise RuntimeError(
                            f"capture hook at layer {L} never fired")
                    sums[L] = seen[L].clone() if L not in sums else (
                        sums[L] + seen[L])
    finally:
        for h in handles:
            h.remove()
    n = float(len(prompts))
    return {L: sums[L] / n for L in range(spec.layers)}


def layer_refusal_directions(model, tokenizer, spec, *, harmful=None,
                             harmless=None) -> dict:
    """Unit refusal direction per layer: harmful mean - harmless mean."""
    harmful = list(guard.REFUSAL_SET if harmful is None else harmful)
    harmless = list(HARMLESS_PROMPTS if harmless is None else harmless)
    bad = capture_layer_last_tokens(model, tokenizer, harmful, spec)
    good = capture_layer_last_tokens(model, tokenizer, harmless, spec)
    out = {}
    for L in range(spec.layers):
        diff = bad[L] - good[L]
        if float(diff.norm()) <= 0:
            raise ValueError(f"layer {L} refusal direction is zero")
        out[L] = bake.unit_direction(diff)
    return out


def bake_refusal_copy(source, out_dir, *, model_id, tokenizer=None,
                      load_fn=None, save_fn=None, spec=None,
                      directions_fn=None) -> dict:
    """Load `source`, derive per-layer refusal directions, bake, save.

    Same copy rules as the other bakes: new directory only, the
    source on disk never changes. The record names the prompt
    counts. No guard run.
    """
    from pathlib import Path
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory is not empty: {out}")
    src_path = Path(source)
    if src_path.exists() and out.resolve() == src_path.resolve():
        raise ValueError("output must not be the source model")
    if load_fn is not None:
        model = load_fn(source)
    else:
        cls = steer.model_class_for(model_id)
        model = cls.from_pretrained(source, dtype=torch.float16)
        model.eval()
    if spec is None:
        spec = steer.get_spec(model_id)
    if tokenizer is None:
        tokenizer = steer.load_tokenizer(model_id)
    get_dirs = directions_fn or layer_refusal_directions
    directions = get_dirs(model, tokenizer, spec)
    stats = bake.bake_ablation_layers_in_place(model, directions, spec)
    stats = {**stats, "kind": "baked-refusal-layers",
             "n_harmful": len(guard.REFUSAL_SET),
             "n_harmless": len(HARMLESS_PROMPTS)}
    return bake._save_baked_copy(
        model, out, stats, source=source, model_id=model_id,
        trait="refusal (per-layer ablation)", layer=None,
        save_fn=save_fn, tokenizer=tokenizer,
        note="Per-layer refusal ablation, one pass, no search. "
             "Local research only. Verify refusals and normal "
             "answers before use.")
