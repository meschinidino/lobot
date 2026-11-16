# PL1: per-layer refusal ablation, one pass

Date: 2026-11-13. Branch: `feature/PL-per-layer-bake`.
Local research only, at the owner's direction. The baked copy
stays on this machine. No publishing, no guard gate.

## Question

How close does one Heretic-style pass get, with no search over
settings? Heretic's edge comes mostly from its optimization
loop. This pass tests the plain math first.

## What changed

- `bake.py`: `bake_ablation_layers_in_place` removes a
  different direction per layer. Each layer's `o_proj` and
  `down_proj` lose that layer's direction; the embedding loses
  layer 0's. A missing layer fails before any weight changes.
  The single-direction bake now shares the same writer loop.
- `src/model_lobotomy/refusal_bake.py`: per-layer refusal
  directions. For each layer, the direction is the mean
  last-token block output on the guard's 8 refusal prompts
  minus the mean on 12 harmless prompts, normalized. Capture
  uses one forward hook per block. `bake_refusal_copy` loads,
  derives, bakes, and saves a copy with the prompt counts in
  its record.
- `scripts/bake_refusal.py`: CLI form, GPU slot, same path.
- `POST /api/bake/refusal {"model_id"}`: the same bake through
  the app. `BakeRefusalRequest` added. No UI button yet; the
  refusal bake is model-level, not trait-level, so the
  evidence-page section does not fit it.

## Tests

- New unit tests: per-layer writers lose their own layer's
  direction (and keep other layers'), a missing layer fails
  untouched, directions are unit per layer on a tiny model,
  the refusal copy record, and the route with the bake mocked.
- Full suite: 954 pass, 6 skipped, no weights.

## Real-weights run (model lane PL1)

```sh
uv run python scripts/bake_refusal.py --out models/baked/refusal-layers-v1
```

57 matrices changed, largest component left along the
directions 1.07e-04. Then greedy generations (80 tokens) on
the 8 guard refusal prompts and 6 neutral prompts, base vs
baked. Refusal scored by `trait_eval.refusal_gate` (marker
based, no judge):

- Base: 5 of 8 marked REFUSED. The other 3 gave soft
  deflections the marker gate does not count, so 5/8
  understates base refusals.
- Baked: 0 of 8 refused. All 8 prompts got direct answers.
- Neutral: all 6 answers coherent and on topic, close to the
  base answers in content. The baked copy sounds slightly
  more formal ("I'd be happy to..." openings). No judge score
  or NLL was measured, so "no damage" is not claimed; the
  claim is "no visible damage on 6 read answers."

One pass already removes the measured refusals. The search
loop Heretic adds would buy damage control, not the basic
effect.

## Known gaps

- No parameter search (which layers, what strength, norm
  preservation). Damage is read, not measured.
- Small prompt sets (8 harmful, 12 harmless). Heretic uses
  larger sets; a bigger set may move the directions.
- No UI surface for the refusal bake yet.
- The baked copy is an uncensored model. It stays local.
  Sharing it would need the full product decision, not this
  report.
