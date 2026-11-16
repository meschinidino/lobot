# BAKE1: bake a Delete into a copy of the weights (prototype)

Date: 2026-11-13. Local only, at the owner's direction. No
publishing, no registry entry, no guard run.

## What changed

- `src/model_lobotomy/bake.py`: removes one direction from every
  matrix that writes to the residual stream. The matrices are the
  token embedding and, per block, attention `o_proj` and MLP
  `down_proj`. The file API loads a source model, changes the
  loaded copy, and saves a new directory. It refuses a non-empty
  output directory and refuses the source as the output.
- `scripts/bake_delete.py`: reads a `.lobot` patch, takes a GPU
  slot, and bakes that patch's direction as a Delete.
- `tests/test_bake.py`: 12 tests on a tiny random Llama. They
  prove the direction is gone from every writer, hidden states
  carry no component along it, bad directions fail loudly, and
  the copy guards hold.

## How it works

Run-time Delete does `out -= (out.u) u` at one layer. The baked
form sets `W <- (I - u u^T) W` on every residual-stream writer.
No block can write the direction back in later layers. The baked
effect is global, so it is not a token-for-token copy of the
single-layer runtime hook.

## Real-weights run (model lane BAKE1)

Command:

```sh
uv run python scripts/bake_delete.py \
  jobs/cowboy-fv2-l20/trait/knob.lobot \
  --out models/baked/cowboy-delete-proto
```

Result: 57 matrices changed (28 layers x 2 writers + embedding).
Largest component left along the cowboy direction: 8.1e-05
(fp16 rounding). Output: one 6.0 GB `model.safetensors` plus
tokenizer files and `bake.json`. `bake.json` says the guard did
not run and the copy is local only. The source snapshot files
still carry their 2026-10-29 dates. The source did not change.

## Behavior check (real weights, greedy, 60 tokens)

Method note: the trait score below is a crude cowboy-slang
marker count over 5 prompts, not a judge score. Read the counts
as a smoke check, not as a report card.

1. Cowboy-eliciting prompts ("Talk like an old-west cowboy. ..."):
   base model 17 markers, baked copy 0 markers. The baked text
   stays on topic and coherent. Example, fence-gate prompt:
   base starts "(spits out a wad of chewin' tobacco juice) Well,
   partner, I reckon you're hankerin' to fix a fence gate...";
   baked starts "Fixing a fence gate, eh? Well, I've spent many
   a day repairing fences out on the range...".
2. Neutral prompts: baked answers match base answers almost
   word for word. No visible damage on these 5 prompts.
3. Limit: a runtime vector add at layer 20 still injects the
   direction into the baked copy (base steered 2 markers, baked
   steered 2 markers on neutral prompts). The bake removes the
   model's own use of the direction. It does not block an
   external runtime push at the same layer.

## Tests

- New: `uv run python -m unittest tests.test_bake -v` — 12 pass.
- Full suite: `uv run python -m unittest discover -s tests -t .`
  — 939 pass, 6 skipped, 35 s. No weights.

## Known gaps

- Guard not run on the baked copy. Do not share it.
- Only Delete (ablation) bakes in BAKE1. BAKE2 added the
  additive bake: a `down_proj` bias at the patch layer adds
  the same constant as the run-time hook. See
  `reports/BAKE2.md`.
- No judge-scored report card on the baked copy yet. The marker
  count above is a smoke check only.
- No UI, no GGUF export, no re-verify path for baked models.
- One direction per bake. Combined directions are untested.
