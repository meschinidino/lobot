# BAKE2: bake from the app, Delete and always-on

Date: 2026-11-13. Local only, at the owner's direction. No
publishing, no registry entry, no guard run. BAKE1 built the
Delete bake as a script. BAKE2 makes it a product path and adds
the additive bake.

## Decisions (owner, 2026-11-13)

- Surface: a button on the behavior evidence page, in "Use it
  elsewhere", next to Re-check and Install. No new screen.
- Scope: single-behavior Delete and single-behavior additive.
  Combined bakes stay out.
- After a bake: the app lists baked copies with folder paths.
  Loading one as the active model stays manual.

## What changed

- `src/model_lobotomy/bake.py`: `bake_add_in_place` and
  `bake_add_copy`. The additive form needs no training on Llama:
  a block adds its MLP output to the residual stream, so a
  `down_proj` bias of `dose * scale * direction` at the patch
  layer adds the same constant the run-time hook adds at that
  block's output. The copy's config gains `mlp_bias=True` and
  every MLP Linear gains a bias (zero except the target), so a
  plain reload keeps the push. Models with no `mlp_bias` in
  their config fail loudly. `default_baked_root()` names
  `models/baked/`.
- `src/model_lobotomy/routers/bake.py`: `POST /api/bake
  {"trait_id", "mode": "delete" | "add"}` and `GET /api/bake`.
  The bake loads the patch's model on CPU, so a warm server
  model stays loaded. It shares the install lock (one big job
  at a time). `BakeRequest` gains `mode`.
- `web/js/screens/pages.js`: "Bake into a model copy" on the
  evidence page. Two buttons (Bake removal, Bake it always-on),
  a BAKED result line with the copy path, and "List baked
  copies". The buttons follow the page rule for no-weights
  states: disabled with the reason.
- Docs: the Bake section in `docs/reference/api.md` and the
  app guide's "Use it elsewhere" list.

## Tests

- `tests/test_bake.py`: 16 tests. The additive tests prove the
  target bias holds the push, the block output gains exactly
  `strength * u`, and the push survives save and reload.
  One test first failed on the final-norm hidden state; the
  norm rescales the stream, so the check now reads the block
  output through a hook. The math did not change.
- `tests/test_bake_api.py`: 6 route tests with the bake and
  tokenizer mocked (delete call, add strength
  `signed_dose * scale`, bad mode 400, unknown trait 404, no
  patch 422, busy 409, NO_MODEL 503, list from `bake.json`).
- `tests/test_server_routers.py`: route count 54 -> 56.
- Full suite: 949 pass, 6 skipped, no weights.

## Real-weights runs (model lane BAKE2-APP)

Live server on port 7861, Llama 3.2 3B warm. Both bakes ran
through `POST /api/bake` for `cowboy-fv2-l20`:

- add: `models/baked/cowboy-fv2-l20-bake-add-20261113-010536`,
  10.5 s, strength 17.82 at layer 20.
- delete: `models/baked/cowboy-fv2-l20-bake-delete-20261113-010552`,
  6.8 s, 57 matrices, max component left 8.1e-05.
- `GET /api/bake` listed all 3 copies (with the BAKE1 copy).

Behavior check on the baked-add copy (greedy, 60 tokens, 5
neutral prompts, no steering, no instruction): base plain 0
cowboy-slang markers, baked-add plain 6. Its coffee answer
opens "Howdy there! Makin' a good cup of coffee is a mighty
fine art...", the same opening the run-time steered base gave
in BAKE1. The trait score is a crude marker count, not a
judge score. The baked-delete behavior check stands from
BAKE1 (17 -> 0 markers on cowboy-eliciting prompts).

## UI check

Replay mode (no weights) in a headless browser: the evidence
page shows the bake section and both buttons, disabled with
"Replay mode loads no weights." Desktop 1280 px and phone
375 px, dark and light: no horizontal scroll. The real bakes
above ran through the API route the buttons call; the buttons
themselves were not clicked in a live browser.

## Known gaps

- Guard not run on baked copies. Do not share them.
- Additive bake is Llama-shaped (`mlp_bias`). Qwen copies
  refuse until their config proves the same path.
- No judge-scored report card on a baked copy yet.
- GGUF conversion may drop the MLP bias. The baked-add copy
  is a Hugging Face folder; check before llama.cpp use.
- Combined directions (several behaviors in one copy) are
  untested and not offered.
