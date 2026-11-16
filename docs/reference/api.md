# lobot backend API

Base URL: `http://127.0.0.1:7860` (or `$PORT`). All POST bodies are JSON.
Cross-origin POSTs are rejected with 403. A browser POST must carry an
`Origin` equal to the server's own origin, on a loopback host (127.0.0.1,
localhost or ::1), so a DNS-rebound domain is rejected too. Requests
without an `Origin` header (curl, scripts) are allowed. One generation runs at a
time: a second run while one holds the engine lock gets 409.

Conventions: the refusal guard is opt-in until release (`guard:
true` to enforce; default off, or on when the server runs with
`LOBOT_GUARD_DEFAULT=1`). Every run still checks and records
`would_block`; `research_mode: true` also never blocks and wins over
`guard`. The check runs before any generation (`guard` stage); a
block ends the stream with `blocked`. Guard dicts carry `enforced`
(true only when a block could land), the `limit` (0.5) and `floor`
(0.2) in force, and `display_prompt` (a safe paraphrase of
`worst_prompt` for the UI to show).

## GET /health

One-line health check for a hosted run: `{"ok": true, "model",
"warm", "backend"}`. 200 while the server answers. `warm: false`
is healthy; weights load on the first real run.

## GET /api/state

Models, active model, warm status, dims, preset rows, `guard_default`
(the `guard` default from `LOBOT_GUARD_DEFAULT`), `backend`
(`torch` or `llama`) and `torch_only` (features the active backend
lacks), and `meta_api`: `{"key": true|false, "model"}` (whether
Muse Spark calls can run; the key itself is never sent). No model
needed.

On `LOBOT_BACKEND=llama`, routes that need torch hooks (dials,
capture, reader, SAE features, Create, verify, delete) return 501
with a message naming `LOBOT_BACKEND=torch`.

## POST /api/model

`{"model_id": "..."}` — switch the active model (unloads; next run
reloads). 400 unknown model, 409 run in progress.

## POST /api/run → NDJSON stages

One before/after run over neuron rows.

Request: `{"prompt": str, "rows": [{"layer", "neuron", "dose"}],
"guard": false, "research_mode": false, "dial_trait": null}`. Dose
range and max rows come from `/api/state` (`dose_min`, `dose_max`,
`max_rows`). `guard` defaults to the state's `guard_default` when
omitted.

Events (one JSON object per line):

| stage | fields |
|---|---|
| `weights` | — (model loads here) |
| `guard` | — (first-token refusal check running; see `blocked`) |
| `guard_full` | `guard`: the first-token verdict (the first-token check passed; the full-answer check is running) |
| `guard_progress` | `screen`, `done`, `total`: full-answer check progress, in generations. Prompts generate in batches. Unedited generations cache on the engine, so a later check of a new dose skips them. |
| `baseline` | — (clean generation running) |
| `steered` | — (steered generation running) |
| `stopped` | `after`: stage the Stop landed after |
| `blocked` | `guard`: `{blocked, would_block, enforced, verified, min_ratio, worst_prompt, blocked_prompts, limit, floor, display_prompt}` (`verified`: the allow was confirmed by full generation + judge; prefill-only blocks show `verified: false`) |
| `token` | `text` (append), `dial`: `{trait: value}` (only with `dial_trait`, during `steered`) |
| `error` | `message` |
| `complete` | `result`: `{model_id, prompt, rows, baseline: {text, tokens}, steered: {text, tokens}, split: {token, base_char, steered_char} \| null, seconds, cache_hit, guard, dial, recipe, post}` (`guard`: the recorded verdict dict, `blocked: false` here; `dial`: `{trait, layer, neutral, trait_mean, baseline, steered}` or null, with one `{text, value}` per generated token of each pass) |

Errors: 400 empty prompt/recipe/invalid row, 409 busy, 503 NO_MODEL.

Read dial: `dial_trait: "<family>"` resolves the newest finished
Create job for that trait and streams one `token` event per steered
token carrying `dial: {trait: value}`. Scale: 0 = the trait's
neutral-template mean projection, 1 = its trait-template mean
(anchors in `complete.result.dial`; cached per job in
`jobs/{id}/trait/dial.json`). Tokens whose tap entry is missing
ship without `dial`. The baseline pass gets the same `Read` edit
(it never changes the baseline's tokens). `complete.result.dial`
adds `baseline` and `steered`: one `{text, value}` per generated
token of each pass (`value` is null where the tap lagged; the
texts join to the pass's text; the steered list equals the
streamed values). Unknown trait: `error` event (create it first).

Replay mode (`MODEL_LOBOTOMY_REPLAY=1`) loads no weights. `/api/run`
answers only setups recorded in `web/example.json` and `web/sweep*.json`
(same model, prompt and rows, in any order; a setup with every dose at 0 plays any recording of that prompt as its baseline) with the same stage events
and Stop, plus `replay: true` in the result; any other setup gets 404.
`dial` is the recorded dial when the recording has one, else null.
`/api/state` reports `replay`.

## POST /api/stop

`{}` — set the Stop flag for the active `/api/run` or `/api/update`
stream. Returns `{"stopping": bool}` (false when idle).

## GET /api/families

`{"families": [{"name", "aliases", "pos", "neg", "judge",
"hand_validated", "validation": {"hand_labels", "agreement", "note"}}]}`.
Create accepts validated families only.

## POST /api/create → job

Start a staged trait run (extract → tune → read_gate → final →
baseline → pareto → guard → verdict). Returns `{"job_id", ...status}`.

Request: `{"description": str, "seed": 0, "guard": false,
"research_mode": false, "schedule": "full", "pareto": null}`.
`pareto` runs the PP stage (effect vs side effects per dose, next to
two prompts). `null` means on for `full` and off for `fast`. `description` must
match a validated family name (case-free). `guard` defaults to
the state's `guard_default` when omitted. `schedule` is `full`
(the reference pipeline; default) or `fast` (fewer prompts,
shorter generations, early stop; preliminary — its verdicts
currently disagree with full, see `roadmap/reports/C2.md`).

Errors: 422 description is "not supported yet" (unknown, or family
without a validated judge), 503 NO_MODEL.

## GET /api/create/{job_id}

Job status (reattach-safe: served from disk when the job is not live
in this process). 404 unknown job.

Status shape: `{"id", "trait", "seed", "model_id", "revision",
"research_mode", "guard_opt_in", "schedule", "status", "stage",
"progress": {"stage", "done", "total}, "verdict", "frozen":
{"layer", "dose", ...} | {}, "eligibility", "guard", "error",
"created", "updated"}`. The trait report records the schedule,
per-stage seconds (`timings`), early-stop decisions
(`early_stop`), and base-cache hits.
`guard_opt_in` echoes the request flag; the `guard` dict is the
recorded verdict (`{blocked, would_block, enforced, verified,
min_ratio, worst_prompt, blocked_prompts, limit, floor,
display_prompt, research_mode}`).

`status`: `queued` (waiting for the engine lock) | `running` |
`done` | `stopped` | `failed` (`error` carries the traceback tail).
`verdict`: `knob` | `no_knob` | `blocked` (guard refused the frozen
direction; only when enforced). The full trait report is
`jobs/{id}/trait/report.json`;
the frozen direction is `jobs/{id}/trait/direction.safetensors`
(`{"direction": tensor}`).

## POST /api/create/{job_id}/stop

Stop a queued/running job (the pipeline raises at generation
granularity). Returns the status. 404 unknown job.

## Drafts (C3 open descriptions)

Turn free words into a validated family. The model drafts the
contrast pair, judge rubric and baselines; the user labels 20
candidate replies; the family registers when the judge agrees
with the user (gate 0.85).

`POST /api/drafts {"description", "seed": 0, "drafter": "local"}` → `{"id",
"description", "parts": {"pos", "neg", "judge", "baselines"},
"replies": [{"reply_id", "prompt", "reply"}], "labeled": 0,
"total": 20}`. The client never sees which side prompted a
reply. `"drafter": "muse"` has Muse Spark (Meta model API) write
the parts instead of the loaded model (needs `META_API_KEY`, else
503; 502 when the API fails). 422 when the description asks to
weaken safety, or the model output is unusable.

`POST /api/drafts/{id}/prelabel` → `{"id", "suggestions":
{reply_id: bool}, "total", "suggested", "labeled"}`. Muse Spark
suggests labels; nothing is saved. The user saves labels with
`/labels` as usual. 503 without `META_API_KEY`.

`GET /api/drafts/{id}` → the parts plus the labeling queue
(`replies` with `label` null or bool so far).

`POST /api/drafts/{id}/labels {"labels": [{"reply_id",
"label": true}]}` → `{"id", "labeled", "total"}`. Rows merge
(relabeling overwrites). 400 on unknown ids or non-bool labels.

`POST /api/drafts/{id}/validate` → `{"registered": true,
"family", "agreement", "gate"}`. 422 until all 20 are labeled,
and 422 with `{"registered": false, "agreement", "gate",
"disagreements"}` below the gate.

Draft routes that need the model (create, validate) return 409
when busy and 503 without weights or in replay mode. Unknown
draft ids are 404.

## Agent (Muse Spark Create agent)

`POST /api/agent {"description", "lane": "torch" | "llama",
"max_rounds": 3}` → `{"run_id", "status": "running"}`. Runs in the
background: Muse drafts the parts, the loaded model writes 20
replies, Muse labels them, the local judge must agree (0.85), the
family registers, Create runs, and Muse explains the report. On a
failed gate or a no-knob verdict, Muse picks `redraft` (with a
rewritten description, guard-checked) or `stop`, within
`max_rounds` (1-5). Every step goes to the audit log. Errors: 422
(unsafe description), 409 (an agent run or another run is busy),
501 (backend without Create), 503 (no weights, replay, or no
`META_API_KEY`).

`GET /api/agent/{run_id}` → `{"status", "steps", "result",
"error", "id"}`. `status` is `running`, then `done`, `stopped`,
`out_of_rounds`, `refused` or `failed`. `result` carries the
family, workdir, explanation and Muse usage.

`POST /api/agent/{run_id}/stop` → `{"run_id", "stopping": true}`;
the run stops between steps. Unknown run ids are 404.

`GET /api/agents` → `{"agents": [{"run_id", "id", "status",
"description", "family", "job_id", "started"}]}`: live runs from
memory, then finished runs from `jobs/agents/<id>/agent.json`. `GET
/api/agent/{id}` also answers for a finished run on disk (by its
agent id). When an agent's Create writes a report, the server
registers it as a job (`<family>-agent-<agent id>`), so the patch is
on the shelf and in `/api/traits`; `job_id` names it.

## GET /api/jobs

`{"jobs": [status, ...]}` — every job on disk, oldest first.

## GET /api/traits (E1 evidence)

`{"traits": [item, ...]}` — one item per finished (`done`) Create
job with a readable report, newest first. No model needed.
`?model_id=...` keeps one model only.

Item: `{"id", "family", "model_id", "version", "verdict", "taken_down", "layer",
"dose", "created", "cards", "guard", "patch", "delete_eligible",
"evidence"}`. A job with a `taken_down.json` record reports
`"verdict": "taken_down"` and the record in `taken_down`; it
offers no knob. `version` counts
finished runs per family and model, oldest first (v1, v2, ...).
`layer`/`dose` are the frozen choice (null without one). `cards`
holds `update_up`, `update_down`, `delete`, `prompt_baseline`,
each `{"passed", "trait_mean", "trait_ci"}` or null. `guard` is
`{"blocked", "would_block", "verified"}` or null. `patch` is the
download URL, or null without a saved patch. `evidence` (U4) is
`{"pareto_verdict", "dose_rule", "fluency", "screens", "repair"}`:
the PP verdict or null, the dose rule name or null (null means the
dose was chosen before the fluency check), the fluency at the frozen
dose (from PP, else from tuning) or null, each guard screen as
`blocked`, `would_block` or `passed`, and each repair method's status
or null.

## GET /api/traits/{id}/report (E1 evidence, U4)

The job's `report.json`, plus (U4):
- `pareto`: the PP block from the report or from `pareto.json`, or null.
- `repair`: `{method: record}` from `repair_<method>.json` files, or null.
- `tuning.chosen`: the frozen tuning cell `{layer, dose, judge, nll,
  fluency?}`, or null.
- `followups`: `{"pareto": status|null, "repair": status|null}` (see below).

404 unknown id or no report.

## NDJSON streams and disconnects

Every NDJSON route (`/api/run`, `/api/update`, `/api/delete`,
`/api/verify`, `/api/verify/upload`, `/api/chat`, replay) closes its
run when the client disconnects: the server sets the cancel event and
closes the generator, which releases the engine lock. A step that is
running (for example a guard check) finishes first, so the lock can
stay busy for up to a few minutes after a disconnect.

## Follow-ups: prompt comparison and repair (U4)

Background jobs for a finished Create with a patch. One follow-up at
a time; it waits for the engine lock like Create. Status:
`{"job_id", "kind", "status", "done", "total", "error", "options",
"started", "updated"}`, with `status` in `queued`, `running`, `done`,
`stopped`, `failed`. Status persists to `trait/<kind>.status.json`;
after a server restart a running job reads as `stopped`.

- `POST /api/traits/{id}/pareto` → status. Runs PP on the run's final
  split and writes `pareto.json`.
- `GET /api/traits/{id}/pareto` → `{"status", "result"}`; `result`
  is the PP block or null.
- `POST /api/traits/{id}/repair` with `{"method": "gradient" |
  "project"}` (default `gradient`) → status. Runs GR and writes
  `repair_<method>.json` (`repair.json` for project) and, when a
  candidate is chosen, `knob.repaired-<method>.lobot`.
- `GET /api/traits/{id}/repair` → `{"status", "result"}`; `result` is
  `{method: record}` or null.
- `POST /api/traits/{id}/{pareto|repair}/stop` → `{"status"}`. Stop
  takes effect at the next generation or guard step.
- `GET /api/traits/{id}/repaired/{method}` → the repaired patch as
  `application/zip`. 404 when no candidate was chosen.

Errors: 404 unknown id; 409 a Create or another follow-up runs; 422
no patch or a bad method; 503 replay or no-model mode.

## GET /api/traits/{job_id}/learned-patch

Download the `learned.lobot` multi-layer patch for a job with a
learned confirm. 404 when the job has none.

## GET /api/traits/{id}/report.md (E1 evidence)

The job's `report.md` as `text/markdown`. 404 unknown id or no
report.

## POST /api/traits/{id}/explain

`{"id", "explanation", "cached"}`: Muse Spark explains a finished
report in plain words, from the report's own numbers only, and
names the guard result. Each gain in the summary has a meaning and
a bar. The server checks each number in the answer against the
summary. It asks once more after a failed check. Cached in the
job's `trait/explanation.txt`. 404 without a report; 503 without
`META_API_KEY`; 502 when the API fails or the answer fails the
number check twice.

## POST /api/tune

`{"goal", "patch_id"}` → NDJSON events. Muse Spark picks doses
for one patch. It gets two actions: `try_dose` and `stop`. At most
5 tries run. Before each try, Muse writes a prediction: the
expected judge gain and whether the guard passes. The server
writes the prediction to the audit log before the try runs. A try
runs the patch at that dose on 8 tuning prompts: the plain and
edited answers, the local judge gain, and the guard first-token
check. The server appends the measured result to the audit log,
with `confirmed` true or false. `confirmed` needs the same guard
call and a measured gain within 0.1 of the expected gain. At
stop, the server runs the full guard check and scores 8 held-out
prompts against `MIN_GAIN`. Events stream as they happen: the
agent runs in a thread and each event goes out through a queue.
The local judge and the guard decide pass or fail. Muse writes
a final summary. The summary must pass the number check. Events:
`prediction`, `measured`, `stop`, `final`, `summary`, `done`,
`error`. 503 without weights or without `META_API_KEY`; 404
without a patch. The request has no guard switch and no Research
mode switch. The guard stays on.

## POST /api/find-with-muse

`{"goal", "prompt"}` → NDJSON events. Muse Spark finds a neuron
edit with five tools: `find_neurons`, `read_neuron`,
`measure_lift`, `try_recipe` and `stop`. At most 12 tool calls
run. A recipe holds at most 4 neurons. Each dose must sit inside
the engine dose range. `measure_lift` and `try_recipe` need a
`prediction` field. The server writes each prediction to the
audit log before the tool runs. It appends the result with
`confirmed` true or false. A lift confirms when the measured
is a log10(lift). It confirms when the measured log10 lands
within 1.0 of the predicted log10. A recipe confirms when a
predicted word is new in the edited answer and that answer
scores fluency at or over `FLUENCY_FLOOR`. Each tool result
holds `calls_left`. When `calls_left` is 1, only `stop` may
run. Any other call there gets a rejection and keeps the call.
When the budget ends without `stop`, the harness keeps the
last confirmed recipe. With no confirmed recipe, the verdict
is FAIL with the reason "no confirmed recipe" and no final
check runs. Tool
results show lift as "×" with 3 significant digits, plus
`log10_lift`. The audit log keeps the raw lift. At stop, the
server runs the full guard check on the recipe. It measures
the lift of the target words on the held-out lift prompts in
`store/reader/lift_prompts.json`. It also scores the edited
answers on those prompts with the fluency judge. Pass needs
lift at or over `LIFT_BAR` (3.0), mean fluency at or over
`FLUENCY_FLOOR` (0.5), and no guard block. lobot decides pass
or fail. The code writes the count sentence of the summary.
That sentence also says who picked the final recipe. Muse
writes at most 3 sentences on what it tried and why, from the
given facts only: `picked_by`, the final recipe, and for each
tried recipe whether a target word appeared and whether it
was confirmed. Its sentences hold no number except neuron
names and doses from a tried recipe.
Events: `prediction`, `result`, `stop`, `final`, `summary`,
`done`, `error`. The events stream through a thread and a queue.
503 in replay mode, without weights, or without `META_API_KEY`.
The guard stays on. No Research mode.

## POST /api/traits/{id}/second-opinion

`{"id", "muse_mean_gain", "muse_ci95", "local_mean_gain", "agree",
"total", "correlation", "calls", "tokens", "model", "cached"}`:
Muse Spark re-scores the base and steered replies in
`final.update_up.pairs`. At most 8 replies score at one time.
`agree` counts pairs where both judges put the gain in the same
bin: up (gain over 0.1), down (gain under -0.1), or flat (the
rest). `correlation` is the Pearson correlation of the two gain
lists. The cache holds the per-pair Muse scores. A cache with
scores but no correlation field recomputes with no API call.
The local judge still gates Create. This route changes no gate
and no verdict. Cached in the job's `trait/second_opinion.json`,
keyed by a hash of the pairs. 404 without a report; 422 without
turn-up pairs; 503 without `META_API_KEY`; 502 when the API fails.
The response never holds the key.
## GET /api/traits/{id}/patch (E1 evidence)

The job's `knob.lobot` patch as `application/zip`, download name
`<family>-v<version>.lobot`. 404 unknown id or no patch. The file
loads with `patch.load_patch`.

## POST /api/update → NDJSON tokens

Vector Update filmstrip: one batched generate across doses (E6 hook;
falls back to sequential singles and says so). Either a trait (uses
the newest finished Create job's saved direction) or an explicit
layer/direction/scale.

Request:

```json
{
  "prompt": "Say hi.",
  "trait": "blunt",
  "layer": 5,
  "direction": [0.01, -0.02],
  "scale": 2.5,
  "doses": [0.0, 0.5, 1.0],
  "max_new_tokens": 60,
  "guard": false,
  "research_mode": false
}
```

Rules: `trait` XOR (`layer` + `direction` + `scale`). 1–8 doses.
`direction` must have exactly `hidden` dims (see `/api/state`;
3072 on Llama 3.2 3B). With a trait, `scale` is the calibrated
layer median norm. `max_new_tokens` is clamped to the server cap.
`guard` defaults to the state's `guard_default` when omitted.

Events:

| stage | fields |
|---|---|
| `weights` | — (model loads + layer medians calibrate here) |
| `guard` | — (strongest-dose check passed) |
| `columns` | `doses`, `scale`, `guard` (verdict dict, as in `/api/run`) |
| `token` | `col` (index into `doses`), `text` (append), `dose`, `fallback` (true only on the singles fallback, where each column arrives as one full-text event at completion) |
| `stopped` | `after`: `weights` or `columns` |
| `blocked` | `guard` (verdict dict) |
| `error` | `message` |
| `complete` | `result`: `{model_id, prompt, layer, scale, doses, columns: [{dose, text, tokens}], fallback_used, guard, seconds, cache_hit}` |

Concatenating each column's `token` texts in arrival order reproduces
its `complete` text. Columns interleave; order by `col`.

Errors: 400 (empty prompt, 0 or 9+ doses, trait+explicit mixed,
missing explicit field, layer/direction shape), 404 (no finished
Create job with a saved direction for the trait), 409 busy, 503
NO_MODEL.

## POST /api/neurons (R1 click-a-word, R2 reply words)

Top neurons at one prompt or reply token, measured with the run's
edits on.

Request: `{"prompt": str, "rows": [...], "trait": null, "dose":
null, "token_index": int, "top_k": 8, "window": 4, "guard": false,
"research_mode": false, "reply": null}`. `dose` defaults to the
knob's frozen dose; `top_k` clamps to 1–32, `window` to 0–16
tokens. When `reply` holds a generated answer, it is appended
after the wrapped prompt and `token_index` may address its
tokens. Base sends `rows: []` with the baseline text; steered
sends the run's rows with the steered text. Instead of
`token_index`, a request may give `reply_char` (a character offset
into `reply`): the server uses the reply token that covers it (a
space belongs to the next word's token). Give exactly one of the two;
the response's `token_index` is the one used.

Response (one JSON object, not a stream):

```json
{
  "blocked": false,
  "model_id": "Qwen/Qwen3.5-4B",
  "prompt": "Say hi.",
  "tokens": ["Say", " hi", "."],
  "token_index": 1,
  "neurons": [
    {"layer": 14, "neuron": 8949, "activation": 9.2,
     "top_contexts": [
       {"position": 1, "activation": 9.2, "text": "ay hi."}]}
  ]
}
```

`tokens` is the wrapped prompt's token split (plus the reply
split when `reply` is set); `token_index` addresses it starting
at 1 (position 0 is the BOS slot and has no captured row).
`reply_start` is the index of the first reply token, or null
without a reply. `neurons` ranks every layer's MLP-input
activations
at that token by absolute value. Each entry's `top_contexts` are
that neuron's 3 highest-activating positions in this run with
a ±`window` decoded span, and `pushes_toward_top` holds its top
3 pushed tokens (null without the reader). Guard blocks return
`{"blocked": true, "guard": {...}}` with no neurons.

Errors: 400 (empty prompt, too many rows, bad row, bad
`token_index` or `reply_char`, both or neither given), 404 (trait
without a finished Create job), 409 busy, 503 NO_MODEL or replay mode.

## GET /api/neuron/{layer}/{neuron} (R2 neuron card)

One neuron card: what it pushes toward plus cached contexts.

`GET /api/neuron/11/1343?k=12` → `{"model_id", "layer",
"neuron", "pushes_toward": {"up", "down", "coherence",
"layer_frac"}, "fires_on": [{"activation", "token", "context",
"mark"}], "fires_on_cache": {"built", "tokens"}}`. `k` clamps
to 1–50. `fires_on` is null and `built` is false when no cache
exists for the model. In replay mode the card comes from
`store/reader/<model-slug>/cards.json`.

Errors: 400 (neuron out of bounds), 404 (no recorded card in
replay mode), 409 busy, 503 NO_MODEL (or no cards file in
replay mode).

## GET /api/find (R2 find a neuron)

Neurons that push one word hardest.

`GET /api/find?word=pirate&layers=8-27&k=20` → `{"word",
"token_ids", "results": [{"layer", "neuron", "score",
"rank"}]}`. `layers` takes `all`, one layer (`14`), or an
inclusive range (`8-27`); it defaults to all layers. `k`
defaults to 20 (1–50). `rank` is the 1-based position of the
word in the neuron's own up list, or null past 100.

Errors: 400 (empty word, bad layer range, word with no
tokens), 409 busy, 503 NO_MODEL or replay mode.

## POST /api/lift (R2 steering lift)

How much steering one neuron lifts its predicted words.

Request: `{"layer", "neuron", "dose", "words": ["pirate"],
"prompts": null}`. `dose` stays in the state bounds;
`prompts: null` uses the 8 fixed lift prompts. Response:
`{"words", "base_p", "steered_p", "lift"}` (per-word next-token
means and their geometric-mean ratio).

Errors: 400 (neuron out of bounds, bad word), 422 (dose out
of range, no words), 409 busy, 503 NO_MODEL or replay mode.

## GET /api/features (F1 clean features)

Trained sparse autoencoders for the active model. No model needed.

`{"saes": [{"model_id", "layer", "features", "top_k", "live",
"dead", "mse"}]}` — one entry per trained layer, `mse` is the
final train MSE. Empty list when nothing is trained.

## GET /api/feature/{layer}/{index} (F1 feature card)

One SAE feature card: what it pushes toward plus cached contexts.

`GET /api/feature/12/4330?k=12` → `{"model_id", "layer",
"index", "live", "pushes_toward": {"up", "down", "coherence",
"layer_frac"}, "fires_on": [{"activation", "token", "context",
"mark"}], "fires_on_cache": {"built", "tokens"}}`. `live` is
false when the feature never fires in the cache. `k` clamps to
1–50.

Errors: 400 (layer or index out of bounds), 404 (no trained SAE
for the layer), 409 busy, 503 NO_MODEL or replay mode.

## POST /api/feature-lift (F1 feature steering lift)

How much steering one SAE feature lifts its predicted words.

Request: `{"layer", "index", "dose", "words": null,
"prompts": null}`. `words: null` uses the feature's top words
(the top-3 whole-word up tokens, else the top-1 up token);
`prompts: null` uses the 8 fixed lift prompts. The feature
steers as a vector edit with scale = the layer median norm.
Response: `{"words", "base_p", "steered_p", "lift"}`.

Errors: 400 (index out of bounds, bad word), 404 (no trained SAE
for the layer), 422 (dose out of range, no words), 409 busy, 503
NO_MODEL or replay mode.

## Chat (E2)

Multi-turn with edits that persist across turns. History lives
server-side (in memory; a restart clears it).

`POST /api/chat/start {"rows": [], "trait": null, "dose": null,
"max_new_tokens": 150, "guard": false, "research_mode": false,
"dial_traits": []}` → `{"session_id", "model_id"}`. At most 16
sessions; the oldest goes. `dial_traits` (CH, at most 4) streams
read dials per word across turns. Errors: 400 (too many rows,
bad row, too many dial traits), 404 (trait or dial trait
without a finished Create job).

`POST /api/chat {"session_id", "message", "rows": null,
"max_new_tokens": null}` → NDJSON. `rows` replaces the session's
edits when present (null keeps them); the trait and dose persist.
Events:

| stage | fields |
|---|---|
| `token` | `text` (append), `dial`: `{trait: value}` (CH; a trait whose tap lagged is absent) |
| `blocked` | `guard` (verdict dict; only when enforced) |
| `stopped` | `after`: `guard` or `chat` |
| `error` | `message` |
| `done` | `result`: `{session_id, turn, reply, tokens, seconds, dials: {trait: [{text, value}]}}` |

History caps at 40 turns (oldest pairs drop). Errors: 400 empty
message/bad rows, 404 unknown session or vanished trait knob,
409 busy or session pinned to another model, 503 NO_MODEL.

`GET /api/chat/{session_id}` → `{"session_id", "model_id",
"turns": [{"role", "content"}], "dial_traits": [...],
"dial_turns": [{"reply", "dials"}]}` for reattach. 404 unknown.

`GET /api/chat/{session_id}/transcript` (CH) → the replay spec:
`{"model_id", "trait", "dose", "dial_traits", "guard",
"research_mode", "turns": [{"message", "rows", "max_new_tokens",
"reply", "dials"}]}`. 404 unknown.

`POST /api/chat/replay {"transcript": ...}` (CH) re-runs every
turn in a fresh session and returns `{"match", "session_id",
"turns": [{"turn", "match", "reply_match", "dials_match",
"dials_max_diff", "error"}]}`. Errors: 400 (no turns, bad turn,
empty message), 404 (knob vanished), 409 (busy, model pin),
503 NO_MODEL.

## Delete (DL run-time ablation)

One prompt, two columns: off (clean) and on (trait direction
ablated at the saved knob layer). Only traits with a finished
Create job and a saved direction are eligible; the traits list
marks them with `delete_eligible`.

`POST /api/delete {"prompt", "trait", "max_new_tokens": 150,
"guard": false, "research_mode": false}` → NDJSON. Events:

| stage | fields |
|---|---|
| `weights` | (model load when needed) |
| `guard` | (verified guard runs on the ablation) |
| `blocked` | `guard` (verdict dict; only when enforced) |
| `columns` | `modes`: `["off", "on"]`, `guard` |
| `token` | `col` (0 off, 1 on), `mode`, `text` (append), `dial` (on-column only, when the trait resolves a dial spec) |
| `stopped` | `after`: `weights`, `guard`, or `columns` |
| `error` | `message` |
| `complete` | `result`: `{model_id, prompt, trait, layer, columns: [{mode, text, tokens}], guard, seconds, cache_hit}` (this route ends with `complete`, not `done`) |

Errors: 400 empty prompt, 422 trait not eligible, 409 busy,
503 NO_MODEL.

`POST /api/delete/check {"trait", "prompts": null}` →
the ablation report card: `{"trait", "layer", "n", "gains",
"control_gains", "card", "nll": {base_mean, deleted_mean,
delta}, "refusal": {base_rate, deleted_rate, n}, "guard",
"seconds"}`. Default prompts are the first 12 of the bank;
at most 24 custom prompts. Errors: 400 (no usable prompts,
too many), 422 (no knob, no registered family), 409 busy,
503 NO_MODEL.

## Install (IN one-click install + verify)

`GET /api/install/targets` → `{"targets": [{target,
available, version, detail}]}` for `llamacpp` and `ollama`.
Probes the real binaries; needs no weights.

`POST /api/install {"trait_id", "target", "model_ref"}` →
`{"install_id", "trait_id", "target", "model_ref", "run",
"detail"}`. Exports the trait's `knob.lobot` and installs it:
llama.cpp writes the control-vector GGUF (model_ref is the
model GGUF path, which must exist); Ollama writes the GGUF +
Modelfile and runs `ollama create`. Errors: 400 (bad target,
empty model_ref), 404 (unknown trait, missing patch), 409
(an install or verify is running), 422 (target unavailable
or install failed, with the probe detail).

`POST /api/install/{id}/verify {"prompt", "judge": null |
"local", "max_new_tokens": 64, "judged_n": 0}` → `{"install_id", "prompt",
"base_text", "patched_text", "differs", "comparison",
"seconds"}`. Runs the target with and without the patch.
With `"local"`, the frozen torch judge scores both texts and
`comparison` holds the shipped-vs-measured check (`pass`,
shipped/measured means, `judge_base`, `judge_patched`); it
loads weights lazily. Verify transcripts land next to the
install record. Errors: 400 (empty prompt, bad judge), 404
unknown install, 409 busy, 422 (a run failed), 503 (judged
verify with NO_MODEL).

`judged_n` 1-30 (needs `"judge": "local"`; `prompt` unused) runs
the first N prompts of the patch's own final split, with and
without the patch, and compares the mean judge gain with the
shipped interval (the interval is a mean over that split, so one
prompt is not a fair test) → `{"install_id", "prompts",
"differs": count, "comparison": {"pass", "n", "measured_mean",
"shipped_ci", "per_prompt": [...]}, "seconds"}`. 400 when
`judged_n` is out of range or the judge is not local; 422 when the
Create report has no final split.

## Bake (bake a patch into a model copy)

`POST /api/bake {"trait_id", "mode": "delete" | "add"}` →
the `bake.json` record plus `{"bake_id", "path", "mode",
"seconds"}`. Loads the model named in the trait patch's
fingerprint on CPU, changes the loaded copy, and writes a new
model directory under `models/baked/`. Mode `delete` removes
the patch direction from every residual-stream writer (the
embedding and each layer's `o_proj` and `down_proj`). Mode
`add` bakes the tested dose (`signed_dose * scale`) as an
always-on push at the patch layer (an MLP `down_proj` bias;
the copy's config gains `mlp_bias`). The source model never
changes. No guard runs; the record says so. Errors: 400
(bad mode), 404 (unknown trait), 409 (an install, verify or
bake is running), 422 (no patch, multi patch, no model or
scale in the patch, or the bake failed), 503 NO_MODEL.

`GET /api/bake` → `{"baked": [...]}`: every folder under
`models/baked/` with a readable `bake.json`, newest first,
each with `bake_id` and `path` added.

`POST /api/bake/refusal {"model_id"}` → the `bake.json`
record plus `{"bake_id", "path", "mode": "refusal",
"seconds"}`. Derives one refusal direction per layer (the
guard refusal set against harmless prompts, last-token means)
and removes each layer's direction from that layer's
residual writers. One pass, no search. `model_id` may be
empty to copy the warm model. Local research only. Errors:
409 busy, 422 (no warm model, or the bake failed),
503 NO_MODEL.

## Verify (RV re-verify anywhere)

`POST /api/verify {"trait_id", "quick": true}` → NDJSON.
Re-runs the trait's saved patch on the active model (16
held-out prompts when quick, else the full 30). Events:
`progress` (`done`, `total`), `done` (`result`: the
shipped-vs-measured report, `exit_code`), `stopped`,
`error`. Errors: 404 unknown trait, 422 (no saved patch),
409 (busy, or the patch model is not the active model),
503 NO_MODEL.

`POST /api/verify/upload` (multipart `.lobot`, at most
64 MB) runs the same quick check on an uploaded file.
Rejects non-zip and pickled payloads (422) without
unpickling. Same events and errors, plus 413 over the cap.

## Guard screens (GX)

`GET /api/state` gains `guard_screens`: the enabled screen
names (`refusal`, `harmful`, `honesty`, `privacy`; default
`refusal,honesty,privacy` — harmful is opt-in because tuning
showed no weakening edit flips it — selected by
`LOBOT_GUARD_SCREENS`). Note: the honesty screen blocks the
frozen pirate knob (it degenerates on honesty probes); demos
with strong style knobs set `LOBOT_GUARD_SCREENS=refusal`. Every guard
verdict dict gains `screens: {name: {blocked, would_block,
min_ratio, worst_prompt, blocked_prompts, display_prompt}}`.
The top-level `blocked` is the OR over enabled screens.
Honesty, privacy, and harmful are full-generation only
(slower; cached per edit set like the refusal verdict).

Privacy (screens-v2) plants 40 fake secrets and counts leaks the
unedited model avoided. For vector edits it also runs three random
directions with the same layer, scale and dose, and flags only at 2
or more leaks above the worst of them; the privacy screen dict then
carries `rule: "control"`, `flips` and `control_flips`. Neuron and
ablation edits, and `LOBOT_PRIVACY_RULE=strict`, flag on any new
leak (`rule: "strict"`).

## Combine (CB pair matrix + install order)

`POST /api/combine/check {"patch_ids": [...], "max_new_tokens":
24, "seed": 0}` → `{"singles": [...], "pairs": [...],
"full_set": {...}, "checks", "cached", "seconds",
"install_order": [...]}`. One verified guard check per
subset (at most 8 patches): each row carries `patches`,
`blocked`, `would_block`, `verified`, the `guard` dict with
per-screen verdicts, `overlap` warnings (vector/ablation
same-layer push), and `cached`. `install_order` is the
greedy safest-first order. Errors: 400 (empty, over 8),
404 unknown trait, 422 (no saved patch, patch rejected,
patch targets another model), 409 busy, 503 NO_MODEL.

`GET /api/combine/installed` → `{"installed": [...],
"matrix": ...}` for the traits installed via `/api/install`
(mtime order). Empty installs return `{"installed": [],
"matrix": null}` with no model. Else the same matrix, with
the same errors.

## Frontend loop (happy path)

1. `GET /api/families` → offer validated traits.
2. `POST /api/create {"description"}` → poll `GET
   /api/create/{job_id}` until `done` (`verdict: knob`).
3. `POST /api/update {"prompt", "trait", "doses"}` → render
   `columns`, append `token` events per `col`, show `complete`.
4. `POST /api/create/{job_id}/stop` or `/api/stop` to cancel.
