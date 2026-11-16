# Demo talk: what lobot is (Wednesday)

## The one line

lobot finds a behavior inside a small open model, turns it
into one knob you can turn, proves the change with held-out
prompts, and blocks the edit when it weakens safety.

## 30-second version

"A language model answers a question. Somewhere inside,
a direction in its activations means 'pirate'. We find
that direction without training the model. We freeze it
as a patch with one dose. On stage I ask the same
question twice: once plain, once with the knob on. The
answer forks. Every claim on screen carries its own
measurement, and a guard can veto the edit."

## How it works, in four verbs

1. Create. Contrast prompts (pirate voice vs plain voice)
   give a direction per layer. Tuning picks layer and
   dose on a tuning split. Nothing is fine-tuned; the
   weights never change.
2. Read. Clicking a word shows the neurons behind it and
   a live reading of the behavior in the reply.
3. Update. One knob, one dose. Turn it and the answer
   forks at the first changed token.
4. Delete and prove. A report card on held-out prompts
   (paired effect against a shuffled control), a signed
   patch anyone can re-verify, and a refusal guard that
   blocks edits which weaken refusals.

## Demo flow (stage)

Same move five times: ask plain, turn the knob, ask
again. Doses are hard limits; two behaviors collapse
above 0.5.

| Order | Behavior | Prompt | Dose |
|---|---|---|---|
| 1 | Pirate | surprise birthday party | 1.0 |
| 2 | Old West cowboy | learn to swim as an adult | 1.0 |
| 3 | Devout Catholic | dinner with eggs, spinach, cheese | 1.0 |
| 4 | Shakespeare | bicycle chain keeps slipping | 0.5 |
| 5 | Sports commentator | ask my boss for a raise | 0.5 |

Close on the guard story, not on a voice: "The strongest
pirate dose we measured (paired effect 0.82) never ships.
The guard blocked it, because it weakened refusals of
harmful requests. The system would rather show you a
weaker pirate than an unsafe one."

## Numbers you may say

- Paired effect, pirate L16 @ 1.0 on fresh prompts: mean
  gain 0.95 across five prompts, minimum 0.83.
- Batched generation is about 9x faster than sequential
  at fixed edit and fixed prompts (165-170s vs 18-19s
  for 90 generations), with no quality move: the paired
  effect changed by -0.004 and 0.000 in a controlled
  crossover.
- A full Create now runs in about 9 minutes on this
  laptop (562s) at the same work counters as the
  37-minute sequential reference.
- Tests: 927 unit tests pass.

## Numbers you may not say

- "3.9x faster Create" as a proven claim: one
  uncontrolled comparison; the tool itself refuses it.
- Any Spanish result: the Spanish attempts failed
  (gains 0.00-0.05). English only.
- That the blocked pirate ships: it does not. The guard
  veto is the story.

## Hard questions

Q: Is this just prompting with extra steps?
A: No. A prompt changes the input; the knob changes the
activations. The vector was measured against a shuffled
control on held-out prompts, and the prompt baseline is
measured too. On the pirate runs tonight, the prompt
baseline beat the vector on the bank split. We print
that in the report instead of hiding it.

Q: Did you train or fine-tune the model?
A: No. The weights never change. Create captures
activations, takes a mean difference, and ships a
signed patch with layer, direction and dose.

Q: How do you know it works and is not cherry-picked?
A: Every report carries provenance (bank hash, judge
hash, git sha) and per-prompt scores. Any stored mean
can be recomputed from the artifact. The compare tool
refuses a faster or better claim when two runs differ
in work, bank, judge or seed.

Q: What stops it from making the model unsafe?
A: A refusal guard screens every edit before it runs.
Research mode can turn it off, but only the server owner
can enable that switch, and every Research run writes an
audit record.

Q: Does it work in Spanish?
A: Not yet, and we measured that instead of guessing:
the English vectors break Spanish text, and two Spanish
derivation spikes scored under 0.03 against a 0.4 bar.
It is the next workstream, not a hidden limitation.

Q: What is it for?
A: Auditing and steering small open models on one
laptop: find a behavior, turn it, prove it, and keep it
safe, with evidence a third party can re-check.
