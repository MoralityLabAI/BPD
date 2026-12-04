# BLC-07 free Inkling development protocol

The hosted route is Tinker’s OpenAI-compatible chat endpoint with the exact
`thinkingmachines/Inkling-2-Mini:peft:65536:free` ID. The client rejects a
different response model. Each request has one user message with no session
history. Temperature is zero, effort is 0.1, and response budget is 1,024
completion tokens (including the provider's reasoning channel). An initial
512-token transport pilot and effort probes were retained separately. The
main seeds are fresh relative to those probes.

## Frozen development grid

- 64 independent generator seeds. Each contributes one graph from depths
  2–4 and one from depths 5–6, with depths assigned by seed index. Each graph
  receives the original seven isolated BLC-07 arms. Both graphs from a seed
  stay together when estimating uncertainty.
- Four matched prompting strategies answer the same binary reachability
  question per graph with the same start, target, rows, boundary and output
  schema. The graph's reachability label rotates within each depth so the
  binary task stays close to balanced. This is a separate comparison from
  the original seven-arm contract.
- Each seed's depth 5–6 graph receives two one-shot supervision prompts.
  The subject, example train graph, intermediate label, final label and
  scored question are identical. The example text changes whether the
  boundary state was derived from the start or from the endpoint.
  This is in-context supervision. The query has neither a supplied
  boundary state nor a supplied endpoint.
- A train-only sample uses one graph per original train seed and all seven
  arms. Independent exact replay verifies the structured traces and
  correction targets. Train generation may produce larger deterministic
  solver-only coverage. All three graph variants use split isolation.
- The extension is developmental and conditional on both initial bands'
  forward endpoint accuracy having a seed-bootstrap lower 95% bound above
  the 1/8 uniform-node baseline, along with completing the initial request
  grid without sustained throttling. Its fixed budget uses eight fresh
  seeds, each carrying one graph at each of depths 8, 12, 16 and 32.
  The same seven, four and two requests are attempted per graph.

## Outcomes

Primary behavioral comparison is bidirectional versus explicit forward
scratchpad at depths 5–6, using paired exact accuracy and observed
reasoning-content token counts. All strategies, including the direct
instruction, share a model-level reasoning effort. A direct answer here is
a prompt strategy and the model can still emit provider reasoning. Count
returned reasoning text with the native Inkling-2 tokenizer where the API
omits a breakdown. Retain provider prompt and completion token counts
separately. A capped response stays in exact-accuracy denominators and its
visible reasoning count is the amount observed before truncation.

Each attempt records raw body, latency, status and retry information. A
429 can be retried once after the global rate gate. The runner syncs
requests and responses to append-only per-root checkpoints. The extension
and all inference are exposed development. No model training or
confirmation was commissioned for this protocol.

The qualitative hypothesis concerns compact computation. The hosted sample
can measure visible reasoning and end-to-end latency. Testing latent
compaction requires interventions on model activations measured at
matched physical displacement and an independently calibrated sham.

## Answer-only direct prompt

The original direct condition shared a terse-scratchpad cue with the other
strategy prompts. A separately scheduled paired direct condition removes
that cue and asks for just the answer. It uses exactly the same graph,
endpoints, label and completion budget. Both conditions are reported. The
supplement was added during the main run, so its estimates are exploratory
and its requests ran later than the other strategy prompts.
