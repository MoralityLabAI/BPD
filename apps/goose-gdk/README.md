# BPD Kit for Goose GDK

Native Rust research console with operator-run public development recipes. The
GDK StateMachine uses one typed read-only tool, bpd_evidence. Standalone app,
not a Goose Desktop extension.

| Profile | Native backend | Scope |
|---|---|---|
| collatz | BPD-COL-01 | Exact replay of 172 arithmetic parameters, 44,204 states; observer closure, delayed visibility, legal matched donors. |
| ink-source | INK-BPD-06 | Two constructed native writer-reader cases, local derivatives and finite edits; zero scored tasks or training. |
| schedule | extract_schedule(CIOutputs) | Explicit four-pass importance inputs; duty, entropy, center, switching. |
| intervene | classify_transient_sustaining / compute_transition_operator | Untrained seeded recurrent matrix, full four-pass continuation, clean/restore parity and rotation controls. |
| train-pilot | BPDModel + AdamW | Four roots, four selectors; actual equal-presentation toy fits, PILOT_ONLY. |

From repository root (Python 3.11+):

~~~sh
python -B -m unittest discover -s apps/goose-gdk/tests -v
python -B apps/goose-gdk/bridge.py --profile collatz --out ../bpd-collatz.json
# Install CPU PyTorch and NumPy for the following two:
python -B apps/goose-gdk/bridge.py --profile ink-source --out ../bpd-ink.json
python -B apps/goose-gdk/bridge.py --profile schedule --out ../bpd-schedule.json
cd apps/goose-gdk
cargo test
cargo run -- --validate ../../../bpd-collatz.json
~~~

Set GOOSE_BPD_MODEL to your local model alias and OPENAI_API_KEY to the configured
key; default provider root is http://127.0.0.1:8000. Verify server compatibility.
Rust 1.94.1+ and GDK alpha.12 follow the SelfModels app conventions.

~~~sh
cargo run -- ../../../bpd-collatz.json ../../../bpd-runs "Use bpd_evidence; explain the d73 matched control and observer closure."
~~~

Set GOOSE_BPD_BASE_URL explicitly for external providers; the provider receives
evidence and prompt. Use public data. PowerShell: set $env:GOOSE_BPD_MODEL and
$env:OPENAI_API_KEY. Each invocation writes a new UUID JSONL transcript and usage.
Four inference preparations and a 90-second cancellation watchdog limit the
session, not provider retries or billing. No resume or tamper-proofing.

Fixed public recipes only; CPU execution, 180-second subprocess timeout,
thread caps, source cleanliness before/after, full revision and selected SHA-256
source hashes. Output must be new and outside the source checkout. Packet limit
32 KiB; no silent truncation. The Rust parser checks envelope consistency;
hashes are unsigned provenance, not authentication. This is a trusted operator
environment, not a sandbox.

ARG-03-N remains sealed. No agent-controlled shell, file access, training,
checkpoint editing, or arbitrary backend dispatch. Local source fixtures are
not trained model evidence. For later native training comparisons use the
existing BPD-DT/FUSE/TRM protocols, independent roots, clean parity, equal
selection budgets, matched shams and fresh development tasks. External checkpoint adapters remain future qualification work.

GDK reference implementation:
https://github.com/MoralityLabAI/SelfModels/tree/2a08bf04174740e712274d5fe67845e5d1c4a18e/apps/goose-gdk


## Native intervention and selection pilot (v0.2)

From the repository root in the CPU Torch environment:

~~~sh
python -B apps/goose-gdk/bridge.py --profile intervene --out ../bpd-intervene.json
python -B apps/goose-gdk/bridge.py --profile train-pilot --out ../bpd-train-pilot.json
~~~

The intervention fixture runs upstream causal role classification and a 3x3
component transition operator on a real tied recurrent linear module. It
checks native state/readout parity before interventions and clean restoration
afterward. Three SVD factors, zero ablation, four clean-RMS-matched rotations.
This is an untrained synthetic model.

The selection pilot fits TinyLoop on public synthetic delayed XOR. Four
independent seeds each get a 64-example warmup, 256-candidate pool, and fresh
128-example development set. Each arm selects 128 candidates and executes 16
AdamW updates, from the identical root-specific warmup state. Uniform, clean
loss, net all-pass causal label-NLL effect, and shuffled causal score share
the frozen scoring bank. Record all paired root outcomes and score summaries.
Equal presentations and optimizer steps are checked; this is not an equal
standalone wall-clock test. Clean-input activation RMS matching does not imply
matched realized intervention doses. Scores are descriptive and selection is
offline; no policy optimization, RL, learned BPD, or production SFT. The
promotion field is always PILOT_ONLY. Negative or null outcomes are retained.

## DataGoblin export

~~~sh
python -B apps/goose-gdk/export_curriculum.py --out ../bpd-curriculum
python -B apps/goose-gdk/export_curriculum.py --verify ../bpd-curriculum
~~~

Creates records.jsonl (exact public mechanistic QA with messages, record IDs,
source revision and replay digest) and manifest.json (payload digest, exclusion
family, candidate status and intake requirements). Replays BPD-COL-01 on every
invocation. No corpus token count or admission is claimed. DataGoblin must
deduplicate against its existing arithmetic corpus and exclude these examples
and all derivatives from relevant evaluations; no automatic training ingestion.
Neural pilot metrics and provider transcripts are excluded.

## SelfModels interoperability

The already implemented
[SelfModels native BPD bridge](https://github.com/MoralityLabAI/SelfModels/blob/2a08bf04174740e712274d5fe67845e5d1c4a18e/apps/goose-gdk/bpd_bridge.py)
replays its original synthetic trajectory and instruments the actual slow GRU
recurrent matrix. It pins upstream BPD at d7457b8459ea1a32d6abddbf92ff73304a873fba.
Keep a separate clean pinned worktree for that adapter, rather than substituting
this development branch. Existing SelfModels evidence stays in that app's
schema; the BPD Kit does not accept it as a local native receipt. Shared field
semantics: source revision, explicit scope, clean parity and restoration,
component roles, transition matrices, raw/null effects and limitations.
An import with independent upstream replay must precede joint promotion.


## BPD-GDK-GYM-01

See [Neon handoff](NEON_GYM_PROMPT.md) and [runnable gym](research_gym.py).
Public synthetic delayed XOR, parity, overwrite register and two-hop pointer
tasks. Six selectors (uniform, loss, exact final-head gradient norm, BPD raw,
BPD net, shuffled BPD net); eight roots in development, two tasks and one
root in smoke. Train at depth 4 and score fresh depth 4/8/12 data.
Separate fixed-presentation and soft CPU-budget protocols. Candidate scores
are computed within each arm and charged to its CPU time. Warmup and
evaluation are measured separately. For each single-pass intervention use
the actual upstream BPD component ablation and an orthogonal output sham
with the same realized per-example write L2, checking incoming state parity,
dose and restoration. This does not imply all-pass or sphere matching.
No learned factor fit. All receipts are PILOT_ONLY.

~~~sh
python -B apps/goose-gdk/research_gym.py --mode smoke --protocol both --cpu-s 0.5 --out ../bpd-gym-smoke
python -B apps/goose-gdk/research_gym.py --mode development --protocol presentations --out ../bpd-gym-presentations
python -B apps/goose-gdk/research_gym.py --mode development --protocol cpu --cpu-s 2 --out ../bpd-gym-cpu
~~~

Outputs: per-cell JSONL, source-bound summary, exact split digests, budget
and parity receipts, and paired differences by root. Timing-based results
depend on the machine. No automatic corpus admission or held-out access.
The gym is an operator-run extension; its larger receipts are not accepted
by the existing bounded GDK evidence tool.
