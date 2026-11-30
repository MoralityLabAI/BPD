# BPD Kit for Goose GDK

Native Rust research console with operator-run public development recipes. The
GDK StateMachine uses one typed read-only tool, bpd_evidence. Standalone app,
not a Goose Desktop extension.

| Profile | Native backend | Scope |
|---|---|---|
| collatz | BPD-COL-01 | Exact replay of 172 arithmetic parameters, 44,204 states; observer closure, delayed visibility, legal matched donors. |
| ink-source | INK-BPD-06 | Two constructed native writer-reader cases, local derivatives and finite edits; zero scored tasks or training. |
| schedule | extract_schedule(CIOutputs) | Explicit four-pass importance inputs; duty, entropy, center, switching. |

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
selection budgets, matched shams and fresh development tasks. Cross-app
SelfModels/DataGoblin receipt ingestion and trained checkpoint adapters remain
future qualification work.

GDK reference implementation:
https://github.com/MoralityLabAI/SelfModels/tree/2a08bf04174740e712274d5fe67845e5d1c4a18e/apps/goose-gdk
