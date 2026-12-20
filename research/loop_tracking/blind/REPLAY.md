# Verification and reproduction

## CPU replay from the handoff ZIP

From the extracted folder, use Python 3.12 with NumPy 2.5.4 installed in
the interpreter's environment for exact replay. The detector uses Python's -I
flag. A NumPy install accessible only via PYTHONPATH will be invisible
to that process. The ZIP includes the licensed TraceFixer schema and
EvalMath script.

```powershell
$env:PYTHONPATH = './dependencies;./research/loop_tracking'
python research/loop_tracking/blind/verify_blind.py dependencies/preflight.py
```

The verifier refits the detector from anonymous component tables, checks
feature pairing, repeats inference, verifies wiring comparisons and
recalculates the report. No models, PyTorch, credentials, network, or
adapter files are needed. The handoff includes a cumulative Git bundle
relative to f0b81303995b429b9d60b3f73bf88cec59145df2 and a standalone
patch relative to e21e05f0cfca3f8e42cd4ff2535ed232d07d970a.
Verify the Git bundle in a clone containing the base. The branch remains
local under the user's publication instructions.

The archive preserves low-dimensional projections of synthetic trials.
It excludes raw hidden states, fitted adapter weights, checkpoint files
and private workspace paths. Row permutations are committed after each
run for replay. Permutations, receiver endpoint indices and all labels
are kept outside test inference. Detector code is fixed and audited.
The process separation is an experimental information restriction.
It offers no protection against malicious code reading unrelated files.
The verifier requests identical decision signs, including the numerical
roundoff of the two zero-association controls. Different NumPy builds
may disagree on those signs even when balanced scores agree.

## Native reproduction

Native steps require the original experiment's private files as well as
its software environment. See [parent setup](../REPLAY.md) and the
[original normalization plan](../OBSERVABLES.md). Leave prior receipt
files intact. Start in a separate copy of the source before the blind
experiment created its receipts. Set TRACK_WORK to the original cache
root. The follow-up writes under the blind subfolder. Use Python with
assertions enabled. Pin both checkpoints, the original quote axis,
private-fit.safetensors, both SVD bases, TraceFixer, EvalMath and
PianoKeyNeckTie to the parent study's identities.

Use the BPD repository root as the current directory. Add the blind
subdirectory to the original PYTHONPATH. The CPU runner uses NumPy
and PyTorch. The GPU runners use PyTorch 2.11.0+cu128 with Transformers
4.51.3 for Nanbeige and 5.24.1 for Inkling. The planner argument is
the EvalMath skills/evalmath-mechinterp-power/scripts/preflight.py file
at commit 641088594873f15eb01d3880449c56867b6d788a.

Run the following scripts relative to research/loop_tracking/blind.
Wait for each previous command to succeed. Use vramorama run with a
reservation sufficient for the measured peak, 5 seconds to settle,
a 60-second power guard and a maximum admission wait of 900 seconds for
development or 3600 seconds for confirmation. Reserve 8900M for Nanbeige.
Inkling used 11800M for development and requested 7900M for confirmation
after measuring a development peak below 6500 MiB. A launcher timeout
conveys no scientific information.

| Stage | Runner | Command arguments |
|---|---|---|
| Receiver pilot | Nanbeige | capture_rx.py dev |
| Instrument check | CPU | preflight.py PLANNER |
| Sender development | Inkling | capture_tx.py dev |
| Monitor fit and freeze | CPU | experiment.py dev |
| Sender confirmation | Inkling | capture_tx.py test |
| Receiver confirmation | Nanbeige | capture_rx.py test |
| Blind scoring | CPU | experiment.py test |
| Join and estimate | CPU | analysis_blind.py |
| Replay | CPU | verify_blind.py PLANNER |

The receiver and sender can run in either order within a split. The
preflight must pass before fitting. A frozen lock is required for both
confirmation runs. The CPU replay verifies measurements and arithmetic
without independently certifying the local hardware or computation.
Reusing these test seeds after seeing results counts as a reproduction.
