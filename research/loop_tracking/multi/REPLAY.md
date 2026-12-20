# Reproducing the multidirection study

## Offline CPU replay

Extract the companion ZIP. Run from its root with Python 3.12, NumPy
2.5.4 installed in the interpreter environment and assertions enabled.
The ZIP includes TraceFixer's schema and the EvalMath planner with
their licenses. No model, adapter, torch package or network is needed
for this stage.

```powershell
$env:PYTHONPATH = './dependencies;./research/loop_tracking;./research/loop_tracking/blind;./research/loop_tracking/transfer'
python research/loop_tracking/multi/test_multi.py
python research/loop_tracking/multi/verify_multi.py dependencies/preflight.py
```

This recomputes the gate, fits both heads again on the **previous**
transfer archive to check equality, then scores with the **frozen file**.
It checks source and data bindings, trial separation, meter and read
identities, paired events and cues, both shuffled prediction passes,
the prior detector comparison, top-token differences and all summary
arithmetic. Exact equality of floating-point margins can depend on the
NumPy build. The detector subprocess uses Python -I with numeric input
only. This is a code and data boundary for the audited scorer.

Native logits, raw activations and private weights stay local. The
packet carries projected features, signed route metadata, the trained
detector, raw margins, and compact behavioral measurements. The
offline audit cannot recalculate probabilities from absent logits or
attest to private GPU execution. Source and data digests do not provide
zero-knowledge proofs.

The incremental Git bundle covers the local research branch with
prerequisite f0b81303995b429b9d60b3f73bf88cec59145df2. The accompanying
binary patch is relative to f697c23f914c17c148badc1115262ee8b7c9cf46.
Check the bundle with git bundle verify in a clone containing its
prerequisite. Use the ZIP's archived source files with LF line endings
when checking hashes.

## Native GPU protocol

Preserve the original evidence. In a separate reproduction copy use
the source and PLAN.md from this directory without new measurement
files, generated NPZ files or a pre-existing TRACK_WORK/multi directory.
Retain the upstream studies, their receipts, and the local private
caches, including TRACK_WORK/transfer/adapter-bank.safetensors. Follow
the [parent](../REPLAY.md) and [transfer](../transfer/REPLAY.md)
instructions for pinned dependencies, paths, checkpoints and BPD
factors. Include the BPD repository, research/loop_tracking, its blind
and transfer directories, TraceFixer/src and PianoKeyNeckTie's
research/nanbeige43_bitagent directory on PYTHONPATH. Set PKNT_ROOT,
TRACK_WORK, INKLING_LOCAL and NANBEIGE_LOCAL. Keep HF_HUB_OFFLINE=1,
OMP_NUM_THREADS=4 and OPENBLAS_NUM_THREADS=3. Run each script by path
from the BPD root. PLANNER is the pinned EvalMath preflight.py.

| Stage | Environment | Script under research/loop_tracking/multi |
|---|---|---|
| Gate | CPU | ledger.py PLANNER |
| Fit and freeze | CPU | learn.py |
| Train 96 matched pairs | Inkling 12100M | fit_panel.py |
| Receiver panel | Nanbeige 8900M | receiver_panel.py |
| Native adapter evaluation | Inkling 9700M | sender_panel.py |
| Full next-token probe | Inkling 11700M | behavior.py |
| Projection and scoring | CPU PyTorch | score_multi.py |
| Join and summarize | CPU | report_multi.py |
| Supplementary baseline | CPU | compare.py |
| Exploratory swap after primary readout | CPU | swap_control.py |
| Tests | CPU | test_multi.py |
| Verify | CPU | verify_multi.py PLANNER |
| Figure | CPU Matplotlib | plot_multi.py |

Start the GPU stages only after the freeze. Use vramorama run with
the indicated lease, --settle 5 --wait 3600 --guard-power 60 and
PyTorch 2.11.0+cu128. Use Transformers 4.51.3 for Nanbeige and
5.24.1 for Inkling. Use CPU PyTorch 2.15 for projection.

The exact panel is public after this analysis. A new confirmation
needs independent samples and a new predeclared protocol.
