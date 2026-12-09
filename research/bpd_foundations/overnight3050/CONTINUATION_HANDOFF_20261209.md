# Continuation audit and handoff

The resumed eight-hour session reserved its final hour for audit and handoff.
The 87 C user limit, or a lower applicable hardware limit, was enforced by the
supervisors. The continuation resource audit checked 62 supervised jobs: no
unexpected stop or error, maximum sampled 83 C, peak sampled process-tree RSS
3,975,561,216 bytes, and minimum available host memory 10,221,256,704 bytes.
The conservative research-output count was 68,228,890 bytes, counting duplicate
receipts and excluding immutable checkpoints, runtime and cache. Final audit and
unit-test supervisors are separately recorded here. The GPU reported 0 MiB in
use and the VRAMorama ledger no active leases at the handoff check.

Final validation: 22 guard/design unit tests passed; 109 bundle Python files
parsed successfully. The final-hour input audit rehashed both immutable model
inventories, the Theta store and original 14-family provenance binding. The
additional family evidence has its own independent source and score audits.
The pinned FDN-07 EvalMath preflight returned strict exit 2,
PILOT_EFFECT_BELOW_FLOOR, and a BLOCKED statistical gate. The wrapper's zero
exit records successful collection of that expected failing verdict.

Registered finite-difference audits failed for the two-block development
cohort and for the original cohort in the eightfold input-scale counterfactual;
those cohort gradients were not scored. Fresh one-block cohorts passed their
registered checks. Mixed-device Theta controls remain diagnostic because full
per-arm CUDA parity was incomplete. Earlier CUDA work stopped at the authorized
87 C limit; an associated GPU reset was reported, but its cause is unknown.
The original Dory pilot was not restarted. No new causal Theta or joint pilot,
protected-cohort access, hosted job, or behavioral confirmation was run.

See CONTINUATION_20261209_RESULTS.md for findings, RESEARCH_ROADMAP.md for
next priorities, and receipts/continuation_handoff/ for exact audit records.

