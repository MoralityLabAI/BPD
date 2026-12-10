# CAPSPIKE-02A: budgeted modular witnesses and distillation controls

Date: 2026-12-10. Parent: 70e7205c119e6ee9f157ebda7f97bab44dc5cd3e
(CAPSPIKE-01 draft PR #341). Dedicated stacked branch
research/capspike-02-20261210.

Evidence: exact finite solver/verification implementation, local CPU tests
and descriptive engineering timing on exposed public development roots.
No teacher calls, student fitting, GPU execution, native model intervention
or protected cohort access. Paid API spend: zero.

## Task and proof of solver completeness

Find any binary vector m with C m = b mod p and Hamming weight <= k.
C has r=max(2,floor(n/2)) rows and k=max(1,floor(n/4)). Generator draws a
weight-k witness, computes b, rejects zero b and discards the witness.
All valid masks are accepted, including alternative or lower-weight
solutions. The planted witness and root ID are omitted from model prompts.
This is a public seeded synthetic generator, so seeds are reconstructible
from source; these roots cannot serve as secret confirmation.

Verification sums selected columns in O(r*k) modular arithmetic plus
O(n) mask checking, without calling a solver or testing minimality.
MITM enumerates subsets of each half up to weight k. For each left
residue it keeps a minimum-weight representative (enumerated in
nondecreasing weight). For each right subset, any compatible left
witness of total weight <= k can be replaced by that representative.
Consequently a match is sound and failure after enumerating both
halves is complete for the stated domain. The reference implementation
bounds n<=32 and k<=8; exhaustive reference restricted to n<=16.
No claim of new complexity theory or optimal solver speed.

## Public task manifest

| Split | n | p | Count |
| --- | --- | --- | ---: |
| train | 4,8,12,16 | 5 | 1024 |
| dev | 4,8,12,16 | 5 | 256 |
| transfer_dim | 24,32 | 5 | 128 |
| transfer_mod | 4,8,12,16 | 7 | 256 |
| transfer_joint | 24,32 | 7 | 128 |

Total 1792 distinct task hashes; deterministic generation checked for
all. Size-scaling lanes also increase the number of constraints and
weight budget. They are not a pure dimension-only intervention.
The modulus lane changes p at matched dimension and budget.
These are abstract modular systems inspired by recurrence repair, not
native BPD states or a distribution of arbitrary real-world tasks.

Manifest SHA-256 of witness.digest([(root,task_sha256),...]) in SPLITS
insertion order, then dimension order, then index order:
30028aa1b49eec20b443fbfa0969e5abdd740cf78309170ec2df0a158010b592

## Replay and measured results

From this directory, Python 3.13.5 (stdlib only):

    python -m unittest -v test_witness
    python -m py_compile witness.py test_witness.py
    python witness.py --roots 8 --checks 256 > new_pilot.json

Local tests: 6/6 passed (1.385 s), syntax compile passed.
729 exhaustive small RHS/budget feasibility comparisons, valid multiple
witnesses, unsatisfiable fixtures, malformed/truncated answer rejection,
1792 distinct deterministic public tasks, 24 multirow/transfer solver
fixtures, and strict teacher certificate admission (forged split and
hash rejected). All timing pilot roots solved (96/96); exhaustive
reference returned valid witnesses on all 64 eligible pilot roots.
The timing script checks returned witnesses and aborts on a failure.

Machine: AMD EPYC 9V74 80-Core Processor, Linux 6.18.64 x86_64,
glibc 2.41, Python 3.13.5; single Python process, no GPU. No claim that
the same timings hold on the RTX 5080 host. Wall-clock timing is
descriptive and host-load dependent. One solver call per root;
256 repeated successful verifier calls per same root, not additional
independent cases. Timings include assertions and loop overhead for
the verifier, and solver dictionary construction; no model or network
latency measured. Ratio is ratio of medians, not median of paired ratios.

| Split | n | p | Median MITM ms | Median verify us | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 4 | 5 | 0.01017 | 1.6505 | 6.16 |
| dev | 8 | 5 | 0.028248 | 2.2942 | 12.31 |
| dev | 12 | 5 | 0.128515 | 3.0873 | 41.63 |
| dev | 16 | 5 | 0.451162 | 3.6501 | 123.60 |
| transfer_dim | 24 | 5 | 11.129835 | 5.4354 | 2047.65 |
| transfer_dim | 32 | 5 | 260.203410 | 7.4668 | 34848.06 |
| transfer_mod | 4 | 7 | 0.009655 | 1.6687 | 5.79 |
| transfer_mod | 8 | 7 | 0.025764 | 2.2404 | 11.50 |
| transfer_mod | 12 | 7 | 0.109981 | 3.0506 | 36.05 |
| transfer_mod | 16 | 7 | 0.514704 | 3.6041 | 142.81 |
| transfer_joint | 24 | 7 | 12.123447 | 5.9756 | 2028.84 |
| transfer_joint | 32 | 7 | 265.148288 | 7.2785 | 36429.15 |

timings.csv preserves measured per-root wall times and enumerated counts.
Each row identifies split,n,index; recompute task hashes from make_task.
verify_total_ns is the elapsed time across 256 checks. All rows solved;
blank exhaustive fields mean deliberately skipped by the size guard.
The original runtime JSON was compacted to this CSV for publication;
the CSV is the archived timing receipt. No hidden witness or checkpoint.

SHA-256:
- witness.py: 9dc2c7d3e49b0bc48c767d1af3e299105f43396dc6345f3b3c7392ec8c4787e0
- test_witness.py: 6a2d2dbb5eee4673f4213d825b7697ae5ce334756b60c2b1fca82f6fccff97cf
- timings.csv: d672567b50b6486a78c42c479cf18045d39189cf16953e68471cebf2b5c40c8e

Important negative result for neural routing: despite the large solver/
verifier cost ratio, the tested solver solves n=32 within roughly 0.26 s
median. It may beat a language model on actual latency. Include direct
solver dispatch, optimized classical solvers, bounded randomized search
and solver-plus-student proposal arms. Benchmark n>32 only after adding
explicit memory/time caps and a more efficient solver. This pilot does
not show a learned solver advantage.

## Distillation isolation protocol (prospective)

The CAPSPIKE-01 verified traces were computed by an oracle on roots
admitted by teacher success. Here certificate_prompt requests explicit
JSON: binary mask, ordered selected indices, and every running modular
residue. verify_certificate checks each submitted arithmetic step with
no search; admit_teacher preserves the teacher submission and enforces
canonical train-root provenance. It rejects incorrect, truncated and
forged records; no oracle repair is substituted. The certificate proves
a witness, not how the teacher discovered it. A search trace requires
separate semantics for candidate proposals, eliminations and updates.
Collect actual teacher certificates before any student experiment;
teacher ID string is caller-supplied, so log authenticated checkpoint
and run provenance independently. Keep invalid submissions in the
ledger (not admitted to certificate SFT).

A: oracle mask. B: oracle certificate on train population sampled by
a fixed stratified policy. C: oracle certificate on teacher-selected
roots. D: teacher certificate on identical admitted roots as C.
E: verified teacher repair trajectories. F: student on-policy failure
correction. C/D same roots, same witness where possible (produce oracle
certificate for teacher's valid witness), same prompt, and same
generation contract. B/C matched root counts by n,p,k,r and registered
difficulty features measured by a solver before selection. Distinguish
success selection from valid-certificate selection and report attrition.
Run separate root-matched and actual-token-matched schedules; never
hide changes in repeated examples or loss weights. Same checkpoint,
optimizer and adapter budget, at least three independent paired fit
seeds for promising contrasts. Evaluate all selected arms on fresh
independent public-development families; eventual confirmation requires
separate private-seeded cohort and authorization. Use paired outcomes,
root-clustered uncertainty, fit-seed variance, family multiplicity.
Initial practical target: +10 pp D over C on a new transfer family,
not a declaration of statistical power. E/F require a matched oracle
repair or solver correction comparator and complete cost accounting.

## BPD-guided adapter placement (design, not implemented)

Start with a pinned student and a full rank-16 uniform baseline.
For a matrix of shape dout x din, budget r*(din+dout) trainable
parameters. Compare BPD-guided allocation with equal-budget uniform,
seeded random, magnitude/gradient and analytical baseline placements.
Account for the total FP32/BF16 adapter bytes, scales, optimizer and
actual resident memory; packed theoretical ternary sizes are separate.
Learn BPD rankings only on fresh training/development worlds, respecting
shared physical weights across loop passes; do not double-count a tied
matrix. Before a mechanism claim verify native physical delivery, state
radius, correct-cell recovery/corruption, continuation and matched
displacement/energy shams. An adapter-selection gain alone is a
functional efficiency result.

## Evidence gates and next action

Unit: independently generated task root. n_units=96 timing roots,
n_cases=96 solver timings and 24576 repeated verifier checks;
64 exhaustive cross-checks. Primary contrast: exact MITM versus
verification latency, same task and witness. Physical intervention dose,
mechanistic scientific/sham floor, native causal controls and mechanistic
power are not applicable to this source-level timing pilot. Planned
future teacher/student controls are above; actual model comparisons=0.
EvalMath skill read; no measured independent native model effect or sham
input exists, so preflight.py was not run and no READY verdict is issued.
All public roots are exposed. Verdict: CPU engineering pilot only;
confirmation_authorized=false. Hosted CI, live Tinker and local GPU
tests not run. No protected BPD cohort read or modified.

Next: generate a train-only certificate acceptance receipt with free
Inkling and paired oracle controls; calibrate difficulty only on train
roots. Before broad neural training, establish a competitive solver
baseline and measure whether the neural proposal can reduce wall time.

---

## CAPSPIKE-02B Continuation Summary (2026-12-11)

All prospective items above have been implemented, executed at `$0.000000`
paid API spend (`0` new persistent Tinker checkpoints), and recorded in
[`REPORT.md`](./REPORT.md) with 6 scrubbed JSON receipts under
[`receipts/`](./receipts/):

- **Unchanged CAPSPIKE-02A baseline:** `witness.py`, `test_witness.py`,
  and `timings.csv` remain unmodified (`capspike02-v1` manifest SHA-256
  `30028aa1b49eec20b443fbfa0969e5abdd740cf78309170ec2df0a158010b592`).
- **New modules:** `search_cert.py` (search-decision/elimination/propagation
  certificate language & zero-solver verifier), `solver_large.py` &
  `bench_large.py` (`n=48..128` bounded ISD/DPLL & neural proposal search),
  `harvest_certificates.py` (free Tinker `$0.00` certificate harvester),
  `distill_controls.py` (root-matched & actual-token-matched
  `SmolLM2-135M-Instruct` distillation controls), `bpd_lora.py`
  (equal-trainable-parameter BPD-guided selective LoRA at ranks `4,8,16,32`),
  `bench_pocketgoblin.py` (end-to-end PocketGoblin latency, resident
  VRAM/RSS, and SQLite FTS5 ledger), and `test_capspike02b.py`.
- **Receipts (`receipts/`):**
  - `teacher_certificate_harvest.json` & `teacher_certificate_followup.json`
  - `controlled_distillation_smollm2_135m.json`
  - `large_dim_48_128_benchmark.json`
  - `bpd_selective_lora_smollm2_135m.json`
  - `pocketgoblin_e2e_latency_memory.json`
- **Local CPU test & compile verification:**

```bash
python -m unittest -v test_witness test_capspike02b
python -m py_compile witness.py test_witness.py search_cert.py solver_large.py harvest_certificates.py bench_large.py distill_controls.py bpd_lora.py bench_pocketgoblin.py test_capspike02b.py
```

See [`REPORT.md`](./REPORT.md) for full paired positive and negative
results, statistical uncertainty, resident memory/latency breakdowns, and
explicit scope gates (`confirmation_authorized=false`; no protected BPD
cohort accessed).
