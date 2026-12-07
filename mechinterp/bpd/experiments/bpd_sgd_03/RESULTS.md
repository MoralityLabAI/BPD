# BPD-SGD-03 execution report

**The matched-dose comparison was blocked at clean screening.** All four registered screening workers reached the 25-second deadline before recording a board outcome. The run therefore had no assessed development roots and yields no whole-board repair or clean-board harm rates for either arm. [Pinned registration](https://github.com/MoralityLabAI/BPD/blob/08bc61cfad521ad2e92ec68924ab1120deec7d32/mechinterp/bpd/experiments/bpd_sgd_03/README.md)

## Synthetic tests and screening

All three local synthetic tests passed before native work. They covered the full tied-weight derivative against finite differences, deliberate truncation, exact checkpointed recomputation, the signed projection and FP32 dose, and the paired repair and harm gates. The launcher verified the pinned checkpoint, factors, both inherited bases, parent parity receipts, and instrumentation and supervisor hashes. [Synthetic receipt](receipts/synthetic-local.json), [provenance](receipts/provenance.json)

The ordered manifest retained all 32 registered screen slots. Unique-solution generation succeeded on 30 slots. Slots 14 and 30 exhausted their allotted attempts and retained their places. The six fit roots and two derivative-audit roots were generated, and the fresh-roster checks found no identity or content overlap with the archived SGD-01 and SGD-02 roots. [Frozen roster](receipts/roots.json)

| Screening worker | Completed boards | CPU seconds | Peak job commit | Bounded outcome |
| --- | ---: | ---: | ---: | --- |
| 0 | 0 | 9.63 | 130.5 MiB | Deadline termination |
| 1 | 0 | 12.03 | 139.5 MiB | Deadline termination |
| 2 | 0 | 9.80 | 131.9 MiB | Deadline termination |
| 3 | 0 | 7.05 | 126.4 MiB | Deadline termination |

Every launch used the inherited Windows Job Object with a hard 6 GiB process-tree commit ceiling and one active process. The deadline entries include termination overhead. The workers produced neither screening outcomes nor per-visit parity measurements, so the assessment roster could not be admitted. The failure receipt's parity-stop wording denotes missing measurements. [Screening ledger](receipts/ledger.json), [stop receipt](receipts/failure.json)

## Independent fit continuation

The separate continuation used the same frozen fit roster and the untouched fit allocation. Six scheduled fit launches and both allowed checkpointed reserves yielded one admitted endpoint gradient. Fit A supplied zero of its three required gradients. Fit B supplied one. The successful worker finished in 17.45 seconds on `sgd03-fit-b-270302207-01`, with FP32 endpoint loss reported as 0.0 and a physical gradient norm of `2.8035 × 10⁻²⁷`. The archive also retains the second gradient file for `sgd03-fit-b-270302207-02`. Its worker was terminated at the deadline with exit 124, so the file was excluded from fitting. Neither fit reached the three-root requirement for freezing an edit. [Admitted gradient](receipts/fit-continuation/workers/fit-270302207-1/gradient.json), [timed-out gradient artifact](receipts/fit-continuation/workers/fit-270302207-2/gradient.json), [fit continuation ledger](receipts/fit-continuation/ledger.json)

The matched-dose and derivative-audit gates remain unmeasured, along with repair and harm. EvalMath stayed gated and all existing sealed splits were preserved. The combined run consumed 12 of 32 allowed native launches, including 11 deadline terminations, and zero confirmation workers. Measured CPU usage was 326.66 seconds including controller and roster work. Peak worker commit was 702.3 MiB. [Comparison status](receipts/comparison-status.json), [combined accounting](receipts/accounting.json), [artifact checksums](receipts/SHA256SUMS.json)

## Reproduction

From the repository root on Windows, supply the hash-locked local checkpoint and a fresh output path. Run the synthetic checks before native admission. The independent fit continuation applies only to an exhausted four-worker screen with zero measurements.

```powershell
Push-Location mechinterp/bpd/experiments/bpd_sgd_03
python -m unittest discover -s . -p 'test_*.py' -v
Pop-Location
$factors = 'notes/data/bpd_b4_v2_stage4_weights.pt'
python -m mechinterp.bpd.experiments.bpd_sgd_03.run --checkpoint $checkpoint --factors $factors --out $screeningRun
python -m mechinterp.bpd.experiments.bpd_sgd_03.fit_recovery --checkpoint $checkpoint --factors $factors --screening-run $screeningRun --out $fitContinuation
```
