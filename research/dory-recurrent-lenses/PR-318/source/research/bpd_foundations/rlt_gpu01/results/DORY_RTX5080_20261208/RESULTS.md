# Dory RLT-GPU-01 results

The visit-shared two-write AdamW lens scored **12.11%** simultaneous reversible correctness versus **15.625%** for the one-write lens on twelve fresh registered native TRM roots. The paired repeat-minus-once difference was **−3.52 percentage points** (descriptive root bootstrap 95% interval **[−11.65, +3.84] points**). There were 89 paired recipient gains and 143 losses. Four roots favored repeat, five favored once, and three tied. The contrast missed the registered +10-point advancement threshold and the full length-two signature requirement. Retire this scheduling contrast under the registered recipe. No confirmation cohort was created or accessed.

## Registered AdamW contrast

The twelve independently fitted model/symbol roots (`1261501..1261512`) are the sampling units. Each contributes 128 held length-three prefixes and 20 continuation words inside the same unary algebra. The primary evaluates simultaneous correctness on II, IX, XI, and XX. Both interventions spend an absolute per-token chord of one original L radius across these length-two paths. The repeat arm spends half before each native operation and shares its lens weights across both visits. The first update target and its algebraic transition are supplied. All-six reversible and full-20 scores include the one-operation outcomes, where repeat spends half the once dose.

| Intervention | Four reversible (%) | Complete length-two (%) | All six reversible (%) | Complete 20 (%) | Gross reset corruption (%) |
|---|---:|---:|---:|---:|---:|
| Clean | 0.98 | 0.98 | 0.26 | 0.26 | 0.00 |
| Learned once | 15.625 | 15.625 | 3.32 | 3.32 | 0.10 |
| Learned tied repeat | 12.11 | 11.98 | 2.87 | 2.80 | 0.08 |
| Once-trained lens applied twice | 4.62 | 4.62 | 1.11 | 1.11 | 0.05 |
| Repeat-trained lens applied once | 7.75 | 6.97 | 5.34 | 5.08 | 0.45 |
| Wrong-target repeat | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 |
| Signed scalar centroid | 7.81 | 7.16 | 3.71 | 3.58 | 0.44 |
| Fitted fixed direction | 2.08 | 2.08 | 0.39 | 0.39 | 0.16 |
| Sham 0 | 0.72 | 0.72 | 0.20 | 0.20 | 0.06 |
| Sham 1 | 0.65 | 0.65 | 0.13 | 0.13 | 0.11 |
| Sham 2 | 0.65 | 0.59 | 0.07 | 0.07 | 0.11 |
| Sham 3 | 0.72 | 0.65 | 0.20 | 0.20 | 0.06 |
| Privileged one-shot direction | 22.07 | 21.88 | 5.27 | 5.21 | 0.10 |

Repeat exceeded the scalar, fitted fixed, mean-sham and wrong-target arms on the primary metric. Gross reset corruption stayed within the 5% cap. The denominator is all 14 reset endpoints per recipient and corruption counts clean-correct outcomes changed to incorrect. The independent audit reconstructed all 399,360 endpoint scores, paired gain/loss counts, reset recovery, and both writes' geometry from raw data. The largest absolute L radius, chord or cumulative-path error was 2.38×10⁻⁶ against the 10⁻⁴ tolerance. The intervention runner separately checked bitwise equality of H and exact full-head parity at the edits.

## Attainable recovery

The privileged, recipient-specific direction achieved **22.07%**, 9.96 points above the repeat lens and 6.45 points above the one-write lens. The solver optimized four fixed restarts of 96 updates and selected each recipient's lowest final joint loss. It accessed held-recipient target losses after both ordinary lenses and the fixed-direction control had completed training. The archive retains its per-step losses, all final losses, selections, logits and geometry. The achieved rate is a lower bound for the privileged one-shot intervention within the registered geometry.

On fit prefixes the once lens scored 15.42% joint reversible correctness and the repeat lens 10.21%. The repeat lens attained lower mean joint CE (2.625 versus 2.685) while satisfying the four argmax targets less often. The correctness gap was already present on fit prefixes, which leaves limited support for an explanation based only on generalization. The privileged direction recovered additional cases, but the difference leaves the respective contributions of the shared lens parameterization, the loss and finite optimization budget unresolved.

## CUDA engineering and test receipts

The RTX 5080 Laptop GPU used Torch 2.11.0+cu128, CUDA 12.8 and driver 577.05. The first 3 GiB VRAMorama lease stopped at the registered 82 °C threshold after six roots. A 45-second readmission attempt ended when an earlier 12.5 GiB reservation left 2,599 MiB available. The next 3 GiB lease waited for that reservation to clear, verified all six completed raw hashes, and finished the remaining roots with 71 °C boundary cooldowns and the original absolute 45-minute deadline. The source comparison confirmed identical numerical functions across the stop and resume. The six-root audit and its preflight are preserved as an interrupted-prefix record.

Both CUDA smokes produced identical raw SHA-256 and exact CPU/CUDA argmax. The maximum absolute logit and gradient differences were 1.19×10⁻⁶ and 4.66×10⁻⁹ respectively under `rtol=atol=2e-4`. Each smoke independently audited 33,280 endpoints. In the first synchronized five-batch measurement, CPU and CUDA forward/backward took 70.06 and 40.55 ms per warm batch (1.73×, about 36.5k and 63.1k continuation endpoints/s). The separate first-call times were 90.0 ms and 1.029 s. The resumed smoke measured 187.71 and 31.49 ms per warm batch (5.96×, about 13.6k and 81.3k endpoints/s). These are observed timings under different host conditions. The first smoke's CUDA allocator peaks were 91.0 MiB allocated and 100 MiB reserved. The resumed development segment peaked at 90.6 MiB allocated and 102 MiB reserved and processed about 635 held endpoints/s including cooldowns and privileged diagnostics. The independent audits ran separately. Across all roots, the once and repeat fits took 48.53 s and 53.65 s for 1,152 optimizer updates each.

All three gym unit tests passed in the full checkout, the CPU smoke independently audited 33,280 endpoints, and the instrumented CPU smoke preserved all 60 original arrays exactly. The broader configured pytest suite had 117 passes and five ARG-03 setup errors from an absent `dev96_compact.json`. An initial run also hit an unrelated Windows text-encoding failure that cleared with `PYTHONUTF8=1`. The broad-suite failures and all test receipts are preserved.

The same-host development replay completed in 257.16 s and independently audited another 399,360 endpoints. All twelve raw archive SHA-256 values, teacher and initial/fitted weight hashes, and non-timing root metadata matched exactly. The replay includes the six pre-stop roots and the six post-resume roots.

## Native Prime RL Muon comparison

The separate optimizer contrast was committed at `517d5616a869fc379eee74507186895dc43c0f90` before any optimizer readout on the twelve fresh roots `1261601..1261612`. Both tied recurrent lenses started from the same initialization and trained for 96 full-batch updates per root. The optimizer used the unmodified Prime RL v0.12.0 single-process source in Torch force-eager mode. Five updates, including a zero-gradient step, exactly matched both the reference parameter values and momentum on each of the three lens matrix shapes, independently on CPU and on CUDA. The CUDA smoke and its independent audit passed before development.

Prime Muon scored **0.065%** (1 of 1,536) versus **4.36%** (67 of 1,536) for AdamW, a **−4.30-point** paired difference (descriptive root bootstrap 95% **[−10.94, 0.00]**). Muon gained zero recipients and lost 66. Three roots favored AdamW and nine tied. Both arms scored the same respective percentages on the complete length-two signature. Time for 1,152 optimizer updates was 23.19 s for Muon and 22.45 s for AdamW. The raw audit verified 61,440 endpoints and a maximum path geometry error of 1.43×10⁻⁶. This outcome applies to the registered Muon and AdamW recipes at the matched budget on these development roots. [Pinned upstream optimizer source](https://github.com/PrimeIntellect-ai/prime-rl/blob/0c846e03b025a65b3c9a62a439f547a48ecc938a/src/prime_rl/trainer/optim/muon.py)

The final lease release receipt was recorded 29 minutes 22 seconds after the original watchdog window opened, including the interrupted attempt, admission waits, replay and Prime comparison. The lease ledger was empty at release. The highest monitored process working set was 1.90 GiB, the lowest available host RAM was 19.16 GiB, and the largest monitored staged output was about 135 MiB. The run used local compute with $0 cloud spend. Confirmation access was zero.

## EvalMath planning

Pinned EvalMath `814bc8f4bdac895f13c2811a204ba711503b8516` ran with `--report --strict` on the twelve-root pilot. The registered input and the matched-only input both returned **`NO_POSITIVE_PILOT_SIGNAL`**, statistical gate **`BLOCKED`**, strict exit **2**. Reasons were `heldout_unsealed`, `sham_quantile_uncalibrated`, and `pilot_effect_not_above_mechanistic_variation_floor`. The experiment planned and read one primary contrast. The largest observed absolute matched sham difference was 2.34 points. The 95/95 sham envelope remains uncalibrated because it requires at least 59 independent roots. The planning model estimated about 15.01-point resolution for a hypothetical 64 roots. The observed development contrast governs the advance decision.

## Branch integration and teacher loss replay

The remote branch added overlapping instrumentation while the GPU session was active. The handoff merges both histories and preserves the original execution commits and archive hashes. The merged auditor revalidated the original primary, replay and Prime receipts. All three gym tests passed again, and the merged CPU smoke preserved all 64 existing arrays and recorded its new teacher loss history. The merged runner verifies the inherited 3 GiB lease against the live ledger and writes atomic completed-root records.

[TEACHER_CPU_REPLAY.json](TEACHER_CPU_REPLAY.json) contains separately reconstructed pre-update teacher losses for all 24 development teachers in the primary and optimizer studies. The Torch default SDPA configuration failed the first hash check. Using the registered mathematical SDPA mode reproduced all 24 measured teacher hashes, all 24 initial lens hashes, and the measured final teacher losses exactly. The original GPU archive retains the actual fit and optimizer loss traces captured during the run. The supplementary CPU replay added the teacher trajectories without modifying the measured CUDA artifacts.
