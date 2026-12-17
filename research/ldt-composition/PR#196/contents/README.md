# LDT-COMP-12 — recurrent macro scheduling (exploratory)

Companion to EvalMath PR #126 and DataGoblin PR #158. This is a new CPU toy-model development pilot, not an intervention on an existing BPD or DataGoblin checkpoint. The confirmation cohorts listed in AGENTS.md remain sealed.

## Contract

Each step reveals a bit of a uniformly drawn assignment in a fixed order. The terminal C/D decision has a known synthetic payoff table (parity, conjunction, majority). The GRU sees a family indicator, payoff and cost ratios, problem depth, observation position and observed bits. It predicts conditional positive-outcome probability and four commitment values for another 1, 2, 4 or 8 observations followed by the best terminal action. Targets use finite enumeration of the payoff table; they are commitment-then-stop values, not the full adaptive Bellman oracle.

Two independently initialized GRUs, 5,445 parameters each, trained with AdamW for 12 epochs on 48 shared roots (64 sampled assignments per root). Development: 18 roots of depth 4–7. Deeper pilot: 24 roots of depth 8–9. Each evaluation averages over all possible assignments in a root. Report root-level means; model seeds share roots and training data and are not additional independent worlds. All arms use the same learned terminal readout. No existing checkpoint or neural mechanism is altered.

## Executed pilot

| Arm | Dev net | Deeper pilot net | Pilot observation loops | Pilot head calls |
|---|---:|---:|---:|---:|
| Fixed 2 (best fixed on dev) | 2.76042 | 2.88908 | 2.000 | 1.000 |
| Learned 1-step | 3.76194 | 2.72078 | 0.240 | 1.240 |
| Learned macro | 3.97396 | 4.39115 | 1.579 | 1.266 |
| Analytic 1-step | 4.71050 | 2.89193 | 0.997 | 1.997 |
| Analytic macro | 4.23785 | 6.31624 | 3.547 | 1.730 |
| Schedule shift by one assignment | 3.97005 | 4.37878 | 1.579 | 1.266 |
| Schedule shift by half the assignments | 3.65582 | 4.29285 | 1.579 | 1.266 |

All 12 arms, including fixed budgets, are recorded in summary.json. The learned macro versus one-step pilot advantage is +1.67037, but versus the closest schedule-matched sham only +0.01237 (one positive root, 23 ties after averaging seeds). Schedule shams preserve the rootwise distribution of terminal depths and counts of head calls; they do not intervene on hidden state or execute a physically matched mechanistic perturbation. They reassign budgets offline. Thus the evidence primarily supports a budget-selection effect in this task. The development analytic one-step arm actually exceeds the analytic macro arm; all unfavorable results retained.

Declared cost is the root-specific cost per observed bit plus 0.5 per head call. Cached full-sequence readouts are used to simulate schedules, not measure runtime acceleration. The common initialization step is excluded from the cost. The isolated single-item CPU timings for the two models were core 29.862/30.380 microseconds and head 12.183/11.970 microseconds. The ratio is about 0.40. Repricing the already-selected schedules at measured head/core ratio times the root's loop cost yields pilot net utility macro 4.253, one-step 2.580, sham1 4.241. This sensitivity analysis does not change scheduling decisions and does not charge Python scheduling, batching or memory movement. No end-to-end speedup claim.

## Resolution and custody

The EvalMath preflight algorithm was replayed locally from the fetched source (comment-only omissions); development paired effect is macro minus sham1, normalized by maximum absolute payoff, averaged across model seeds. Sham effects are sham1 minus shamhalf for each seed. The 5% scientific floor and hypothetical 10% target are exploratory planning choices made after this pilot; they are not a prospective preregistration. Four comparisons and 64 hypothetical confirmation worlds are entered for planning only. No confirmation cohort was created or released.

Strict exit 2, REDESIGN_OR_PILOT_ONLY: mean normalized effect 0.0000253962, observed worst sham 0.005859375, insufficient independent sham worlds for 95/95 quantile calibration, unverified independence and no sealed confirmation. The apparent 7-root normal power estimate cannot authorize confirmation because the observed effect is below the scientific floor. No statistical significance or mechanistic claim.

Source was executed locally with PyTorch 2.10.0+cpu. Uploaded experiment.py blob bab46678df5fa548e0be5d3337dc433a033d5e4f exactly matches local source; SHA-256 in summary.json. The full local JSON receipt (per-root, per-seed all-arm rows) has SHA-256 dbb428446401b5e5cee5462bf1de9bba773b3cc0835393ed2cf1c5d7f66d4c25. The repository contains aggregate summary and exact preflight inputs/output, not the full original receipt.

Run:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python mechinterp/bpd/experiments/ldt12_macro_recurrence/experiment.py --epochs 12 --seeds 31 32 --out /tmp/ldt12.json

## Redesign proposal

Freeze a subsequent development-only problem generator that varies the value of additional observations *within* each problem root, with matched initial descriptors. Use an explicitly strong root-only learned budget policy, plus equal-dose schedule reassignment with several predeclared random permutations. Add latent gating tasks that require state-dependent continuation, keep the root-cost distribution balanced, separate unseen mechanisms from depth extrapolation, train more independent model seeds, and charge measured end-to-end compute. Require a development effect over the sham and scientific floors before preflight can authorize a sealed prospective study. No release of previous BPD confirmation cohorts.
