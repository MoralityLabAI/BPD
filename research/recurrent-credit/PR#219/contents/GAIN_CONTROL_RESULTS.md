# TRMP-GYM-11A–C: signed-message gain, stalled propagation, symmetry-breaking controls

Executed with PyTorch 2.10.0+cpu, Python 3.13.5, one thread. The three committed Python files have the exact Git blob hashes of the executed sources; compact root counts and raw receipt hashes are in receipt_gain_repository.json. Full per-pass data and dependencies are in the accompanying chat archive.

Run from this directory:
```sh
python gain_control.py > receipt_gain.json
python stalled.py > receipt_stalled.json
python seeded.py > receipt_seeded.json
```

## 11A: gain intervention at inference time
Use the previous GF(2) recurrent model, engineered parity-message features, base trained for eight updates on pairwise equations. Three checkpoint states: base, four normalized rank-two target-gradient repairs, four analogous source-prior repairs. Edit norm .40, source blend .50 inherited. No new training during gain interventions. Unknown-variable hidden preactivation receives an additive write in the unit readout direction, scalar amplitude gamma times the normalized sum of the six signed message features. Fixed gain; adaptive gain multiplies by absolute mean message divided by mean absolute message (clipped to 0–1), times local readout-direction tanh susceptibility. Controls: per-graph shuffle absolute adaptive write amplitudes and retain local sign; orthogonal readout direction at same local amplitude; reversed sign; first or last five rounds; mean feature only. Same-state write dose controlled, not equal trajectories. No planted assignments used to choose gain during evaluation or to apply it.

Four development roots 3800000..3800003, first four targets each, 8 gain values .1,.3,.6,1.2,2.4,4.8,9.6,19.2; choose each checkpoint/mode by maximum complete-system solves, then lower NLL and smaller gain. Adaptive shams use adaptive selected gain; not independently optimized. Smoke eval seed 3810000 excluded from fresh eval. Eight fresh roots 3820000..3820007, eight target datasets per root, 48 systems each, 26 variables, ten recurrent rounds. Independent integer elimination establishes uniqueness. All predicted complete assignments checked against original equations. 2048 tuning and 1792 evaluation runs; 28 evaluated policy/checkpoint combinations.

| Policy | Base | Target repair | Source repair |
|---|---:|---:|---:|
| Clean | .20% | 15.53% | 29.07% |
| Fixed gain | 33.04% | 25.98% | 33.14% |
| Adaptive gain | 30.31% | 23.21% | 31.84% |
| Adaptive shuffled dose | 11.78% | 17.06% | 24.41% |
| Orthogonal write | .39% | 14.39% | 28.81% |
| Reversed write | 0% | 0% | 17.81% |
| Early | 20.44% | 25.26% | 33.11% |
| Late | 17.97% | 21.00% | 31.18% |
| Mean only | 30.18% | 24.38% | 32.13% |

Selected fixed gain base/target/source = 2.4/2.4/1.2; adaptive = 4.8/2.4/1.2. Base fixed gain beats clean on 8/8 roots. Base fixed saturation (fraction hidden coordinates with abs(h)>.95) .094%, 6.56%, 38.32% at passes 1,5,10; adaptive .26%,20.11%,46.69%; fixed mean signed message times truth .0214,.1946,.4564 vs clean .0214,.0372,.0481. Same-state true-margin increment from fixed gain .0497,.2754,.3616. Adaptive underperforms fixed and saturates more at selected base gains; no equal-gain inference of harmful feedback. Finite difference diagnostic checks local derivative of logit w.r.t. signed readout gain at a fixed preactivation, not derivative through the whole rollout. All 192 clean forward parity comparisons bit-exact, all derivative assertions passed at absolute tolerance 3e-4 and relative .004 (max abs error .0003136); 1920 adaptive-shuffle batch/pass dose checks passed relative tolerance .001*(1+sum squared dose), max absolute squared-dose discrepancy .00390625. These are dependent numerical checks, not independent statistical units.

Direct parameter-free signed-message recurrence z_next=gamma*mean message, chosen gamma=19.2 at upper tuning boundary, yields 94.43% whole-system solves (no extra target training). Exact monotone unit propagation (assign only from fully resolved other variables; abstain on unresolved) solves 2831/3072 (92.15%) at cap ten rounds, 3072/3072 at closure (max 16 rounds on evaluated batches). Forward-loop timing ms/batch: base fixed 4.650, direct 1.795, propagation cap 10 1.775, closure 2.155. Thus the supplied parity algebra and peelable family render the original benchmark weak as a general learned-reasoning test. Direct solver not trained; tuned scalar still uses development labels. Exact elimination also provides a structural ceiling.

## 11B: zero-peeling-frontier systems
Fresh roots 3830000..3830007, four target streams/root, 48 systems per test batch, 26 variables, 52 ternary equations each, each with at most one of two known anchors. Random planted bits, reject rank-deficient systems by independent GF(2) elimination. All accepted systems uniquely solvable; 3072 total accepted target training/test systems from 3280 attempts. All 32 test batches fail peeling from anchors alone; direct zero-initialized beliefs stay exactly zero every pass. Repair uses independent 18-variable stalled-family training batches; source prior still from pairwise source. All gains inherited from 11A without retuning. Eight roots, 192 systems/root, 320 evaluated target/checkpoint policies.

| Policy | Exact solves |
|---|---:|
| Base clean | .07% |
| Zero-initialized direct | 0% |
| Unit propagation | 0% |
| Base fixed gain | 28.84% |
| Base adaptive gain | 27.28% |
| Target clean | .20% |
| Target fixed gain | 26.82% |
| Target adaptive | 22.27% |
| Source clean | 20.38% |
| Source fixed | 24.48% |
| Source adaptive | 23.50% |

The uninitialized direct rule has a zero-belief invariant because all messages multiply at least one other unknown belief; the network's learned hidden dynamics and unsigned features can introduce symmetry-breaking beliefs. Gain improves the undertrained model in this family, but the zero-start control is insufficient.

## 11C: symmetry-breaking and restarts
Three distinct development roots 3840000..3840002. Tune four parameter-free direct policies (constant initial unknown logits, random Rademacher logits, four Rademacher restarts, anchor-sign initialization), gain {2.4,4.8,9.6,19.2}, amplitude {.05,.2,1}; 576 tuning runs. Select by exact solves, then NLL then gain/amplitude. Test eight fresh roots 3850000..3850007, four independent batches/root, 48 stalled graphs/batch. Neural comparator is base model with prior frozen gains, no target edits. Direct solver selects the highest count of satisfied original equations among restart final candidates, ties first. No planted labels used for selection; exact verification checks every constraint. Four restarts use 40 message passes total, others 10. 224 evaluated batch-policy runs.

| Policy | Exact solves | Loop CPU ms/batch |
|---|---:|---:|
| Neural clean | 0% | 5.029 |
| Neural fixed | 22.01% | 4.811 |
| Neural adaptive | 24.41% | 4.754 |
| Constant direct | 23.57% | 1.181 |
| Single random direct | 26.43% | 1.079 |
| Anchor direct | 23.89% | 1.037 |
| Four random restarts | 68.23% | 4.133 |

All direct policies select gain 4.8, amplitude .05 except constant .20. Four restarts solve 1048/1536, beat both neural gain arms on all eight roots; single random beats fixed on five roots (one tie), adaptive on five (one tie). Restart selection compares constraints, never truth labels. Similar observed forward-loop CPU cost to neural gains, not a controlled equal-time run. Direct scalar recurrence uses the engineered factor algebra; general solving or statistical dominance not established.

## Disposition
24 fresh evaluation roots and 7 tuning roots, 2336 main evaluated batch-policy runs plus 160 propagation batch runs, 2624 tuning trials. Total completed main process CPU 60.807s excluding smoke; peak 344404 KiB. Timings single-run CPU loop measures; omit common base/data preparation, evaluation, tuning and diagnostic replays. In 11C direct timing starts after degree preparation, neural timing includes preparation and generic diagnostic setup; timing boundary favors direct. The full archive preserves all traces, checks and timings. No native BPDTrainer/TRMP experiment. Nested target graphs and pass checks are correlated; repeated exploratory selection, no calibrated sham-tail/power gate. Reserved seeds 610000..610063 and ARG-03-N untouched. REDESIGN_OR_PILOT_ONLY.

Next experiment: replace the neural gain controller with a verifier-guided restart controller. Compare against uniform restart schedules and a scalar recurrence under identical measured CPU budgets and shared candidate-count caps, with held-out graph density, arity and system size. Include actual Gaussian elimination as exact baseline; challenge with noisy/contradictory constraints only with explicit MAX-XOR/UNSAT verification. Test whether learned scheduling predicts when a partial assignment is trapped, adds independent hypotheses, or improves exact certificates beyond cheap random initialization. Preserve negative results and avoid native BPD attribution until tested.
