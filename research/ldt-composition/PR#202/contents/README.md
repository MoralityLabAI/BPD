# LDT-COMP-14: learned transition state and compiled macro planning

CPU synthetic development only. No paid model calls, native BPD causal intervention, or sealed confirmation.

Three architectures share exact conditional-outcome and macro-value labels: 11,864-parameter raw GRU, 11,864-parameter auxiliary-supervised GRU, 4,998-parameter learned automaton with neural value head. The automaton assumes a binary state for each of two sequential phases, receives operation codes and observed bits, and learns all 16 transition entries from training prefix labels. All four independent initializations across the two panels recovered the full discrete table. Input contains phase, cost, operation sequence, and time metadata, but no oracle accumulated state. This is supervised transition-model learning, not unsupervised discovery of the state-space topology.

Original run: 128 training, 32 development, and 64 roots per deeper panel, seeds 61/62, 12 epochs. Four training, two development and one depth gate became mixed through constant-gate repair, weakening grammar separation. Clean rerun: distinct roots, seeds 71/72, same counts and epoch budget; explicitly filters all mixed gates from train/dev/depth while requiring mixed gates in grammar. Keep both runs; all panels are development-only and the rerun responds to an audit. Within a run, model seeds share roots. The raw state head is untrained; its apparent accuracy is not a calibrated probe.

The learned neural scheduling head loses to the exact fixed-depth oracle on both deeper panels in both runs despite perfect automaton state reconstruction. Root-only oracle chooses a single observation depth per world. Offline shams preserve terminal depths and head-call counts under permutation. Primary arms use an exact terminal readout; secondary arms use the learned terminal head. All arms charge observed-bit costs and half a utility unit per head call.

Planner compiles the learned transition table into a four-state finite-horizon Bellman recursion using exact dyadic integer arithmetic. Equality of the 16 entries plus induction establishes exact state reconstruction on all finite sequences of the same operations and phase contract. Given the declared fair-bit law and payoff, the quotient preserves conditional means and optimal continuation values. Planner does not enumerate latent assignments during compilation; exhaustive prefix-tree comparisons and rollouts are verification only. 3,904,192 prefix-state comparisons in original and 3,504,960 in strict rerun agree exactly, including conditional means and values (count once per prefix-state pair per seed). Maximum state-slot compression 546.12x is a state-count ratio, not memory or runtime acceleration.

Clean results: depth oracle 19.967285, best fixed 16.6796875, learned automaton scheduling 14.618347; mixed grammar oracle 18.375, best fixed 15.51953125, learned automaton scheduling 12.181885. Compiled planner matches oracle. Learned head loses on both pilot panels; learned terminal readout loses further. Actual serial compiled adaptive rollout 0.522 us vs fixed 0.380 us, one-time compilation 134.5 vs 53.1 us per root. Timings depend on host and sampled roots. Sampling, input generation, full-prefix oracle, model loading, and training are outside timing window; no transformer performance claim.

Archived LDT13 preflight algorithm replay on learned-head comparisons, with 5% minimum effect, 10% target, four comparisons, hypothetical 128 confirmation worlds and conservative flags (unsealed, independence not certified), returns REDESIGN_OR_PILOT_ONLY on all six panels. Exact planner is a theorem/finite calculation on specified mechanisms, not a new neural mechanistic claim.

## Replay

Python, NumPy and CPU PyTorch. From this directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py --epochs 12 --out run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python planner.py --run run
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python strict_replay.py --out strict
```

Strict replay generates fresh filtered roots, writes split audit, retrains and runs planner within the same process so correct root registry is used. Run EvalMath's skills/evalmath-mechinterp-power/scripts/preflight.py --pilot RUN/preflight-PANEL.json --out RUN/preflight-PANEL-result.json --strict for each panel. Local archived preflight implementation is not byte-identical to current upstream; local resolution runs exit 2. summary.json records key results and hashes of full receipts; full per-root receipts, logs, checkpoints and preflight inputs are available in the separate reproducibility bundle. All three source files' Git blobs were checked against local executed files.
