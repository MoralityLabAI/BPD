# CV-05: fit disagreement and root/seed allocation

Development-only procedural CPU evaluation. Primary policy defaults to fresh roots after the original CV-02 toy signal gate; secondary rules choose seeds when within-split centered loss disagreement >=0.3 or signed direction disagreement >=0.1. Direction disagreement is mean (1-cosine)/2 across matched fit seeds, with physically signed pulse vectors in the same coordinate system. The loss diagnostic centers split-wide mean shifts before computing half-difference squared energy / (half-difference + mean squared energy). Neither diagnostic uses extension or reference scores to decide. Calibration searched 13 thresholds on 128 archived CV-03/04 panels, with 117 gate passes. No candidate passed the frozen guard. Full development records were frozen before fresh scoring; their hashes are in frozen_cv05.json. All three candidate extension schedules retain the 140 declared work unit budget; measured time differs. The comparators stop on the same gate failures. All counterfactual arms are replayed offline.

## Replay under Linux/WSL

Use Python 3.11+, NumPy, and the pinned EvalMath modules from f59c001152e37aad5e09095cc0a340b0089f53f1, copied to spiral_ln/ in this folder. The standalone ZIP contains them. The prior CV-03/04 raw files are needed only to regenerate the full frozen manifest. The exact manifest is committed.

```
python -m unittest -v test_gym test_cv05
# Optional, if the old raw receipts are available:
python cv05.py freeze --cv03 /path/to/cv03.json --cv04 /path/to/cv04.json --out frozen_replay.json
cmp frozen_replay.json frozen_cv05.json
mkdir -p output
for r in standard fit_stress initialization_only updates_only; do
  python cv05.py run --frozen frozen_cv05.json --regime "$r" --out "output/$r.json"
done
python summarize_cv05.py
```

Runtime uses the inherited 2 GiB address-space cap, no GPU, single BLAS thread, 25-second per-arm alarm, no children. Batched reference scoring preserves equal-root weights since every root has eight views; scalar/batched parity and one full old-panel parity tested exactly. The four runs use disjoint seed namespaces, 48/64/24/24 panels, 512 reference roots each. CPU totals sum separate regime processes. The full raw receipts and CSV are in the archive; source hashes and compact summary in git. Raw hashes include machine-dependent timings.

## Findings

160 panels, 134 gate passes, 4,800 paired fits, 44,800 root-fit rows, 2,457,600 paired reference-root scores. 52.19 CPU seconds summed across the four runs; 131,984 KiB max peak RSS. Nine local tests passed. All raw summary, policy, feature, source hash, sealed-ID, manifest and equal-dose checks passed. Equal-regime mean MSE reduction vs pilot: fresh roots 24.25%, raw CV-02 8.82%, extra seeds 12.44%, extra splits 14.04%, loss override 20.80%, direction override 24.75%. Direction advantage is only 0.51 percentage points; stratified paired bootstrap 95% interval for direction minus fresh normalized MSE spans -6.00 to +4.10 percentage points. No override promotion. The 64 new bundled-stress panels reverse the previous small stress pilot's seed advantage. The diagnostic identifies directional instability, but predictive AUC for which policy wins is 0.463 in bundled stress. Factorial regimes isolate initialization and update-count effects. Initialization-only leaves the fitted direction stable after eight updates. One-update-only has an uncertain 8.63% MSE reduction with direction vs 0.88% with roots.

The signal floor is illustrative, not full EvalMath evidence preflight. This is not a native TRM, a matched wall-time study or a confirmation test. Confidence intervals are descriptive, unadjusted; the equal-regime weighting is a chosen summary, not a real-world mixture. More toy threshold tuning is not justified by the result. Next test: native TRM development activations with independently audited hook delivery and measured root/fit costs, then a separately frozen policy comparison on fresh roots.
