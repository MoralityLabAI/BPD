# Q4 low-rank and answer-order consistency pilot

Development-only experiment on the existing balanced Boolean/AGN-02 D: captures. The prior EvalMath preflight returned `REDESIGN_OR_PILOT_ONLY`: its sham tail was uncalibrated and no confirmatory power was established. No protected cohort is opened, and the earlier four Boolean development roots are already selection-exposed.

## Fixed comparison

- **Input:** all 16 previously captured training roots (8 Boolean and 8 AGN-02), with four prompt variants per root and six repeated CPU-Q4 graph sites. Fit preprocessing on those training rows only. The old eight development roots are used solely for exploratory arm selection.
- **Projection:** per-site training-only mean and scalar RMS, then eight training-only principal components or eight fixed seed-matched orthonormal random directions. Standardize each projected component using training rows only. Add the two Q8_K-reconstructed A/B logits, site and family one-hots, and bias. The residual is bounded at 0.2 and lies in the two fixed A/B output-head directions, as in the prior pilot.
- **Arms:** PCA forward, PCA forward with root-label sham, PCA with correct A/B-swap consistency, the same with root-label sham, PCA with incorrect same-letter consistency, fixed random projection forward, and the same random arm with root-label sham. Within-family root flips reuse the existing four-of-eight sham roster. All arms share initial parameters, source examples, optimization steps and finite-difference directions.
- **Objective:** full-vocabulary native-reconstructed CPU Q8_K head cross entropy plus, for the two consistency arms, `0.1 ×` symmetric conditional A/B KL between option-order versions of the *same* semantic state. Correct consistency swaps A/B probabilities; the wrong-relation control does not. Each deployed lens receives only one activation and its site/family. No gradients pass through the quantized head or model.
- **Budget:** seed 826423, 256 SPSA updates per arm, batch one matched option-order pair, epsilon 0.015, Adam-style update 0.003, checkpoint every 32 steps. This is a small engineering budget, not a power calculation.
- **Selection rule, fixed before score inspection:** among PCA forward, PCA swap and random forward, choose the arm with the largest Boolean old-development equal-root A/B accuracy minus its matched root-label-sham accuracy. Break ties by higher Boolean both-option-orders-correct, then fixed order PCA swap, PCA forward, random forward. This guarantees an engineering candidate even if all gaps are nonpositive; a nonpositive gap is not evidence of success. Retain all arms and outcomes, including wrong-relation controls.

## Fresh Boolean check

Generate eight new four-bit Boolean library classes from the same grammar, disjoint from the earlier 12 under operation renumbering and bit permutation/complement conjugations. Each root has two verifier-balanced starts and both A/B option orders: 32 prompts total. Freeze identities and exact oracle cases before the first-pass selection; do not capture or score them until selection is frozen. The earlier three-bit grammar has a different state-space size. Fresh means disjoint from the earlier local pilot library identities under the declared equivalence, not proven absent from model pretraining.

After selection, hold the chosen and its matched sham weights fixed and compare them with the unmodified same-site head and the raw final head on all eight fresh roots. Report conditional A/B accuracy, both-orders-correct, semantic option-order consistency and root-level paired differences. Use no selected-site scoring and no hyperparameter changes based on fresh outcomes. This is a small fresh development check, not a protected final test, causal effect or BF16 transfer.

Before using the frozen lens on the fresh capture, check actual delivered selected/sham residual vectors on three predetermined old training states with the CPU-native full-vocabulary Q8_K head. Require exact write-back, max logit error ≤ 1e-4, RMS ≤ 1e-5 and matching argmax. A failure holds the fresh lens evaluation; retain all receipts. The earlier STE site-gradient failure remains in force.

## Resources and custody

Keep all large data, checkpoints, captures, scratch and logs on D:. Pin the existing Q4 model, prior capture, case and source hashes. CPU-only execution uses the established VRAMorama and 8 GiB WSL cgroup guards, no swap, 3 GiB host-memory reserve, 1.5 GiB D: output reserve and 1 GiB C: system reserve. Preserve every attempted arm and failure; journal and checkpoint progress. No model-weight training or GPU allocation is part of this pilot.
