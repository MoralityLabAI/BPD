# Beholder Stage-2 Export: Prospective Prefix-Only NK-WBS Observer (`NK-SPIRAL-03`)

## Overview
[prospective_nk_wbs.py](prospective_nk_wbs.py) provides a pure-NumPy (`0` `torch`, `0` `sklearn`, `0.0 MiB` GPU VRAM), causally sealed `ProspectiveNKWBSObserver` for **pre-terminal wrong-basin anticipation** in recurrent / looped language models.

Unlike retrospective activation probes that operate on full completed trajectories or terminal LM-head logits, `ProspectiveNKWBSObserver` enforces a **hard architectural causality barrier**:
- `extract_prefix_features(H_prefix, t)` and `predict_prefix(H_prefix, t)` assert `H_prefix.shape == (N, t + 1, D)` covering strictly visits `0..t`. Future visits `t+1..V-1` and terminal LM-head verdicts are physically absent from every computation.
- Every PCA chart basis `(pca_mu, pca_U)`, regularized Mahalanobis metric `M_v`, valid/wrong basin centroid pair `(mu_valid_v, mu_wrong_v)`, linear transition `F_hat_v`, Platt calibrator, unsupervised OOD threshold `tau_ood_prefix[t]`, and selective margin abstention threshold `tau_margin_grid_*[t]` is fit strictly on independent training + calibration roots and then **frozen** (`self.frozen = True`) before prospective evaluation.
- Exact `GL(r) x R^r` affine chart invariance of the signed Mahalanobis basin log-ratio $\Lambda_v(z) = \tfrac{1}{2}(d_{M_v}(z, \mu_v^{\text{valid}})^2 - d_{M_v}(z, \mu_v^{\text{wrong}})^2)$ is verified across 30 random non-orthogonal `cond=10` affine transforms (`max_diff = 2.53e-14 <= 1e-11`), with `causality_prefix_diff = 0.0`.

## Critical OOD Deployment Rule (From `NK-SPIRAL-03` Findings)
1. **Use the minimal 1D `GL(r)`-invariant scalar `NK_WBS_1d(t)` (`prob_fail_1d`) as the OOD-safe primary witness.**
   - On `Basil-1B` unseen task families (`L1/A1/S1 -> L2/A2/S2`), adding multi-step prefix velocity features (`NK_WBS_prefix`, 5D) or prefix clock fusion (`NK_WBS_prefix_plus_ctrl`) **collapses OOD** (`AUROC 0.095-0.646`) because RMS/velocity signs invert across task-family shift. The minimal 1D scalar `NK_WBS_1d(t)` stays intact (`AUROC 0.883-0.907`, `FCR 2.78%` strictly during prefill before denoising).
   - On `Nanbeige 4.3-3B` Stage-B 44-visit held-out unseen regime (`N1-N3 -> N4`), `NK_WBS_1d` (`AUROC 0.917`, `FCR 3.65%` at pre-terminal Layer 40) also outperforms both 5D `NK_WBS_prefix` (`0.891`) and clock fusion (`0.869`).
2. **Use `NK_WBS_prefix_plus_ctrl` ONLY when the unsupervised `ood_abstain` gate (`ood_max > tau_ood_prefix[t]`) does NOT fire.**
   - In-distribution on `Nanbeige 4.3-3B` Centipede (`100` dev roots), fusing prefix witness + prefix clock/confidence boosts Pass-0 exit (`t=2`) from `0.907` to `0.935` (`FCR 6.75%`, `cov_70 -> 0.986` AUROC / `1.52%` FCR) and pre-terminal `t=4` to `0.957` (`FCR 5.25%`).
3. **Always pair with dual-gate abstention:**
   - **Gate 1 (Unsupervised chart shift):** `ood_abstain = (ood_max > tau_ood_prefix[t])` automatically flags domain/regime shift (`83.3-90.3%` abstention on unseen `Basil L2/A2/S2`, `82.8%` on unseen `nb43_44v N4`, vs `3.1-6.8%` in-distribution).
   - **Gate 2 (Cal-locked Platt margin):** `|prob_fail - 0.5| >= tau_margin_grid_1d[t]["cov_70"]` cuts pre-terminal false-convergence rate to `0.00-4.17%` while pushing kept-subset AUROC to `0.934-0.988`.

## Quick Usage
```python
import numpy as np
from prospective_nk_wbs import ProspectiveNKWBSObserver

# 1. Fit & freeze strictly on independent training and calibration roots
obs = ProspectiveNKWBSObserver(chart_rank=24).fit_and_freeze(
    H_fit, y_fail_fit, H_cal, y_fail_cal, horizons=[0, 1, 2, 3, 4]
)

# 2. Prospective prefix-only inference at pre-final horizon t (0.1-0.25 ms/traj CPU)
out = obs.predict_prefix(H_live[:, : t + 1, :], t=t)
p_fail = out["prob_fail_1d"]       # OOD-safe 1D GL(r)-invariant failure probability
is_ood = out["ood_abstain"]        # Unsupervised Mahalanobis shift flag
tau_70 = obs.tau_margin_grid_1d[t]["cov_70"]
abstain = is_ood | (np.abs(p_fail - 0.5) < tau_70)
```

## Self-Test & Contract
- Run `python beholder_export/prospective_nk_wbs.py` (verifies causality barrier and `GL(r)` invariance in `< 1 s`, pure NumPy).
- Machine-readable contract and verified operating points: [PROSPECTIVE_CONTRACT.json](PROSPECTIVE_CONTRACT.json).
