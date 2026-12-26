# Astra Conformal-Distortion Prediction & C-BAE Integration Contract (`BAE-05-NANBEIGE`)

Per WP1 protocol:

> *"Integrate Astra's conformal-distortion prediction before opening the prospective Nanbeige test. Until it is frozen, prepare the harness only."*
> *"Add C-BAE as a separately preregistered experimental arm if Astra's derivation qualifies."*

## 1. Required Lock Schema (`receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json`)

To unlock `--live-prospective` in `nanbeige_bf16_harness.py`, populate `receipts/ASTRA_CONFORMAL_PREDICTION_SLOT.json` with Astra's frozen artifact metadata BEFORE touching any prospective Nanbeige activations:

```json
{
  "schema": "bae05-astra-conformal-prediction-slot-v1",
  "status": "FROZEN_AND_VERIFIED",
  "prospective_nanbeige_authorized": true,
  "locked_before_nanbeige_prospective_run": true,
  "source_commit_or_uri": "<commit SHA or canonical URI of Astra's frozen prediction>",
  "prediction_sha256": "<64-hex SHA-256 of Astra's frozen prediction document>",
  "astra_conformal_distortion_prediction": {
    "predicted_nanbeige_conformal_regime": "<declared regime label>",
    "predicted_jacobian_conformal_log_std_interval": [0.0, 0.0],
    "predicted_rotation_vs_anisotropy_profile": "<declared separation prediction>",
    "predicted_fixed_byte_recon_winner": "<observer arm>",
    "predicted_counterfactual_swap_winner": "<observer arm>",
    "quantitative_falsification_criterion": "<explicit numerical pass/fail bound>"
  },
  "c_bae_experimental_arm_qualification": {
    "derivation_provided": false,
    "derivation_qualified": false,
    "c_bae_arm_enabled": false,
    "qualification_notes": "Set all three booleans true ONLY after C-BAE derivation passes math + unit-test audit."
  }
}
```

## 2. Conformal Distortion Metric Definitions Implemented in `geometry_and_conformal.py`

For any transition Jacobian $J \in \mathbb{R}^{r \times r}$ factored by polar decomposition $J = Q S$ ($Q = U V^\top \in O(r)$, singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$):

- **Rotation (pure $Q$, strictly distinct from anisotropy):**
  - Procrustes distance $\|Q - I_r\|_F / \sqrt{r} \in [0, 2]$
  - Mean & max eigenangle of $Q$ in degrees $\in [0^\circ, 180^\circ]$
- **Isotropic scale (pure $c > 0$):**
  - $s_{\mathrm{iso}} = \exp(\frac{1}{r}\sum_i \log \sigma_i)$
- **Conformal distortion / anisotropy (strictly invariant to $J \mapsto c \, U J V^\top$ for all $c > 0$ and $U, V \in O(r)$):**
  - Log-spectral distortion $\mathcal{D}_{\mathrm{conf}} = \mathrm{std}(\log \sigma) \ge 0$ (`0` iff conformal)
  - Full & trimmed condition dilatation $K_{\mathrm{cond}} = \sigma_1/\sigma_r$, $K_{90/10} = \sigma_{10\%}/\sigma_{90\%}$
  - Arithmetic-to-geometric squared ratio $C_{\mathrm{AG}} = (\frac{1}{r}\sum \sigma_i^2) / (\prod \sigma_i^2)^{1/r} \ge 1$
  - Spectral-entropy rank ratio $\mathrm{eRank}(J)/r \in (0, 1]$ (`1` iff conformal)
- **Inter-loop `NanbeigeRMSNorm` Jacobian (`v=21` boundary):** explicitly isolated via `rmsnorm_jacobian_conformal(h, w)` so rank-1 radial projection and diagonal weight anisotropy are never confounded with transformer-block dynamics.

## 3. Qualification Rule for `C-BAE` Experimental Arm

`ConformalBAEExperimental` in `codecs_and_observers.py` raises `RuntimeError` unless `astra_qualified=True` (which `validate_astra_prediction_gate()` only grants when `derivation_provided`, `derivation_qualified`, and `c_bae_arm_enabled` are all `true` inside the frozen lock file). It is always scored as a separately preregistered experimental arm alongside the core WP3 tournament at matched `256/512 B` wire budgets and matched parameter/FLOP budgets.
