# NANBEHOLDER-QUAL-01 Verdict

- **SSL Pretraining Transfer (`10.5M` visits):** Test masked wire-32 `R²` reached **`0.4983`** (Small-3M) and **`0.9367`** (Beholder-50M); next-visit delta `R²` reached `0.8210` vs `0.8210`.
- **Within-Environment Contraction Prediction (Zero Domain-ID Confound, `100%` labels):**
  - `Small-3M Scratch` -> `Small-3M Pretrained10M`: within-env `r(Δmargin)` `+0.229` -> `+0.324` (SSL helped: `True`)
  - `Beholder-50M Scratch` -> `Beholder-50M Pretrained10M`: within-env `r(Δmargin)` `+0.138` -> `+0.298` (SSL helped: `True`)
  - `50M vs Small-3M (both SSL-pretrained)`: within-env `r(Δmargin)` `+0.298` vs `+0.324` (`50M > Small`: `False`), within-env `r(ΔH)` `+0.447` vs `+0.558`.
- **Selective Gating vs Mandatory `FLOOR_EnvID_6bit` (`39.34%`):** `Small-3M Pretrained10M` `39.62%` (dM-gate) / `39.48%` (util-gate); `Beholder-50M Pretrained10M` `39.55%` (dM-gate) / `39.55%` (util-gate).
