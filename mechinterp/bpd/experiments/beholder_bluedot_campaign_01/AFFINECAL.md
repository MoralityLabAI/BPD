# Per-visit affine calibrator variant (Nanbeige GPU)

Z-score per-visit affine calibration before SSE: raw SSE acc .6471 AUROC .8579 vs affine .5882/.8395 -> calibrator did NOT help on nb43 last-visit; negative preserved alongside visit-onehot head negative. Pass-specific BAE-05-style calibrator remains untested on raw activations (banked codes only).
