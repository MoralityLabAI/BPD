# CENTIPEDE-BLC-BAE-01 — Trajectory-Space Interpretability Model for Nanbeige 4.3

Independent learned-observer research track in `BPD` (`advisory_only = true`, `base_weight_updates = 0`, `paid_compute_usd = 0.0`, `new_architecture_training = false`).

## Scope & Frozen Pins

- **Target Model:** Frozen `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`P_0 R_22^2 C_0 + InterLoopRMSNorm`, `22` physical blocks × `2` passes = `44` visits, `D = 3072`, `rope_theta = 120,000,000`, `skip_loop_final_norm = false`, BF16, zero `_cos_cached`).
- **Six Read-Only Codas:** Attached after physical blocks **7, 14, and 22** on both passes (`layers[6]`, `layers[13]`, `layers[21]` + inter-loop/final `model.norm`), with explicit visit IDs `v ∈ {0..5}` and readout-blind calibration around `InterLoopRMSNorm` (`p0_B22_pre → p0_B22_norm → p1_B07`).
- **Matched-Budget Visit-Specific Projections (`3,072 → 128`):** Compares independent per-visit coda heads (`centipede_independent`) vs causal chained coda heads (`centipede_chained_causal`) vs bidirectional chained coda heads (`centipede_chained_bidir`) at matched head parameter count (`< 0.2%` diff), alongside `pca_per_visit`, `linear_probe_per_visit`, `sae_per_visit`, `bae_per_visit`, `bae_coupled_512B`, `centipede_uncalibrated`, `terminal_only_probe`, `output_conf_baseline`, `ctrl_shuffled_visit`, and `ctrl_shuffled_label`.
- **BLC Stagecraft Data & External Oracle:** Fresh root-disjoint Maritime Signal Registry Stagecraft worlds (`[1200001..1201800]`, zero overlap with all `15` protected sealed reserves) with exact forward state transitions, backward symbolic obligations `(O1, O2, O3)`, and 4-way quads (`orig`, `flip`, `rewrite`, `flip_rewrite`). Candidate prose rewrites and critiques from the free Inky text API (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) are qualified strictly by the deterministic external symbolic oracle (`api_text_gives_activations = false`).
- **BLC Transition Supervision (`centipede.verified_transition.v1`):** Labels `{RESOLUTION, PRESERVATION, REGRESSION, UNKNOWN}` strictly from externally verified intermediate readouts + backward symbolic obligations, never attributing terminal correctness to an unobserved intermediate state.
- **Separate Inky NDIF Transfer Contract:** Extracts `6` matched recurrent visits (`3` passes × `[B1=L11, B2=L17]`, `D = 2304`, exact `final_logit_softcapping = 30.0` parity = `0.0`) on the exact same Stagecraft worlds via remote NDIF (`nnsight`, already-authorized quota, `0 MiB` local GPU), trains model-specific `2,304 → 128` input projections into the **100% frozen** Nanbeige shared semantic head, and evaluates with **zero confirmation refit**.
- **References:**
  - [BAE-05 Nanbeige4.2](https://github.com/MoralityLabAI/BPD/blob/28701db7c2bce37c0327fed25c236ce22366d0be/mechinterp/bpd/experiments/bae05_nanbeige/VERDICT.md)
  - [BAE-04 Inky (PR #450)](https://github.com/MoralityLabAI/BPD/pull/450)
  - [NK-GDL-01](https://github.com/MoralityLabAI/BPD/tree/f39f184cbb54cb77f74df74ab194dffe2a032f67/research/nk-gdl-01)
  - [Theta (arXiv:2612.25075)](https://arxiv.org/abs/2612.25075)
  - [MAM-02 (EvalMath)](https://github.com/MoralityLabAI/EvalMath/blob/dc5a0d28b731c2d25cfff02d5b08ec0062767577/docs/multivariate_assurance_maxima.md)

## Reproducible CPU-First Commands

```bash
# 1. CPU-only dry-run harness, preregistration lock & full unit tests (0 MiB GPU)
CUDA_VISIBLE_DEVICES="" python mechinterp/bpd/experiments/centipede_blc_bae_01/run_cpu_harness.py
CUDA_VISIBLE_DEVICES="" pytest mechinterp/bpd/experiments/centipede_blc_bae_01/test_centipede_blc_bae_01.py -v

# 2. Bounded VRAMorama BF16 extraction on frozen Nanbeige4.3-3B @ 1839e48b
vramorama run --vram 10500M --owner centipede-nb43-pilot --max-commit 92 --after-quiet 5 --guard-power 60 --restart 3 -- \
  python -u mechinterp/bpd/experiments/centipede_blc_bae_01/extract_nanbeige43_vramorama.py \
  --model-dir <NANBEIGE43_1839E48B_DIR> --cohort pilot --out-dir <CACHE_DIR>/nb43 --batch-size 4 --vram-cap-gb 10.5 --extract-explicit-o1-o2

# 3. Separate Inky NDIF extraction contract (0 MiB local GPU, already-authorized NDIF quota)
python -u mechinterp/bpd/experiments/centipede_blc_bae_01/extract_inky_ndif_contract.py \
  --out-dir <CACHE_DIR>/inky_ndif --cohort full --n-train-roots 64 --n-dev-roots 32 --n-confirm-roots 48 --extract-confirm

# 4. CPU-only observer training, root-level CIs, EvalMath preflight, MAM-02 frontier & Inky transfer
CUDA_VISIBLE_DEVICES="" python mechinterp/bpd/experiments/centipede_blc_bae_01/run_centipede_analysis.py \
  --cache-dir <CACHE_DIR>/nb43 --mode full --inky-cache-dir <CACHE_DIR>/inky_ndif \
  --out-receipt mechinterp/bpd/experiments/centipede_blc_bae_01/receipts/analysis_full.json --include-confirm

# 5. Rebuild VERDICT.md & SHA256SUMS.txt
python mechinterp/bpd/experiments/centipede_blc_bae_01/build_verdict_report.py
```

See [VERDICT.md](VERDICT.md) for verified results, root-level CIs, latency/bytes ledger, and MAM-02 frontiers.
