# BAE-02 Protocol — 3050 Cross-Architecture Observer Tournament

**Protocol Version:** `bae02.qwen_observer_tournament.v1`  
**Status:** **`CPU_QUALIFIED / FULL_TOURNAMENT_BLOCKED_ON_CHECKPOINTS_AND_LEASE`**

## 1. Pinned References & Discrepancy Log

| Pin | Commit / Reference | Notes |
| :--- | :--- | :--- |
| Stock `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` | Full multimodal safetensor `1,746,942,600` B, SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| `DataGoblin` Gimme receipts | `af53fb3ff549e753a115a687f8c36dee51268d66` | `BANKED_COST_BASELINE.json`, `PARENT_VERIFICATION_RECEIPT.json`, `SHARED_ROOT_ISOCOST_RECEIPT.json`, `NPU_EVAL_REPORT.md`, `REPORT.md`, `r2_master_summary.json` |
| `SAE` objective | *Scaling Monosemanticity* (Transformer Circuits, 2024) | ReLU SAE with decoder-norm-weighted $L_1$: $\mathcal{L} = \|\mathbf{x}-\hat{\mathbf{x}}\|_2^2 + \lambda \sum_i |f_i(\mathbf{x})|\|\mathbf{W}_{\mathrm{dec},i}\|_2$ (no unit-norm decoder constraint) |
| `POSITRON-01` | `889e4cb63f0bf2c4e7b4dcf7e986e7730e6a453b` | `SAE`/`BAE`/bidirectional adjoint controls & Lean 4 foundations |
| `POSITRON-02` (PR #446) | **`be90b2fb10050a9a1693ae4078c79274c176976d`** | Brief cited `...c36dee51268d66` (HTTP 404); live PR #446 HEAD verified via GitHub API |
| `BLC-23` | `3fea310d01490f039dc803e709331f0e533ef703` | Semantic grounding validator + cohort exclusion anchor (git blob SHA-256 `3e54b2a7...`) |
| `BLC-24` | `b7d6575c9ca51e274801e99a639528968342cb45` | `[Sk]` sentence-ID strict evidence binding + rewrite robustness |
| `NietzscheKey` atlas | `d48c5360d06aa4918cc0512cb1929973fbf70de4` | `RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`, `UNKNOWN` |
| `LSA-02` typed calculus | `47c7b70d253388e5331cae42bef77bf92ffc7e34` | Typed resource vector & schedule-word equivalence boundaries |
| `EvalMath` MAM-02 (PR #149) | `dc5a0d28b731c2d25cfff02d5b08ec0062767577` | Non-compensatory 3D simultaneous paired bootstrap frontier |
| `evalmath_preflight.py` | Blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` | Copied verbatim, unmodified, verified in `generate_manifest.py` and tests |

## 2. Exact Checkpoint Custody & Hash Gate (Zero Substitution Policy)

| Arm Key | LSA Schedule (`Visits`) | Fingerprint (SHA-256) | Exact Bytes | Required SHA-256 | Origin Export Artifact |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `stock_qwen08b` | `P4 A4 B4 M4 C8` (`24v`) | `ff1fe12c...6f1a62` | `1,746,942,600` | `04b1c301...fe4696` | Public HF `Qwen/Qwen3.5-0.8B@2fc06364` |
| `30m_q1_ord` | `P4 A4^4 B4^2 M4^2 C8` (`44v`) | `3df0c8f8...df042b` | `1,504,827,520` | `00f03ac8...bd7f3d` | `gdrive://MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q1_ord_step610/` |
| `30m_q2_ord` | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`) | `2d5b9a5c...2b3029` | `1,504,827,520` | `947c2e5b...3c3180` | `gdrive://MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q2_ord_step610/` |

Explicitly blocked nearby checkpoints (never substituted):
- `Qwen3.5-0.8B-Base-HF` (`1,746,942,600` B, SHA-256 `c2b1e5a1...`) — different weights from pinned `04b1c301...`.
- `100M_Q1_ord` (`8883a29d...`) and `100M_Q2_ord` (`26cdcd9f...`) — Stage-2 60M checkpoints (+15% specialist lane), distinct from the primary 30M matched pair.

## 3. Probe Alignment Across Architectures

- **`30m_q1_ord` (`44v`):** primary role-matched probes `[19, 27, 31, 35]` → physical layers `(7, 11, 15, 15)` (`A4_exit4, B4_exit2, M4_exit1, M4_exit2`).
- **`30m_q2_ord` (`44v`):** primary role-matched probes `[11, 15, 19, 35]` → physical layers `(7, 11, 15, 15)` (`A4_c1_exit2, B4_exit1, M4_exit1, M4_exit2`). Secondary `visit_matched` ablation `[19, 27, 31, 35]` recorded in fixture metadata.
- **`stock_qwen08b` (`24v`, adjacent layers):** `[12, 13, 14, 15]` (`M4`, 3 linear + 1 full). Secondary terminal window `[20, 21, 22, 23]` reserved for optional sensitivity check.

## 4. Matched Parameter Budget Formula (`k_bae = 3r`, `k_pos = 2r`)

For probe sequence length $V=4$ and state dimension $D$ ($DV = 4D$):
- **`BAE_transition_obs` / `CTRL_static_only` / `CTRL_shuffled_visit`:** $2 \cdot DV \cdot 3r + 3r + DV$
- **`POSITRON_bidir_obs`** (shared encoder + $H$ decoder + bias-free $\Lambda$ costate decoder): $DV \cdot 2r + 2r + 2r \cdot DV + DV + 2r \cdot DV$
- **`SAE_static_recon`** ($M \approx \mathrm{round}((P_{\mathrm{BAE}} - D)/(2D+1))$): $2DM + M + D$

Realized budgets:
- **`D=24, r=8` (CPU qualification):** `SAE=4,728`, `BAE=4,728`, `POSITRON=4,720`, `CTRL_static_only=4,728`, `CTRL_shuffled_visit=4,728` (`max_relative_param_delta = 0.001692`, **`0.17%`**).
- **`D=1024, r=16` (Full Qwen3.5-0.8B tournament):** `SAE=396,481` (`M=193`), `BAE=397,360` (`k=48`), `POSITRON=397,344` (`k=32`), `max_relative_param_delta = 0.00221` (**`0.22%`**).

## 5. Dataset Custody & Zero-Overlap Policy

Fresh independent benign Stagecraft counterfactual quads (`BLC-21/23` 4-play contract with `BLC-24` `[Sk]` sentence-ID binding and new maritime/observatory vocabulary):
- `bae02_obs_train`: seeds `910001..910096` (`96` quads = `384` plays; balanced `24` each across `B1`–`B4`).
- `bae02_obs_dev`: seeds `920001..920064` (`64` quads = `256` plays; balanced `16` each across `B1`–`B4`).
- `bae02_eval_holdout_manifest`: seeds `930001..930064` (`64` quads; **digest-only sealed, `opened=false, evaluated=false`**).

Excluded and strictly untouched:
- Gimme `train_sft` (`50001–54096`), `dev_eval` (`61001–61096`), `heldout_lineage` (`62001–62096`), `confirm_sealed` (`64001–64128`), EBR-01 `shared_48`/`shared_16` (`81001–81999`).
- `BLC-23` non-sealed cohort (`3fea310d`, `20` roots) and `BLC-24` cohort (`b7d6575c`, `20` roots).
- All five BPD sealed reserves (`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`) — `0` reads, `0` touches.

## 6. Non-Compensatory Scoring & Confound-Tagged Interaction Reporting

1. **Four scored axes (no scalar composite):** Reconstruction ($R^2$), independently grounded semantic fidelity (`BLC-23/24` + `NietzscheKey` + `M_SNR`), causal perturbation fidelity ($F_\Delta$ + SAE dissociation gap `recon - causal`), and directly measured hardware cost (ms/root, trainable params, realized `code_bytes`/`mean_l0`, peak VRAM MiB).
2. **Hard floors on observable support (`B1`–`B3` / `g_obs >= tau_gram`):** `sem_val >= 0.70`, `causal_f_delta >= 0.70`, `eval_cost_ms_per_root <= 150.0`. `CTRL_exact_adjoint_symbolic` is excluded as `SYMBOLIC_UPPER_BOUND_EXCLUDED`.
3. **Factorial interaction reporting (`N_roots` paired bootstrap 95% CIs + exact sign test + Holm-Bonferroni):**
   $$\Delta_{\mathrm{interact}}(M_1 - M_2;\, A_1 - A_0) = \bigl(Y(A_1, M_1) - Y(A_1, M_2)\bigr) - \bigl(Y(A_0, M_1) - Y(A_0, M_2)\bigr)$$
   - `30m_q2_ord - 30m_q1_ord`: `UNCONFOUNDED_MATCHED_30M_POST_TRAINING`.
   - `30m_q1_ord - stock_qwen08b`, `30m_q2_ord - stock_qwen08b`: `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING`.
4. **Stop / `HOLD` conditions:** Missing pinned checkpoint hash, unauthorized GPU lease, failed calibration parity, `base_weight_updates != 0`, `M_SNR <= 0`, `evalmath_preflight.py` (`bc45006d...`) returning `BLOCKED`, or cheap control dominance triggers immediate claim-local `HOLD` without relaxing floors.
