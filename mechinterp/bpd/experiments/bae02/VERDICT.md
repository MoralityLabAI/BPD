# BAE-02 Verdict: CPU Qualification & Stock-Qwen Pilot Complete / Full Tournament Blocked on Checkpoints & Exclusive Lease

**Branch:** `research/bae02-qwen-observer-tournament`  
**Verdict:** **`CPU_QUALIFICATION_AND_STOCK_PILOT_PASSED / HOLD_AWAITING_Q1_Q2_RECOVERY_AND_EXCLUSIVE_GPU_LEASE`**  
(`full_tournament_executed = false`, `confirmation_authorized = false`, `base_weight_updates = 0`, `production_safety_claim = false`)

---

## 1. Exact Checkpoint Custody & Hash Gate (`1 / 3` Arms Verified Local)

| Arm Key | Required Bytes | Required SHA-256 | Schedule / Visits / Fingerprint | Local Status | Traced Origin Export Artifact |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **`stock_qwen08b`** | `1,746,942,600` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | `P4 A4 B4 M4 C8` (`24v`, `ff1fe12c...`) | **`VERIFIED_EXACT_SHA256`** | `hf:Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` |
| **`30m_q1_ord`** *(banked cost baseline)* | `1,504,827,520` | `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` | `P4 A4^4 B4^2 M4^2 C8` (`44v`, `3df0c8f8...`) | **`MISSING_FILE` (BLOCKED)** | `gdrive://MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q1_ord_step610/` |
| **`30m_q2_ord`** *(matched nested arm)* | `1,504,827,520` | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`, `2d5b9a5c...`) | **`MISSING_FILE` (BLOCKED)** | `gdrive://MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q2_ord_step610/` |

**Ancestry Traced from `MoralityLabAI/DataGoblin@af53fb3f`:**
- **Round 1 (`QWEN-GIMME-01`, `10M`):** Ran on `NVIDIA A100-SXM4-80GB` (`cuda`, `adamw_bf16_kahan`, `xla_delta_rule=True`, seed `20261223`, `21,554.26 s`), retaining default Drive output folder `gdrive://MyDrive/qwen_gimme_01_tpu_artifacts/checkpoints/{Q0,Q1,Q2}_step305/` (`Q1` parent `d75bcd8d...`, `Q2` parent `0a784e21...`).
- **Round 2 (`QWEN-GIMME-02`, `10M -> 30M -> 100M`):** Ran on the same held 24h Colab A100 allocation (`2.388 h`), banking `30M/Q1_ord_step610` (`00f03ac8...`) and `30M/Q2_ord_step610` (`947c2e5b...`) to `gdrive://MyDrive/qwen_gimme_02_artifacts/`. Both share identical `610` steps, `29,988,864` cumulative positions, `19,988,480` stage-1 forward positions, `6,267,303` supervised tokens, `320` tied tensors, and `24` physical blocks.
- **Recovery Search Performed:** Checked all local volumes (`C:`, `D:`, `E:`), Google Drive Desktop (`DriveFS` absent), `rclone`/`gsutil` (absent), HF tokens (absent), public HF model/dataset APIs (`AlephFunk/qwen-gimme-01-data-v1` is public; `qwen-gimme-02-data-v1`, `qwen-gimme-01`, `qwen-gimme-02` return HTTP `401`), and `DataGoblin` GitHub releases (`0`). Nearby non-matching checkpoints explicitly rejected (`Qwen3.5-0.8B-Base-HF` `c2b1e5a1...`, `100M_Q1_ord` `8883a29d...`, `100M_Q2_ord` `26cdcd9f...`).
- **Pin Discrepancy Logged:** Brief cited `POSITRON-02` commit `be90b2fb10050a9a1693ae4078c36dee51268d66` (HTTP 404); live PR `#446` HEAD verified via GitHub API is `be90b2fb10050a9a1693ae4078c79274c176976d`.

---

## 2. Dataset Custody & Fresh Disjointness Witness

- Generated fresh `BLC-21/23` counterfactual-quad cohorts with `BLC-24` `[Sk]` sentence-ID binding in `receipts/splits/`:
  - `bae02_obs_train`: seeds `910001..910096` (`96` quads = `384` plays)
  - `bae02_obs_dev`: seeds `920001..920064` (`64` quads = `256` plays)
  - `bae02_eval_holdout_manifest`: seeds `930001..930064` (`64` quads, **digest-only sealed, `opened=false, evaluated=false`**)
- Verified `0` pairwise seed/digest/prompt overlaps across splits and `0` overlaps with Gimme (`50001–54096`, `61001–61096`, `62001–62096`, `64001–64128`, `81001–81999`) or `BLC-23` anchor (`3fea310d`, blob SHA-256 `3e54b2a7...`) / `BLC-24` anchor (`b7d6575c`, blob SHA-256 `af66d6c5...`).
- All five protected BPD sealed reserves (`nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`): **`0` reads, `0` touches**.

---

## 3. CPU Qualification Results (`0 MiB` GPU VRAM, `2.6 s`, Matched `0.17%` Core Param Parity)

- **Parameter Budget (`D=24, V=4, r=8`):** `SAE = 4,728` (`M=96`), `BAE = 4,728` (`k=24`), `POSITRON = 4,720` (`k=16`), `CTRL_static_only = 4,728`, `CTRL_shuffled_visit = 4,728` (`max_relative_param_delta = 0.001692`).
- **Verification Checks:** Analytic VJP vs central FD max error `1e-10`–`2e-10`; `BLC-23/24` adversarial validator `1.000` on valid gold, boilerplate catch, ellipsis catch, self-contradiction catch, and missing 2-hop alias-ID catch; *Scaling Monosemanticity* decoder-norm-weighted $L_1$ scaling invariance relative diff `9.47e-13`; shared `Q1`/`Q2` physical-block weights bit-identical (`base_weight_updates = 0`); `11/11` unit tests pass.

### 3.1 Observable Support (`B1`–`B3`, `N = 48` Quads) & `B4` Abstention (`N = 16` Quads)

| Architecture | Method | Params | Recon $R^2$ | SemVal | Causal $F_\Delta$ | Brier | `B4` Abst. | Floor Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`stock_qwen08b`** | `SAE_static_recon` | `4,728` | `0.956` | `0.812` | `0.196` | `0.104` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`stock_qwen08b`** | `BAE_transition_obs` | `4,728` | `0.997` | `0.812` | `0.099` | `0.081` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`stock_qwen08b`** | **`POSITRON_bidir_obs`** | `4,720` | **`1.000`** | **`0.833`** | **`0.995`** | `0.091` | **`1.00`** | **`FEASIBLE_PASS_FLOORS`** |
| **`stock_qwen08b`** | `CTRL_static_only` | `4,728` | `0.986` | `0.812` | `0.493` | `0.094` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`stock_qwen08b`** | `CTRL_shuffled_visit` | `4,728` | `0.997` | `0.812` | `0.089` | `0.080` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q1_ord`** | `SAE_static_recon` | `4,728` | `0.966` | `0.854` | `0.393` | `0.064` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q1_ord`** | `BAE_transition_obs` | `4,728` | `0.995` | `0.875` | `0.351` | `0.066` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q1_ord`** | **`POSITRON_bidir_obs`** | `4,720` | **`0.999`** | **`0.854`** | **`0.940`** | **`0.060`** | **`1.00`** | **`FEASIBLE_PASS_FLOORS`** |
| **`30m_q1_ord`** | `CTRL_static_only` | `4,728` | `0.900` | `0.812` | `0.603` | `0.072` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q1_ord`** | `CTRL_shuffled_visit` | `4,728` | `0.995` | `0.812` | `0.404` | `0.066` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q2_ord`** | `SAE_static_recon` | `4,728` | `0.964` | `0.833` | `0.443` | `0.054` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q2_ord`** | `BAE_transition_obs` | `4,728` | `0.996` | `0.833` | `0.359` | **`0.051`** | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q2_ord`** | **`POSITRON_bidir_obs`** | `4,720` | **`0.999`** | **`0.854`** | **`0.950`** | `0.054` | **`1.00`** | **`FEASIBLE_PASS_FLOORS`** |
| **`30m_q2_ord`** | `CTRL_static_only` | `4,728` | `0.897` | `0.792` | `0.635` | `0.060` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |
| **`30m_q2_ord`** | `CTRL_shuffled_visit` | `4,728` | `0.996` | `0.812` | `0.286` | `0.052` | `0.00` | `INFEASIBLE_NON_COMPENSATORY` |

*(Non-compensatory `MAM-02` certified frontier on observable `B1`–`B3`: singleton `["POSITRON_bidir_obs"]` on all 3 arms; pooled `B1`–`B4` frontier: `[]` due to honest `B4` `UNKNOWN` abstention. `SAE` dissociation `recon - causal`: `+0.760` stock, `+0.573` Q1, `+0.521` Q2. `M_SNR`: `0.785` stock, `1.459` Q1, `1.559` Q2. `9/9` unmodified `evalmath_preflight.py` (`bc45006d...`) CLI parity checks pass, all returning `BLOCKED` / exit `2` under discrete single-root sham maxima `0.994–1.000`.)*

### 3.2 Selected `Observer × Architecture` Interactions (`Q2 - Q1` Unconfounded vs. Stock Confounded)

| Contrast | Confound Tag | $\Delta(Q_2/A_{\text{hi}})$ | $\Delta(Q_1/A_{\text{lo}})$ | Interaction Mean (95% CI) | Holm $p$ |
| :--- | :--- | ---: | ---: | :--- | ---: |
| `(BAE - CTRL_shuf) × (Q2 - Q1)` (`causal_f_delta`) | `UNCONFOUNDED_MATCHED_30M_POST_TRAINING` | `+0.072` | `-0.053` | `+0.125 [+0.010, +0.244]` | `1.0000` |
| `(POSITRON - CTRL_shuf) × (Q2 - Q1)` (`causal_f_delta`) | `UNCONFOUNDED_MATCHED_30M_POST_TRAINING` | `+0.664` | `+0.536` | `+0.128 [+0.018, +0.244]` | `1.0000` |
| `(POSITRON - BAE) × (Q2 - Q1)` (`causal_f_delta`) | `UNCONFOUNDED_MATCHED_30M_POST_TRAINING` | `+0.592` | `+0.589` | `+0.003 [-0.067, +0.073]` | `1.0000` |
| `(POSITRON - SAE) × (Q2 - Q1)` (`causal_f_delta`) | `UNCONFOUNDED_MATCHED_30M_POST_TRAINING` | `+0.507` | `+0.547` | `-0.040 [-0.168, +0.086]` | `1.0000` |

*(Full 60-row interaction table — including all `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING` stock contrasts — is stored in `receipts/cpu_qualification/bae02_cpu_qualification_receipt.json`.)*

---

## 4. Tiny Stock-`Qwen3.5-0.8B` Read-Only Extraction Pilot (`receipts/stock_pilot/stock_qwen_pilot_receipt.json`)

Executed on idle RTX 3050 (`0 MiB` used before and after, `0` weight updates, pre == post SHA-256 `04b1c301...`):
- **Scope:** `2` quads (`8` plays) from `bae02_obs_train`, adjacent layers `[12, 13, 14, 15]`, BF16 `cuda`, `H_shape = [8, 4, 1024]`, streamed compressed shard `a5936341...` staged externally.
- **Health & Signal:** `all_finite = true`, `vjp_nonzero_plays = 8 / 8`, `mean_hidden_norm_by_probe = [1.942, 2.256, 2.691, 3.484]`, `mean_vjp_norm_by_probe = [28.498, 27.960, 32.096, 16.243]`, `vjp_vs_perturbation_cosine = 0.48922`.
- **Critical Hardware Finding for Full `44v` Run:** `peak_vram_allocated_mib = 3,359.41 MiB / 4,095.5 MiB` (`5,627.0 ms/play`, `45.02 s` total) — the pure-PyTorch `GatedDeltaNet` fallback (without `fla`/`causal-conv1d`) retains substantial intermediate activations during `enable_grad()` VJP capture. Before running `44`-visit `Q1`/`Q2` VJP extraction on the 4 GiB RTX 3050, enable gradient checkpointing or stop-grad prefix caching on layers below the earliest probe to stay safely under `4,096 MiB`.

---

## 5. Next Gate (`HOLD` Until Both Prerequisites Are Satisfied)

1. Recover `30m_q1_ord` (`00f03ac8...`) and `30m_q2_ord` (`947c2e5b...`) from Google Drive (`MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/{Q1_ord,Q2_ord}_step610/`), stage on the large external volume, and pass `checkpoint_gate.py --require-all`.
2. Obtain an authorized exclusive RTX 3050 GPU lease (`--lease-approved <LEASE_ID>`) and run VJP activation-checkpointing memory profiling on `44v` before launching the full 3-architecture × matched-budget observer tournament (`D=1024, r=16`, `<= 0.22%` param delta).
