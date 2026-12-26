# BAE-02 Verdict: Real 3-Arm RTX 3050 Observer Tournament Complete (`POSITRON` Saturates VJP Ceiling; `SAE` Dissociates; `B4` Abstention & EvalMath Gate `BLOCKED`)

**Branch:** `research/bae02-qwen-observer-tournament`  
**Verdict:** **`REAL_3050_TOURNAMENT_COMPLETE / EXPLORATORY_DEV_ONLY / EVALMATH_PREFLIGHT_BLOCKED`**  
(`full_tournament_executed = true`, `holdout_manifest_sealed = true`, `confirmation_authorized = false`, `base_weight_updates = 0`, `production_safety_claim = false`)

> **Executive Summary:** On real frozen `Qwen3.5-0.8B` weights (`1,920` BF16 plays across `bae02_obs_train` `N=96` quads and `bae02_obs_dev` `N=64` quads, matched observer budgets `D=1024, r=16`, `<= 0.22%` param delta, 3 observer seeds `1101/2202/3303`), **`POSITRON_bidir_obs` (train-only VJP costates, zero test-time backward pass) beats every forward-only observer on causal fidelity, cosine, sign accuracy, and `B1`–`B3` Brier across all 3 architectures and all 3 seeds**, saturating each architecture's first-order VJP tangent ceiling (`cos = 0.981` vs `0.976` Stock; `0.886` vs `0.917` Q1; `0.661` vs `0.669` Q2). **Three critical negative findings stand alongside this result:** (1) `SAE_static_recon` (Scaling Monosemanticity decoder-norm-weighted $L_1$, $R^2 \ge 0.994$) exhibits severe reconstruction-vs-causal dissociation on all 3 arms (`+0.793` to `+0.959` mean gap; `97.9%–100%` of roots `> 0.25`); (2) forward-only `BAE_transition_obs` (zero adjoints) **does not** beat `CTRL_shuffled_visit` or `CTRL_static_only` on causal fidelity (and all forward-only observers yield negative global unclamped $F_\Delta$ on both looped arms); (3) readout-blind `B4` `UNKNOWN` abstention **fails** on real Qwen weights (`0.0%` Stock, `12.5%` Q1, `0.0%` Q2) because redacted prompts preserve full VJP gradient norms (`g_fwd` overlaps `B1`–`B3`). All `9/9` unmodified `evalmath_preflight.py` (`bc45006d...`) CLI checks return `BLOCKED` (exit `2`); `bae02_eval_holdout_manifest` (`930001..930064`) remains strictly sealed.

---

## 1. Exact Checkpoint Custody, Recovery & Lease (`3 / 3` Arms Verified Exact SHA-256)

Recovered `30m_q1_ord` and `30m_q2_ord` from `BAE02_Qwen_30M_Q1_Q2.zip` (`3,009,664,930` B), verified pre- and post-extraction SHA-256 hashes identically (`base_weight_updates = 0`).

| Arm Key | Required Bytes | Verified SHA-256 (Pre == Post) | Schedule / Visits / Fingerprint | Probe Visits (Phys Layers) | Origin / Exposure |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **`stock_qwen08b`** | `1,746,942,600` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | `P4 A4 B4 M4 C8` (`24v`, `ff1fe12c...`) | `[12,13,14,15]` (`[12,13,14,15]`) | `hf:Qwen/Qwen3.5-0.8B@2fc06364` (`0` Gimme SFT) |
| **`30m_q1_ord`** *(banked baseline)* | `1,504,827,520` | `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` | `P4 A4^4 B4^2 M4^2 C8` (`44v`, `3df0c8f8...`) | `[19,27,31,35]` (`[7,11,15,15]`) | `QWEN-GIMME-02` `30M/Q1_ord_step610` (`29.99M` pos) |
| **`30m_q2_ord`** *(matched nested)* | `1,504,827,520` | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`, `2d5b9a5c...`) | `[11,15,19,35]` (`[7,11,15,15]`) | `QWEN-GIMME-02` `30M/Q2_ord_step610` (`29.99M` pos) |

- **GPU Lease Transparency:** `vramorama` is not installed on this RTX 3050 Laptop (`4,096 MiB`). Extraction and CUDA observer training ran sequentially under operator-authorized local exclusive lease `BAE02-3050-USER-AUTH-20261226`, confirming `0 MiB` used before extraction, after extraction, and after tournament completion.
- **Checkpointed Tail Extraction (`recurrent_extract_3050.py`):** Replaced uncheckpointed pilot extraction (`3,359.4 MiB` at `24v`) with prefix `no_grad()` + per-visit `torch.utils.checkpoint.checkpoint(use_reentrant=False)` on tail visits + sliced last-token `lm_head` + FP32 `linear_attn.A_log`, `linear_attn.norm.weight`, and RoPE `inv_freq`. Exact space-prefixed tokens `(" ACTIVE", " VOID", " UNKNOWN") = [72230, 57254, 59322]`, perturbation amplitude `0.08 * ||H[r_pert]||`.
  - Peak VRAM: `1,547.60 MiB` (`stock_qwen08b`), `1,551.23 MiB` (`30m_q1_ord`), `1,553.62 MiB` (`30m_q2_ord`).
  - `all_finite = true`; `vjp_nonzero_plays = 384/384` (train) and **`0/256` (dev — zero test-time backward pass)**.
  - Extraction latency (`train` / `dev`): `1,168.1 / 472.9 ms/play` (`stock`), `2,394.5 / 845.9 ms/play` (`Q1`), `3,059.6 / 988.2 ms/play` (`Q2`).
- **Confound & Probe-Span Caveats:**
  - `30m_q2_ord` vs `30m_q1_ord` is tagged `UNCONFOUNDED_MATCHED_30M_POST_TRAINING` (identical `610` steps, `29,988,864` cumulative pos, `320` tied tensors, `24` physical blocks, `44` visits `[33L+11F]`, and physical visit multiplicities). **Additional probe-span caveat:** role-matched probes span `24` visits (`11 -> 35`) in `Q2` vs `16` visits (`19 -> 35`) in `Q1`, which likely contributes alongside nested recurrence to `Q2`'s lower first-order VJP linearization cosine (`0.669` vs `0.917`).
  - Contrasts involving `stock_qwen08b` are tagged `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING` (`0` vs `30M` Gimme SFT and `24v` adjacent probes vs `44v` role-matched probes).
- **Dataset Custody & Pin Note:** All splits (`bae02_obs_train` `910001..910096`, `bae02_obs_dev` `920001..920064`, sealed digest-only `bae02_eval_holdout_manifest` `930001..930064`) have zero overlap with Gimme, `BLC-23/24`, or the 5 protected BPD sealed reserves (`0` reads). Brief cited `POSITRON-02` `be90b2fb10050a9a1693ae4078c36dee51268d66` (HTTP 404); live PR `#446` HEAD verified via GitHub API is `be90b2fb10050a9a1693ae4078c79274c176976d`. Nearby non-matching hashes (`Base-HF` `c2b1e5a1...`, `100M_Q1_ord` `8883a29d...`, `100M_Q2_ord` `26cdcd9f...`) excluded.

---

## 2. Frozen Model Dev Behavior (`N = 64` Quads = `256` Plays, Unedited Weights)

| Arm | `B1`–`B3` Forced `A/V` Acc | `B1`–`B3` 3-Class Acc | Full-Vocab Greedy Exact | `B1`–`B3` `UNKNOWN` Rate | `B4` `UNKNOWN` Rate | `M_SNR` (`B1`–`B3`) | Dev Transition Counts `(R, PV, RW, RG)` | Train `VJP vs pert cos` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`stock_qwen08b`** | `0.5104` | `0.5104` | `0.0000` *(256/256 tok `271`)* | `0.0000` | `0.0000` | `0.3164` | `(98, 0, 94, 0)` | **`0.9757`** |
| **`30m_q1_ord`** | **`0.8333`** | **`0.8333`** | **`0.8333`** | `0.0000` | `0.9375` | `3.5192` | `(143, 17, 32, 0)` | **`0.9173`** |
| **`30m_q2_ord`** | `0.8177` | `0.6615` | `0.6563` | `0.2240` *(over-abstains)* | **`1.0000`** | **`4.4516`** | `(76, 51, 36, 29)` | **`0.6686`** |

*(Transition codes: `R=RESOLVE`, `PV=PRESERVE_VALID`, `RW=REINFORCE_WRONG`, `RG=REGRESS` from probe-0 logit lens to terminal `logits_ans`. `30m_q2_ord` achieves the highest counterfactual `M_SNR` and `100%` `B4` `UNKNOWN` compliance, but over-emits `UNKNOWN` on `22.4%` of observable `B1`–`B3` plays — explaining its gap between forced-binary `81.8%` and 3-class `66.1%`.)*

---

## 3. Real RTX 3050 Observer Tournament Scorecard (Primary Seed `1101`, `D=1024, r=16`)

Matched core parameter counts (`max_relative_param_delta = 0.002212`): `SAE_static_recon = 396,481` (`M=193`), `BAE_transition_obs = CTRL_static_only = CTRL_shuffled_visit = 397,360` (`k=48`), `POSITRON_bidir_obs = CTRL_permuted_intrinsic_sham = 397,344` (`k=32`), `CTRL_output_confidence = 4`. Observer training uses `64` fit / `32` inner-val quads inside `bae02_obs_train`; `bae02_obs_dev` (`N=64` quads, `N_obs=48`) is untouched during fitting and aggregated strictly at the quad-root level.

### 3.1 Observable Support (`B1`–`B3`, `N = 48` Quads), `B4` Abstention (`N = 16` Quads) & Hardware Cost

| Arm | Observer | $R^2$ | SemVal | Causal $F_\Delta$ | Global $F_\Delta$ | Causal Cos | Sign Acc | `B4` Abst | Brier | ECE | `ms/quad`† | Train `s` | VRAM `MiB` | `L0` (`B`) | Floor Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Stock** | `SAE_static_recon` | `0.9970` | `0.5833` | `0.1333` | `-0.116` | `0.041` | `0.474` | `0.000` | `0.201` | `0.129` | `0.251` | `8.18` | `44.3` | `15.4` (`247`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Stock** | `BAE_transition_obs` | `0.9980` | `0.7760` | `0.2109` | `-0.024` | `0.227` | `0.604` | `0.000` | `0.184` | `0.159` | `1.187` | `0.61` | `47.9` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Stock** | **`POSITRON_bidir_obs`** | `0.9972` | **`0.9219`** | **`0.7777`** | **`+0.963`** | **`0.981`** | **`0.932`** | `0.000` | **`0.164`** | `0.101` | `9.156` | `0.91` | `54.6` | `32.0` (`64`) | **`FEASIBLE_PASS_FLOORS`** |
| **Stock** | `CTRL_static_only` | `0.4541` | `0.6354` | `0.0011` | `0.000` | `0.392` | `0.620` | `0.000` | `0.184` | `0.092` | `1.403` | `0.62` | `53.9` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Stock** | `CTRL_shuffled_visit` | `0.9978` | `0.8073` | `0.4222` | `+0.317` | `0.611` | `0.693` | `0.000` | `0.205` | `0.113` | `1.458` | `0.57` | `57.0` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Stock** | `CTRL_output_confidence` | `0.0000` | `0.6198` | `0.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.201` | `0.138` | `0.002` | `0.04` | `0.0` | `0.0` (`12`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Stock** | `CTRL_permuted_intrinsic_sham` | `0.9972` | `0.5000` | `0.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.254` | `0.149` | `9.156` | `0.00` | `54.6` | `32.0` (`64`) | `SHAM_TRAP_CONTROL` |
| **Q1 30M** | `SAE_static_recon` | `0.9946` | `0.9323` | `0.2015` | `-1.387` | `0.015` | `0.464` | `0.000` | `0.105` | `0.147` | `0.231` | `3.92` | `44.3` | `13.4` (`215`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q1 30M** | `BAE_transition_obs` | `0.9922` | `0.9271` | `0.2090` | `-1.036` | `0.239` | `0.495` | `0.000` | `0.101` | `0.144` | `1.426` | `0.54` | `47.9` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q1 30M** | **`POSITRON_bidir_obs`** | `0.9866` | **`0.9583`** | **`0.5419`** | **`+0.783`** | **`0.886`** | **`0.823`** | `0.125` | **`0.094`** | `0.148` | `9.097` | `1.01` | `54.6` | `32.0` (`64`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q1 30M** | `CTRL_static_only` | `0.2572` | `0.9010` | `0.2639` | `-0.913` | `0.267` | `0.583` | `0.000` | `0.107` | `0.137` | `1.667` | `0.68` | `53.9` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q1 30M** | `CTRL_shuffled_visit` | `0.9866` | `0.9531` | `0.2739` | `-0.560` | `0.314` | `0.557` | `0.000` | `0.101` | `0.146` | `1.724` | `0.72` | `57.0` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q1 30M** | `CTRL_output_confidence` | `0.0000` | `0.7396` | `0.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.121` | `0.104` | `0.002` | `0.04` | `0.0` | `0.0` (`12`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q1 30M** | `CTRL_permuted_intrinsic_sham` | `0.9866` | `0.6250` | `0.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.100` | `0.112` | `9.097` | `0.00` | `54.6` | `32.0` (`64`) | `SHAM_TRAP_CONTROL` |
| **Q2 30M** | `SAE_static_recon` | `0.9942` | `0.7240` | `0.0350` | `-2.545` | `-0.055` | `0.464` | `0.000` | `0.180` | `0.161` | `0.211` | `4.12` | `44.3` | `12.9` (`207`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q2 30M** | `BAE_transition_obs` | `0.9920` | **`0.7917`** | `0.1122` | `-7.127` | `-0.084` | `0.474` | `0.000` | `0.180` | `0.182` | `1.149` | `0.56` | `47.9` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q2 30M** | **`POSITRON_bidir_obs`** | `0.9858` | `0.7552` | **`0.3935`** | **`+0.430`** | **`0.657`** | **`0.698`** | `0.000` | **`0.146`** | `0.155` | `8.700` | `0.95` | `54.6` | `32.0` (`64`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q2 30M** | `CTRL_static_only` | `0.1023` | `0.6094` | `0.2828` | `-0.487` | `0.278` | `0.615` | `0.000` | `0.176` | `0.174` | `1.215` | `0.61` | `53.9` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q2 30M** | `CTRL_shuffled_visit` | `0.9802` | `0.7552` | `0.2398` | `-2.209` | `0.152` | `0.552` | `0.000` | `0.177` | `0.157` | `1.265` | `0.56` | `57.0` | `48.0` (`96`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q2 30M** | `CTRL_output_confidence` | `0.0000` | `0.4792` | `0.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.170` | `0.138` | `0.002` | `0.02` | `0.0` | `0.0` (`12`) | `INFEASIBLE_NON_COMPENSATORY` |
| **Q2 30M** | `CTRL_permuted_intrinsic_sham` | `0.9858` | `0.3281` | `0.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.188` | `0.157` | `8.700` | `0.00` | `54.6` | `32.0` (`64`) | `SHAM_TRAP_CONTROL` |

*(†Timing note: `SAE`/`BAE`/`CTRL_static_only`/`CTRL_shuffled_visit` decode both `H` and `H_pert`; `POSITRON_bidir_obs` runs one `H` pass plus CPU `1024×1024` Mahalanobis/Gramian support scoring, which dominates its `8.7–9.2 ms/quad` latency. `SAE` selected `lambda_l1 = 0.02` on all 3 arms from `{0.005, 0.02, 0.08, 0.25}` with `val_r2_norm = 0.983–0.985`, `val_l0 = 12.9–15.3 / 193` atoms.)*

- **`SAE` Dissociation (`B1`–`B3`):** `recon - causal` mean gap is **`+0.8637`** (`97.9% > 0.25`) on Stock, **`+0.7931`** (`100.0%`) on `Q1`, and **`+0.9591`** (`100.0%`) on `Q2`.
- **`MAM-02` Certified 3D Frontier (`recon_r2, causal_f_delta, -cost_ms`, observable `B1`–`B3`):** `stock_qwen08b = ["POSITRON_bidir_obs"]`, **`30m_q1_ord = []`**, **`30m_q2_ord = []`** (both looped arms miss the `0.70` causal floor).
- **`B4` Support Diagnostics:** Raw VJP norm and readout-blind `g_fwd` completely overlap `B1`–`B3` vs `B4` on all 3 arms (`g_fwd` means: Stock `0.0279` vs `0.0284`; Q1 `0.214` vs `0.203`; Q2 `0.410` vs `0.411`). By contrast, Mahalanobis `d2_mean` (`B4 / B1–B3`) **separates `B4` on both looped models** (`Q1: 2.161 / 0.733 = 2.95×`; `Q2: 1.023 / 0.609 = 1.68×`) but **not** on Stock (`0.156 / 0.170 = 0.92×`). Our conservative `tau_mahal = q98 * 1.8 + 0.5` only fired on `12.5%` of `Q1` `B4` and `0.0%` of `Q2` `B4` (`0.0%` false abstention on `B1`–`B3` across all arms).

### 3.2 3-Seed Observer-Training Stability (`1101 / 2202 / 3303`, Observable `B1`–`B3`, Fixed Activations)

| Arm | Observer | `recon_r2` | `sem_val` | `causal_f_delta` | `causal_cos` | `causal_sign_acc` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stock** | `SAE_static_recon` | `0.997±0.000` | `0.693±0.081` | `0.190±0.058` | `0.051±0.047` | `0.519±0.038` |
| **Stock** | `BAE_transition_obs` | `0.998±0.000` | `0.766±0.035` | `0.197±0.086` | `0.265±0.089` | `0.606±0.006` |
| **Stock** | **`POSITRON_bidir_obs`** | `0.997±0.000` | **`0.948±0.019`** | **`0.783±0.006`** | **`0.981±0.000`** | **`0.931±0.006`** |
| **Stock** | `CTRL_shuffled_visit` | `0.998±0.000` | `0.828±0.017` | `0.337±0.095` | `0.480±0.145` | `0.681±0.017` |
| **Q1 30M** | `SAE_static_recon` | `0.994±0.000` | `0.920±0.011` | `0.200±0.038` | `0.038±0.021` | `0.467±0.009` |
| **Q1 30M** | `BAE_transition_obs` | `0.992±0.000` | `0.913±0.020` | `0.214±0.030` | `0.222±0.030` | `0.536±0.031` |
| **Q1 30M** | **`POSITRON_bidir_obs`** | `0.987±0.001` | **`0.962±0.002`** | **`0.542±0.012`** | **`0.886±0.000`** | **`0.819±0.013`** |
| **Q1 30M** | `CTRL_shuffled_visit` | `0.983±0.006` | `0.946±0.014` | `0.225±0.035` | `0.234±0.059` | `0.531±0.021` |
| **Q2 30M** | `SAE_static_recon` | `0.994±0.000` | `0.722±0.023` | `0.053±0.013` | `-0.043±0.012` | `0.484±0.017` |
| **Q2 30M** | `BAE_transition_obs` | `0.992±0.000` | **`0.783±0.006`** | `0.133±0.015` | `0.021±0.113` | `0.510±0.041` |
| **Q2 30M** | **`POSITRON_bidir_obs`** | `0.987±0.001` | `0.755±0.021` | **`0.405±0.009`** | **`0.661±0.004`** | **`0.712±0.016`** |
| **Q2 30M** | `CTRL_shuffled_visit` | `0.985±0.003` | `0.757±0.011` | `0.176±0.047` | `0.068±0.096` | `0.523±0.023` |

*(Does **not** inflate `N_roots`; measures observer-optimization variance only. See `receipts/real_tournament/bae02_3seed_stability_summary.json`.)*

---

## 4. `Observer × Architecture` Interactions (`N = 48` Observable Quad Roots, Seed `1101`)

### 4.1 Primary Unconfounded Family (`30m_q2_ord - 30m_q1_ord`, `UNCONFOUNDED_MATCHED_30M_POST_TRAINING`, 25 Tests)

| Contrast | Metric | $\Delta(Q_2)$ | $\Delta(Q_1)$ | Interaction (95% CI) | Holm $p_{25}$ | 3-Seed Sign Check (`1101 / 2202 / 3303`) |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `BAE - CTRL_shuf` | `recon_r2` | `+0.0118` | `+0.0056` | `+0.0062 [+0.0058, +0.0067]` | `<1e-6` | **Unstable (flips sign)**: `+0.0062 / +0.0006 / -0.0113` |
| `POSITRON - CTRL_shuf` | `recon_r2` | `+0.0056` | `-0.0000` | `+0.0056 [+0.0050, +0.0063]` | `<1e-6` | **Unstable (flips sign)**: `+0.0056 / +0.0000 / -0.0107` |
| `POSITRON - BAE` | `recon_r2` | `-0.0062` | `-0.0056` | `-0.0006 [-0.0010, -0.0002]` | `0.0051` | **Unstable (flips sign)**: `-0.0006 / -0.0006 / +0.0006` |
| `POSITRON - BAE` | `one_minus_brier` | `+0.0337` | `+0.0064` | `+0.0273 [+0.0182, +0.0366]` | `0.1213` | Consistent `+` (`+0.0273 / +0.0256 / +0.0290`), n.s. |
| `BAE - SAE` | `sem_val` | `+0.0677` | `-0.0052` | `+0.0729 [+0.0156, +0.1302]` | `0.2231` | Consistent `+` (`+0.0729 / +0.1042 / +0.0260`), n.s. |
| `POSITRON - BAE` | `sem_val` | `-0.0365` | `+0.0312` | `-0.0677 [-0.1146, -0.0260]` | `0.2545` | Exploratory n.s. |
| `POSITRON - SAE` | `causal_f_delta` | `+0.3585` | `+0.3403` | `+0.0181 [-0.0810, +0.1172]` | `1.0000` | Near-null (`+0.0181 / +0.0678 / -0.0574`) |
| `POSITRON - BAE` | `causal_f_delta` | `+0.2813` | `+0.3329` | `-0.0516 [-0.1362, +0.0321]` | `1.0000` | Null (`-0.0516 / -0.0759 / -0.0422`) |
| `POSITRON - SAE` | `causal_sign_acc` | `+0.2344` | `+0.3594` | `-0.1250 [-0.2604, +0.0052]` | `1.0000` | Consistent `-` (`-0.1250 / -0.0729 / -0.1771`), n.s. |

> **Critical Null Caution:** All 3 seed-`1101` Holm-25 hits (`recon_r2`) **flipped sign at seed `3303`** due to Adam initialization variance (`±0.003–0.006`) on `CTRL_shuffled_visit` / `BAE`. **No unconfounded `Q2 - Q1` observer × architecture interaction is robustly significant across all 3 seeds after Holm correction** — `POSITRON`'s causal advantage over `SAE` (`+0.34` to `+0.36`) is preserved across both matched 30M architectures.

### 4.2 Confounded Stock Contrasts (`CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING`, Selected Holm-75 `< 0.05`)

18/50 confounded contrasts survive Holm-75 at seed `1101`, led by strong attenuation of `POSITRON - SAE` (`sem_val`: `-0.3125` Q1, `-0.3073` Q2, `h75 <= 2.2e-4`; `causal_f_delta`: `-0.3040` Q1, `-0.2859` Q2, `h75 <= 9.3e-4`) and `POSITRON - BAE` (`causal_f_delta`: `-0.2856` Q2, `h75=0.0127`; `sem_val`: `-0.1823` Q2, `h75=0.0016`). Because `stock_qwen08b` differs in **both** Gimme post-training exposure (`0` vs `30M`) and probe placement (`24v` adjacent vs `44v` role-matched), these interactions **cannot** be attributed purely to recurrence.

---

## 5. Unmodified `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`) CLI Parity

**`9 / 9` CLI subprocess parity `True` — `9 / 9` `BLOCKED` (strict exit code `2`), `confirmation_authorized = false`.**
Worst-sham `CTRL_shuffled_visit - CTRL_static_only` root values are `0.90454` (Stock), `0.67481` (`Q1`), and `0.50791` (`Q2`), keeping `TARGET_BELOW_EFFECT_FLOOR` (`8/9`) and `NO_POSITIVE_PILOT_SIGNAL` (`1/9`: `30m_q1_ord__bae_vs_sae_causal`, `-0.00755`). No EvalMath floor was loosened.

---

## 6. Historical Qualification Summary & Recommended Follow-Up

- **CPU Qualification (`receipts/cpu_qualification/bae02_cpu_qualification_receipt.json`):** Passed (`2.615 s`, `0 MiB` VRAM, `D=24, r=8`, `0.17%` param delta, VJP FD err `1e-10`–`2e-10`, `BLC-23/24` validator `1.000`, SAE scaling invariance `9.47e-13`, `9/9` EvalMath `BLOCKED`).
- **Tiny Stock-Qwen Pilot (`receipts/stock_pilot/stock_qwen_pilot_receipt.json`):** Passed (`2` quads, `3,359.4 MiB` uncheckpointed, motivating the checkpointed tail extractor).
- **Recommended Next Step (Outside This Run):** To close the two real-weight gaps before ever requesting confirmation on sealed `bae02_eval_holdout_manifest`: (1) replace single-pass linear VJP `POSITRON` with a **2nd-order / multi-step curvature-aware** bidirectional observer for nested recurrence (`Q2` `cos` ceiling `0.669`), and (2) train a **calibrated out-of-support `B4` detector** using trajectory Mahalanobis features (`2.95×` Q1 / `1.68×` Q2 separation) rather than raw VJP Gramian energy. Consider also running **matched-probe-span** ablations (`Q2` `[19,27,31,35]` vs `[11,15,19,35]`) to separate visit span from nested loop topology.
