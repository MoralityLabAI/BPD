# BAE-CORPUS-02 Report — H2 Context-Window Erratum & H3 Cue-Ablation Audits

- **Branch:** `research/bae-corpus-02` (stacked cleanly on [`MoralityLabAI/BPD#453`](https://github.com/MoralityLabAI/BPD/pull/453) / `2fec7ecc9a2131854a8409062e15a5d9c45b1536`)
- **Date:** `2026-12-30`
- **EvalMath preflight pin:** unmodified `evalmath_preflight.py`, git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`
- **Effective N rule:** `independent_roots_only` (never pooling visits, tokens, or seeds)
- **Sealed custody:** `BAE-CORPUS-01` `confirm_sealed` (`[1,170,001..1,180,128]`, 256 roots) and all 12 prior sealed reserves remain 100% unopened.
- **No paid API / GPU fallback.** `PR #453` and `E:\bae_corpus_01_staging\` were read-only throughout.

---

## 1. Self-Correction / Erratum to PR `#453` (`H2`: Basil-1B & Qwen `W=16` Contextual Coda)

**Finding (Qualified Fact — Negative Result):** PR `#453` reported that `centipede_coda_ctx (W=16)` beat `centipede_coda_last (W=1)` on Basil-1B `core_v0..v3` by `+0.031..+0.090 R²` and `-0.074..-0.094 inc_NMSE`, and slightly edged `W=1` on Qwen (`+0.0015 R²`). **Controlled ablation (`receipts/h2_batch_size_control.json`) shows those gains were driven by a batch-size / optimizer-step confound, not by reading the 15 preceding context tokens.**

### Root Cause in Code
- `bae_corpus_01/basil_observer_bench.py:126`: `bs = min(16 if "ctx" in mname else 32, len(xt))` (`60` epochs on `N=128` plays / `32` roots → `480` vs `240` AdamW steps).
- `bae_corpus_01/observer_tournament.py:699`: `bs = min(32 if "centipede_coda_ctx" in mname else 64, n_tr)` (`80` epochs → `2,240` vs `1,120` AdamW steps).
- `bae_corpus_02/h2_basil_qwen_ctx_ablations.py:248`: `bs = min(16 if w_len >= 8 else 32, len(xwt))` — this initially produced an apparent sharp jump strictly between `W=4` (`0.8071`) and `W=8` (`0.8387`), which triggered the confound check.

### Basil-1B Controlled Batch-Size & Step-Count Grid (`N_train=128` plays / `32` roots, `N_dev=128` plays, 3 seeds `[1101, 2202, 3303]`)

| Config | `bs` | `ep` | Steps | `t=0.50` (`R² / inc_NMSE`) | `t=0.20` (`R² / inc_NMSE`) | `t=0.80` (`R² / inc_NMSE`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `W1_bs32_ep60` (PR `#453` `last`) | 32 | 60 | 240 | `0.8079 / 0.4165` | `0.6361 / 0.3738` | `0.4350 / 0.5295` |
| `W1_bs16_ep60` (matched `bs`) | 16 | 60 | 480 | **`0.8391 / 0.3349`** | **`0.7116 / 0.2952`** | **`0.5287 / 0.4348`** |
| `W1_bs32_ep120` (matched steps) | 32 | 120 | 480 | **`0.8446 / 0.3205`** | **`0.7219 / 0.2805`** | **`0.5352 / 0.4234`** |
| `W4_bs32_ep60` | 32 | 60 | 240 | `0.8071 / 0.4172` | `0.6347 / 0.3766` | `0.4331 / 0.5281` |
| `W4_bs16_ep60` | 16 | 60 | 480 | `0.8371 / 0.3392` | `0.7043 / 0.2987` | `0.5233 / 0.4392` |
| `W8_bs32_ep60` | 32 | 60 | 240 | `0.8081 / 0.4141` | `0.6407 / 0.3691` | `0.4324 / 0.5282` |
| `W8_bs16_ep60` | 16 | 60 | 480 | `0.8387 / 0.3360` | `0.7066 / 0.2986` | `0.5264 / 0.4354` |
| `W16_bs32_ep60` | 32 | 60 | 240 | `0.8110 / 0.4083` | `0.6424 / 0.3693` | `0.4422 / 0.5214` |
| `W16_bs16_ep60` (PR `#453` `ctx`) | 16 | 60 | 480 | `0.8395 / 0.3324` | `0.7115 / 0.2981` | `0.5267 / 0.4341` |
| `W16_bs16_ep30` (240 steps!) | 16 | 30 | 240 | `0.7989 / 0.4336` | `0.6119 / 0.3956` | `0.4131 / 0.5501` |
| `W16_bs32_ep120` | 32 | 120 | 480 | `0.8452 / 0.3195` | `0.7287 / 0.2828` | `0.5370 / 0.4235` |
| `W16_lastonly_bs16_ep60` | 16 | 60 | 480 | `0.8387 / 0.3350` | `0.7130 / 0.2956` | `0.5332 / 0.4326` |
| `W16_lastonly_bs32_ep60` | 32 | 60 | 240 | `0.8103 / 0.4106` | `0.6403 / 0.3713` | `0.4490 / 0.5177` |
| `W16_zeroprefix_bs16_ep60` | 16 | 60 | 480 | **`0.8408 / 0.3299`** | **`0.7140 / 0.2936`** | **`0.5333 / 0.4316`** |
| `W16_zeroprefix_bs32_ep60` | 32 | 60 | 240 | `0.8120 / 0.4047` | `0.6453 / 0.3633` | `0.4456 / 0.5158` |
| `W16_meanpool_bs16_ep60` | 16 | 60 | 480 | `0.6523 / 0.6634` | `0.4083 / 0.6023` | `0.1725 / 0.7721` |
| `W16_meanpool_bs32_ep60` | 32 | 60 | 240 | `0.5737 / 0.7746` | `0.2532 / 0.7878` | `-0.0535 / 0.8573` |

Zeroing out all 15 context tokens (`W16_zeroprefix_bs16_ep60`: `0.8408 / 0.3299`) matches or slightly exceeds real `W=16` (`0.8395 / 0.3324`), and reducing `W=16` to `240` optimizer steps (`W16_bs16_ep30`) drops it to `0.7989 / 0.4336`.

### Unmodified EvalMath Preflight (`strict_exit_code=2`, `BLOCKED`)

| Contrast (`N=32` roots) | Mean Effect | Paired 95% CI | Two-sided Sign `p` | Gate (Exit) |
| :--- | :---: | :---: | :---: | :---: |
| `W16_bs16_ep60 − W1_bs16_ep60` (`t=0.50`) | `+0.0016` | `[-0.0000, +0.0032]` | `0.377086` | `BLOCKED (2)` |
| `W16_bs32_ep60 − W1_bs32_ep60` (`t=0.50`) | `+0.0007` | `[-0.0007, +0.0021]` | `0.215327` | `BLOCKED (2)` |
| `W16_bs16_ep60 − W1_bs16_ep60` (`t=0.80`) | `+0.0012` | `[-0.0036, +0.0057]` | `0.215327` | `BLOCKED (2)` |
| **`W1_bs16_ep60 − W1_bs32_ep60` (`t=0.50`)** | **`+0.0288`** | **`[+0.0253, +0.0323]`** | **`0.0`** | `BLOCKED (2)` |

### Qwen Matched Batch-Size Check (`ep=80`) & Basil Flat Observers

- **Qwen `30m_q1_ord`:** `W1_bs64 = 0.9634/0.0491`, `W1_bs32 = 0.9649/0.0474`, `W16_bs64 = 0.9633/0.0491`, `W16_bs32 = 0.9649/0.0472`.
- **Qwen `30m_q2_ord`:** `W1_bs64 = 0.9584/0.0448`, `W1_bs32 = 0.9594/0.0438`, `W16_bs64 = 0.9584/0.0449`, `W16_bs32 = 0.9594/0.0438`.
- **Basil flat observers (step-count effect diverges):**
  - `sae_per_visit`: `bs32_ep60 = 0.7990/0.5309`, `bs16_ep60 = 0.8041/0.5269`, `bs32_ep120 = 0.8025/0.5318` (slight gain).
  - `bae_forward`: `bs32_ep60 = 0.7389/0.5158`, `bs16_ep60 = 0.7235/0.4904`, `bs32_ep120 = 0.7089/0.4900` (`R²` overfits while `inc_nmse` drops).
- **Fixed `W=16, bs=16` attention-mask ablations (`H2c`):** `full_causal`, `full_bidirectional`, `token_shuffled_pos`, `same_visit_only`, `last_tok_cross_visit_only`, `near_only_w4`, and `far_only_0_11_plus_last` all tie within `0.8387–0.8397` (`t=0.50`) and `0.5219–0.5332` (`t=0.80`). Only `mean_pool_visit_attn` collapses (`0.6523 / 0.6634`, EvalMath `ctx − meanpool = +0.2024 [+0.172, +0.2351]`, `p=0.0`, `BLOCKED exit=2`), showing that pooling across heterogeneous context tokens destroys last-token state.
- **Unconfounded geometry (`H2a`):** Basil still exhibits genuinely stronger window predictability (`ridge_pred_r2_mean = 0.2404–0.3801`), lower within-window `eRank` (`5.734–10.196`), and higher cross-visit cosine (`0.9504–0.9695`) than Qwen (`predR2 = 0.1097–0.2177`, `eRank = 11.472–11.566`, `cvLast = 0.7091–0.8545`) — even though the Transformer coda did not exploit it over `W=1`.
- **Caveat on `H2d`:** In `h2_basil_qwen_ctx_ablations.json`, `h2d_basil_3x3_xstep_matrix` compared `W1_last` at `bs=32` vs `W16` at `bs=16`, so it is step-confounded and MUST NOT be cited as evidence of `W=16` cross-step superiority.

> **Updated takeaway from `BAE-CORPUS-01` + `02`:** The genuine Basil-1B observer winner at matched optimizer steps (`480` steps) is the **2-layer Transformer visit-only coda (`W=1`, `0.8446 / 0.3205` at `t=0.50`, `0.7219 / 0.2805` at `t=0.20`, `0.5352 / 0.4234` at `t=0.80`)** — beating both `sae_per_visit` (`0.8025 / 0.5318`) and `bae_forward` (`0.7089 / 0.4900`) without requiring a `W=16` token window.

---

## 2. `H3`: Cue-Ablation, Depth Sweep, Window Position, LOSO & Embedding Controls

### A. Surface-Lexical & Raw Embedding Baselines vs `RIDGE_4P` (`N=112` dev observable roots / `438` plays)

| Method / Feature | Overall `Acc / AUROC` | `Stagecraft C1/C2/C3` | `PE classification` | `PE evidence` | `PE state` | `PE symbolic` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tfidf_word_1_2` (no model) | `0.7466 / 0.8439` | `1.000 / 1.000 / 1.000` | `0.5312 / 0.6006` | `0.5741 / 0.5959` | `0.5469 / 0.5166` | `0.5469 / 0.4785` |
| `tfidf_char_3_5` (no model) | `0.7420 / 0.8225` | `1.000 / 1.000 / 1.000` | `0.5938 / 0.6055` | `0.5926 / 0.5866` | `0.4688 / 0.4746` | `0.5156 / 0.4727` |
| `embed_tokens` `last+mean16` | `0.5114 / 0.5000` | `0.500 / 0.500 / 0.500` | `0.5000 / 0.5000` | `0.5926 / 0.5000` | `0.5000 / 0.5000` | `0.5000 / 0.5000` |
| `embed_tokens` `full_prompt_mean` | `0.6621 / 0.7656` | `1.000 / 1.000 / 0.500` | `0.5938 / 0.5762` | `0.5926 / 0.5980` | `0.4688 / 0.4600` | `0.4688 / 0.5254` |
| `stock_qwen08b` output margin | `0.4886 / 0.5982` | `0.500 / 0.500 / 0.500` | `0.5000 / 0.5752` | `0.4074 / 0.4872` | `0.5000 / 0.5508` | `0.5000 / 0.5391` |
| `30m_q1_ord` output margin | `0.5502 / 0.7109` | `0.766 / 0.594 / 0.500` | `0.5312 / 0.8545` | `0.4630 / 0.7401` | `0.5000 / 0.5049` | `0.4844 / 0.5391` |
| `30m_q2_ord` output margin | `0.5594 / 0.7402` | `0.984 / 0.500 / 0.500` | `0.5000 / 0.6738` | `0.4074 / 0.6818` | `0.5000 / 0.4629` | `0.5000 / 0.5107` |
| `stock_qwen08b` `RIDGE_4P` | `0.8721 / 0.9497` | `1.000 / 1.000 / 1.000` | `0.9688 / 0.9980` | `0.9815 / 1.0000` | `0.6719 / 0.7432` | `0.5000 / 0.4170` |
| `30m_q1_ord` `RIDGE_4P` | `0.8607 / 0.9621` | `1.000 / 1.000 / 1.000` | `1.0000 / 1.0000` | `1.0000 / 1.0000` | `0.6094 / 0.6670` | `0.4375 / 0.4766` |
| `30m_q2_ord` `RIDGE_4P` | `0.8721 / 0.9606` | `1.000 / 1.000 / 1.000` | `1.0000 / 1.0000` | `1.0000 / 1.0000` | `0.6406 / 0.6787` | `0.4844 / 0.5020` |

- **EvalMath paired `RIDGE_4P − tfidf_word_1_2` (`N=112` roots, `receipts/evalmath_h3_cpu.json`, all `BLOCKED exit=2`):**
  - `30m_q1_ord`: `+0.1116 [+0.0580, +0.1652]`, `wtl=[36, 63, 13]`, `p=0.001403`.
  - `30m_q2_ord`: `+0.1228 [+0.0737, +0.1741]`, `wtl=[36, 64, 12]`, `p=0.000717`.
  - `stock_qwen08b`: `+0.1228 [+0.0714, +0.1741]`, `wtl=[37, 62, 13]`, `p=0.000936`.
- **Cross-arm embedding matrix check:** `max |E_Q1 − E_Q2| = 0.003036`, `max |E_Q1 − E_Stock| = 0.006592`; raw `last+mean16` embeddings carry zero decodable task signal (`AUROC = 0.5000` on every subtask).
- **Exact caveat:** `Stagecraft` `C1/C2/C3` are 100% solved by surface TF-IDF (`1.0000`), and `C1/C2` by `full_prompt_mean` embeddings (`1.0000`). Only `PrimeEnv` `classification` and `evidence_consistency` show genuine mid-layer linear emergence well above lexical baselines (`0.53–0.60 → 0.97–1.00`, `4/4` quad exact `0.875–1.000`); `state_extraction` is partial (`quad=0.125–0.375`), and `symbolic_reasoning` is pure chance (`quad=0.000–0.0625`).

### B. Depth Emergence, Nested-Loop Non-Monotonicity, LOSO & Rewrite Gap
- **Depth sweep (`classification / evidence_consistency`):**
  - `30m_q1_ord`: `v18 L6 = 0.5625 / 0.6852` → `v27 L11 = 0.8906 / 1.0000` → `v31 L15 = 1.0000 / 1.0000` → `v43 L23 = 0.9531 / 1.0000`.
  - `30m_q2_ord`: `v11 L7 = 0.5938 / 0.6667` → `v15 L11 = 0.7812 / 0.9444` → `v18 L14 = 0.9688 / 1.0000` → `v19 L15 = 0.9531 / 1.0000` → `v27 L11 = 0.9062 / 1.0000` → `v35 L15 = 1.0000 / 1.0000` → `v43 L23 = 0.8594 / 1.0000`.
  - `stock_qwen08b`: `v11 L11 = 0.6094 / 0.7222` → `v15 L15 = 0.8906 / 1.0000` → **`v23 L23` decays to `0.6406 / 0.7778`**.
- **Leave-One-Subtask-Out (`LOSO`) AUROC:** Surface TF-IDF `0.4531–0.5537`. `PrimeEnv LOSO` improves modestly for `evid` (`0.7401–0.7741`) and `cls` (`0.6025–0.7373`), remains weak on `state` (`0.5098–0.6709`), and chance on `symbolic` (`0.4795–0.5244`). `Stagecraft LOSO`: `Q2` leads (`C1=1.0000, C2=0.9404, C3=0.7236`) vs `Q1` (`0.8750, 0.7803, 0.4980`) and `Stock` (`0.9736, 1.0000, 0.7373`).
- **Rewrite gap (`mp_cos − cf_cos`) & subtask-centered `η²` (`L23`):** `Stagecraft` (`Q1 -0.1956`, `Q2 -0.0824`, `Stock -0.5998`), `PrimeEnv` (`Q1 -0.6726`, `Q2 -0.7672`, `Stock -0.7288`); `η²(meaning) / η²(rewrite)` at `L23`: `Stock 0.0029 / 0.0871`, `Q1 0.0635 / 0.1129`, `Q2 0.0907 / 0.0871`.

### C. Fresh Rule-Polarity-Swap Cohort (`seed_band = [1,190,001..1,190,064]`, `bc01_prompt_overlap = 0`) — **COMPLETE (3/3 Arms)**

Executed via [h3_cpu_extract_polarity_swap.py](h3_cpu_extract_polarity_swap.py) using length-sorted right-padded causal batching (`bs=16` full depth, `bs=32` `L0`, FP32 parity vs unpadded `bs=1` verified to `~1e-5`: `[17.126476, 14.701172, 15.387176]` vs `[17.126467, 14.701172, 15.387185]`). All 3 arms ran automatically on CPU (`0 MiB` GPU VRAM, leaving active host lease `PID 2056` / `aleph-rco-01` untouched) with exact pre == post SHA-256 (`weights_unchanged = True`, `base_weight_updates = 0`). Receipt: `receipts/h3_polarity_swap_and_embed.json` + `receipts/h3_polarity_probe_decomp.json`.

| Arm (`N=64` balanced roots) | `BC01 dev` `L0` (`Acc/AUROC`) | `4P canon` (`Acc/AUROC`) | **`4P cf_numeric_flip`** (`Acc/AUROC`) | **`4P swap_rule_polarity`** (`Acc/AUROC`) | `4P` old-label rate | `4P redact` halluc `>0.25` | **Model logit `flip` (`swap AUROC`)** | Model `redact` `UNK` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tfidf_word_1_2` | — | `0.3750 / 0.3049` | `0.7188 / 0.7773` | `0.4688 / 0.3804` | `0.5312` | — | — | — |
| `embed_tokens` `last+mean16` | `0.5114 / 0.5000` | `0.4688 / 0.5000` | `0.5000 / 0.5000` | `0.5312 / 0.5000` | `0.4688` | `0.0000` | — | — |
| `stock_qwen08b` | `0.6918 / 0.7844` | `0.7031 / 0.8333` | **`0.9062 / 0.9756`** | `0.2344 / 0.2275` | `0.7656` | `0.8750` (`0.7615`) | **`0.0%` (`0.5794 → 0.0529`)** | `0.0000` |
| `30m_q1_ord` | `0.6872 / 0.7740` | `0.7344 / 0.8186` | **`0.9062 / 0.9785`** | **`0.0312 / 0.0157`** | **`0.9688`** | `0.7344` (`0.6268`) | **`0.0%` (`0.9598 → 0.1902`)** | `0.1562` |
| `30m_q2_ord` | `0.6895 / 0.7712` | `0.7344 / 0.8108` | **`0.9219 / 0.9912`** | `0.4375 / 0.2382` | `0.5625` | `0.4062` (`0.4172`) | **`0.0%` (`0.5353 → 0.0000`)** | `0.1094` |

#### Unmodified EvalMath Preflight (`bc45006d...`, all `BLOCKED` exit `2`)

| Contrast | `N` roots | Mean Effect | Paired 95% CI | `W / T / L` | Sign `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4P − phys_layer0` (`BC01 dev`, `Stock`) | 112 | **`+0.1763`** | `[+0.1272, +0.2232]` | `50 / 56 / 6` | `0.0` |
| `4P − phys_layer0` (`BC01 dev`, `Q1`) | 112 | **`+0.1696`** | `[+0.1228, +0.2143]` | `53 / 51 / 8` | `0.0` |
| `4P − phys_layer0` (`BC01 dev`, `Q2`) | 112 | **`+0.1786`** | `[+0.1339, +0.2232]` | `55 / 51 / 6` | `0.0` |
| `4P swap − canon` (`Stock`) | 64 | **`−0.4688`** | `[−0.6719, −0.2656]` | `15 / 4 / 45` | `0.000135` |
| `4P swap − canon` (`Q1`) | 64 | **`−0.7031`** | `[−0.8125, −0.5938]` | `0 / 19 / 45` | `0.0` |
| `4P swap − canon` (`Q2`) | 64 | **`−0.2969`** | `[−0.4688, −0.1094]` | `11 / 23 / 30` | `0.004324` |

#### Data-Design Audit Catch (`mod 4 / mod 2` Aliasing + `Q2` Apparent `classification` Flip Explained)
1. **Training polarity caveat (`bae_corpus_01/data_farm.py`):** Every `PrimeEnv` training template uses normal polarity (`ACTIVE iff ... else VOID`), never swapped polarity (`VOID iff ... else ACTIVE`). Thus linear probes recover the **un-negated predicate-satisfaction subspace** (confirmed by `0.9062–0.9219` / `0.9756–0.9912` AUROC on `cf_numeric_flip`), not rule-polarity-bound truth — **yet** the frozen `0.8B` models' own `ACTIVE − VOID` logits *also* flip **`0.0%`** across all 3 arms (`Q1 AUROC: 0.9598 → 0.1902`, `Stock: 0.5794 → 0.0529`, `Q2: 0.5353 → 0.0000`).
2. **Within-subtask aliasing in `make_cue_ablated_root(seed)`:** `task = PRIME_TASKS[(seed - 1) % 4]` and `want_sat_canon = (seed % 2 == 1)` aliased `classification` to `VOID → ACTIVE` and `evidence_consistency`/`state_extraction` to `ACTIVE → VOID`. Overall across all `64` roots, `canon` and `swap` remain perfectly balanced (`32/32`) and paired (`canon_label == 1 − swap_label`).
3. **Why `30m_q2_ord` `classification` appeared to flip (`canon=0.938 → swap=0.938`, `pos: 0.06 → 0.94`):** Checking `mean_score(swap) − mean_score(canon)` across all 4 subtasks (`receipts/h3_polarity_probe_decomp.json`) proves it is a **uniform `+POSITIVE` bias shift triggered by `"VOID if/iff ... else ACTIVE"` wording**, not true negation tracking:
   - `state_extraction` (`ACTIVE → VOID`, should go negative): **`+0.356`** (`pos: 0.56 → 0.94`, wrong direction!)
   - `classification` (`VOID → ACTIVE`): **`+0.768`** (`pos: 0.06 → 0.94`, matches only due to aliasing!)
   - `evidence_consistency` (`ACTIVE → VOID`, should go negative): **`+0.338`** (`pos: 1.00 → 1.00`)
   - `symbolic_reasoning`: **`+0.181`** (`pos: 0.69 → 0.94`)
   - (`phys_layer 0` shows a similar surface-token shift: `dev = 0.687–0.692` vs `swap = 0.656–0.859`, `canon = 0.344`, `redact` confident hallucination = `100.0%`.)

---

## 3. Execution Notes (Zero Deferred Items for `H3`)
- Earlier GPU attempt (`h3_cue_ablated_farm_and_extract.py`) cleanly refused collision at `check_lease_and_vram(require_idle=True)` (`2575.0 MiB > 300.0 MiB`) to protect host process `PID 2056` (`aleph-rco-01`). All 3 arms were subsequently completed cleanly via [h3_cpu_extract_polarity_swap.py](h3_cpu_extract_polarity_swap.py) (`0 MiB` GPU VRAM, `weights_unchanged = True`, `stock_qwen08b: 575.13s`, `30m_q1_ord: 717.52s`, `30m_q2_ord: 763.21s`).
- `h2d_basil_3x3_xstep_matrix` inside `h2_basil_qwen_ctx_ablations.json` remains flagged as step-confounded (`W1_last bs=32` vs `W16 bs=16`); no unconfounded `W=16` advantage exists on Basil-1B or Qwen.

## 4. Qualified Facts vs Negative Findings vs Unresolved Hypotheses
- **Qualified facts:** (1) Matched-step `W=1` visit-only coda matches `W=16` on Basil-1B and Qwen (`bs` confound fully reproduces PR `#453`'s reported gain). (2) `mean_pool_visit_attn` genuinely destroys final-token reconstruction (`−0.2024 R²` vs `full_causal`). (3) `PrimeEnv` `4p` probes genuinely compute the underlying numeric/evidence predicate above `embed_tokens` (`0.5000`), TF-IDF (`+0.11..+0.12`, `p < 0.0015`), and `phys_layer 0` (`+0.170..+0.179`, `p = 0.0`), confirmed by `cf_numeric_flip = 0.9062–0.9219` / `0.9756–0.9912` AUROC.
- **Negative findings:** (1) PR `#453`'s Basil-1B & Qwen `W=16` contextual-coda advantage does NOT survive matched optimizer steps or zero-prefix controls. (2) `Stagecraft` `C1/C2/C3` are trivially solvable by surface TF-IDF (`1.0000`). (3) All 3 arms' `4p` probes (`Q1: 0.0312/0.0157`, `Stock: 0.2344/0.2275`, `Q2: 0.4375/0.2382`) **and** all 3 frozen models' own `ACTIVE − VOID` logits (`0.0%` flipped, `Q2 AUROC = 0.0000`) fail `swap_rule_polarity`, and `4p` probes hallucinate confidently on `redact_decisive_unk` (`40.6%–87.5%`). (4) `PrimeEnv` `symbolic_reasoning` stays at chance under linear probes.
- **Unresolved hypotheses:** (1) Whether training probes and/or fine-tuning with balanced normal + inverted rule polarity separates predicate computation from polarity-binding failure in `0.8B` models (use `seed` stride coprime to `4`, e.g. parity independent of `task`, so subtasks are balanced). (2) Whether Basil-1B `W=1` vs `W=16` diverges under larger `N_train >> 128` or explicit cross-token training objectives.
