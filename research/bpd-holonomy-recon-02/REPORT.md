# BPD-HOLONOMY-RECON-02 — Independent Reconstruction, Astra Reconciliation, and Frozen Qualification

## 1. Executive Summary & Provenance Audit

`BPD-HOLONOMY-RECON-02` independently reconstructs INT-4's quad-cycle polar holonomy pilot from immutable data-farm receipts, SHA-256-verified frozen checkpoints, and local activation banks; reconciles it with Astra's `KDV-HOLONOMY-01` negative transformer findings (`0/660` eligible squares); qualifies rank-4 and rank-8 holonomy under frozen July *Lineage Before Holonomy* gates; and prospectively tests Astra's near-degenerate support-spectrum sampling hypothesis under fixed evaluation budgets.

### 1.1 Pinned References & Source-Pin Addendum

| Pin | Repository / Artifact | Verified Commit / SHA-256 | Role & Provenance Status |
| :--- | :--- | :--- | :--- |
| **July Paper** | *Lineage Before Holonomy* v0.2.0 | `SHA-256 116ebc98f3aa8b1d106a1873e25c8f54f2d432074509c0f8e713bc7d83689ba3` | Canonical polar transport, lineage, reflection, and noise-null convention |
| **RSITopology core** | `MoralityLabAI/RSITopology` | `1490351216907dcced264e1ab088b263fe8ff270` | Reference `holonomy.py`, `holonomy_causal.py`, orientation-liveness amendment |
| **Astra KDV-01 (banked)** | `MoralityLabAI/RSITopology` PR #12 (`research/kdv-holonomy-01`) | `61d2ba6f2c1382ef2d4ad764c0fc078974d21885` (local parity: `244fef6b1bb98c1058a58f2caf59efa37e11ef25`) | All 23 code/doc/Lean files match local `244fef6` byte-for-byte; `banks.json`/`controls.json`/`pinned.json` are JSON-identical (LF vs CRLF only). No `kdv-holonomy-02` branch exists yet on `RSITopology`; newer KDV-02 work remains local untracked `outputs/higher/{families.py, families.json, test_families.py}` (hashes logged in `receipts/reproducible_receipt.json`). |
| **BPD PR #476 / #477** | `MoralityLabAI/BPD` | `41971faadb0414d92f18a10e62e092a49a351e2f` / `b981a86046de76f0ebfa931cc6a257aa907020be` | NB43 selective EBR control & positive isotropic EBR causal intervention pairs (`CentiBeige`) |
| **BAE-CORPUS-01 / -02** | `MoralityLabAI/BPD` PR #453 / #472 | `2fec7ecc9a2131854a8409062e15a5d9c45b1536` / `50687f5bcc6ebf047483e0343cc58d5b0e9d1291` | Immutable counterfactual quad generator & checkpoint schedule pins |
| **INT-4 BPD export** | `MoralityLabAI/BPD` `chats/chat_thread_export.md` | `a0861ec6ba4acfa0575c9ec7f3b63da510c46c28` | Earlier `prime-agent` session (`GLN-SHTUKAS-ATG-01` → `beholder_bluedot_campaign_01` / `AFFINECAL`); **0 occurrences** of INT-4's newer quad-holonomy pilot (`5.87 pp`, rank-4/8, Procrustes, reconstruction error). |
| **Preceding Beholder experiment** | `MoralityLabAI/BPD` `beholder_bluedot_campaign_01/AFFINECAL.md` | `6868b3c08f1f413098a59a71839324bbc5a07390` | Separate preceding Beholder per-visit affine calibrator negative on NB43 last-visit (raw SSE acc `0.6471` / AUROC `0.8579` vs affine `0.5882` / `0.8395`). **Strictly isolated and not conflated** with the quad-holonomy reconstruction experiment. |
| **INT-4 Ω export** | `patrickdugan/TranscendgramReals` `research/TGR-IRRCOMP-01/session_log_scrubbed.jsonl` | `73e72c66aff9541f91a7c0c33d9fc63ee6b78103` | `TGR-IRRCOMP-01` Ω session (`1,712` entries, 2026-12-28 to 2026-12-30); **0 occurrences** of holonomy, Procrustes, KdV, Beholder, or reconstruction error. |

**Explicit Missing-Provenance Disclosure:** The newer INT-4 quad-holonomy pilot (`stock Qwen0.8B`, 256 quads × 7 visits, rank 4/8, reported `+5.87 pp` vs `+0.8 pp`, omitting reconstruction error) exists only in the unbanked external transcript summary and is absent from committed exports `a0861ec6`, `6868b3c0`, and `73e72c66`; its original local staging path is absent from this host. Accordingly, all data, models, and metrics below are independently reconstructed from the immutable `BAE-CORPUS-01` data-farm generator (bit-exact SHA-256 verified against `shard_manifest.json`), bit-exact frozen checkpoints, and local activation banks (`Centipede NB43`, `Inky`, `CentiBeige`, and Basil dual-clock captures).

### 1.2 Frozen Checkpoint Verification (100% `pre == post` SHA-256 Unchanged)

| Model Arm | Revision | Bytes | Verified SHA-256 | Extracted Quads (Plays) | VJP Coverage | Causal Patch Quads |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `stock_qwen08b` | `Qwen/Qwen3.5-0.8B@2fc06364` | 1,746,942,600 | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | 256 tr + 96 cal + 128 dv (**480 / 1,920**) | 100% (7 visits) | 80 (32 tr / 16 cal / 32 dv) |
| `30m_q1_ord` | `gimme:QWEN-GIMME-02/30M/Q1_ord_step610` | 1,504,827,520 | `00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d` | 48 tr + 48 dv (**96 / 384**) | 100% (8 visits) | 32 (16 tr / 16 dv) |
| `30m_q2_ord` | `gimme:QWEN-GIMME-02/30M/Q2_ord_step610` | 1,504,827,520 | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` | 48 tr + 48 dv (**96 / 384**) | 100% (8 visits) | 32 (16 tr / 16 dv) |
| `basil_1b` | `hf:Rhine-AI/basil-1b@4a6f256d` | 2,000,519,952 | `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92` | 24 tr + 24 dv (**48 / 192**) | 100% (`t=0.50`, 6 sites) | 32 (16 tr / 16 dv) |

All extraction and analysis ran strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), `$0` paid compute, zero new neural training, zero interference with active GPU/NPU leases, and **`sealed_reads = 0`** enforced by `SealedReserveFirewall`.

---

## 2. Task 1 — Counterfactual Quad Reconstruction, Verifier Audit, and Behavioral Breakdown

### 2.1 Immutable `BAE-CORPUS-01` Verifier & Join Audit

Rebuilding `train.jsonl` (`3ae61b2e...`), `cal.jsonl` (`a1e7a117...`), and `dev.jsonl` (`112ae120...`) from the deterministic `BAE-CORPUS-01` generator yields exact SHA-256 parity with `shard_manifest.json`, **0/1,952 verifier mismatches**, and **0 overlaps** across `train`/`cal`/`dev` on `root_id`, `seed`, or normalized prompt text (`all_disjoint = true`).

Crucially, programmatic verification exposes **13.7% constant-label polarity edges** that must be excluded before counting true label-flip edges:

| Split | Complete Quads | Decoys | Polarity Edges Total | Verified Label-Change (`A↔V` / Other) | Constant-Label Polarity Excluded | Rewrite Edges Label-Preserved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 256 | 0 | 512 | **442** (422 / 20) | **70** (`64` `C4_redacted`, `6` `symbolic_reasoning` parity collisions) | **512 / 512** (100.0%) |
| `cal` | 96 | 0 | 192 | **164** (156 / 8) | **28** (`24` `C4_redacted`, `4` `symbolic_reasoning`) | **192 / 192** (100.0%) |
| `dev` | 128 | 32 | 256 | **224** (214 / 10) | **32** (`32` `C4_redacted`) | **256 / 256** (100.0%) |

### 2.2 Behavioral Separation (Correct Semantic Flips vs Arbitrary / No Flips vs Rewrite Drift)

| Model Arm (Split) | Terminal Slot Acc | `correct_semantic_flip` | `no_output_flip` | `arbitrary_or_partial_flip` | `reversed_output_flip` | `excluded_const_label` | Rewrite `spurious_flip` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_qwen08b` (`train`, 256q) | 46.97% | **0 / 442** | **442** | 0 | 0 | 70 | **47 / 512 (9.2%)** |
| `30m_q1_ord` (`train`, 48q) | 60.42% | **12 / 82** | 68 | 2 | 0 | 14 | **22 / 96 (22.9%)** |
| `30m_q2_ord` (`train`, 48q) | 56.25% | **0 / 82** | 65 | 17 | 0 | 14 | **5 / 96 (5.2%)** |
| `basil_1b` (`train`, 24q) | 42.71% | **1 / 42** | 41 | 0 | 0 | 6 | **1 / 48 (2.1%)** |
| `basil_1b` (`dev`, 24q) | 39.58% | **0 / 42** | 42 | 0 | 0 | 6 | **0 / 48 (0.0%)** |
| `Centipede NB43` (`train`, 500q) | — | **646 / 1,000** | 354 | 0 | 0 | 0 | **152 / 1,000 (15.2%)** |
| `Centipede NB43` (`dev`, 100q) | — | **124 / 200** | 76 | 0 | 0 | 0 | **36 / 200 (18.0%)** |

**Key Finding:** Stock Qwen3.5-0.8B — INT-4's pilot target — produces **zero (`0/442`)** discrete correct semantic flips on `train` while spuriously flipping `47/512` (`9.2%`) label-preserving rewrites. Any regression target on `stock_qwen08b` polarity edges measures sub-threshold continuous logit wobble, never discrete semantic decision changes.

---

## 3. Task 2 — July Holonomy Implementation, Synthetic Fixtures, and Causal Reconstruction Audit

### 3.1 Exact Parity on Synthetic Flat/Curved, Higher-Rank, and Reflection Fixtures

`src/holonomy_core.py` reimplements July polar transport ($Q = U V^\top$ from $\text{SVD}(B_b^\top B_a)$), loop composition, canonical $SO(r)$ rotation angles, orientation-liveness ($\sum_e \arccos(\prod_i \sigma_i^{(e)}) \ge \pi$), reflection suppression ($\det H < 0 \implies$ canonical angles suppressed), and an exact Bartlett-Wishart matched flat noise null (verified in distribution against brute-force QR tangent resampling in `tests/test_holonomy_recon_02.py`):

- **July matched $Gr(2,4)$ flat vs curved**: `min_edge_retention = 0.9900332889` (`abs_err = 0.0` vs RSITopology `1490351`); flat angle `0.000000°`, curved angle `62.1727°` (signed return `0.466809`, exact July match).
- **Area vs perimeter scaling**: curved angle vs area $R^2 = 0.999975$ (slope `83.838`); flat noise variance vs perimeter slope `0.00108`.
- **Rank-4 / Rank-8 controls**: random $O(r)$ gauge covariance error `< 1e-14`, path reversal error `< 3e-15`, Möbius reflection fixture yields `det = -1.0`, `orientation_reversing = True`, `liveness = live_reversing`, `canonical_angles_suppressed = True`.

### 3.2 Independent Geometric, VJP, and Genuine Causal Counterfactual Reconstruction Audit

For every extracted arm, we audited (a) token-window geometric reconstruction (`residual_energy_frac`, `NMSE`, spectral gap $\sigma_r/\sigma_{r+1}$, split-half stability diagnostic), (b) exact PyTorch VJP costate energy captured inside the rank-4/8 frame ($\|U_r^\top g_v\|_2^2 / \|g_v\|_2^2$), and (c) **genuine nonlinear causal activation patching** of the counterfactual shift $d_{\text{cf}} = h_{\text{last}}(\text{orig\_unsat}) - h_{\text{last}}(\text{orig\_sat})$ at the intervention visit (`v12` Qwen, `v19` 30M Q1/Q2, `site 1 / t=0.50` Basil) decomposed into $P_r d_{\text{cf}}$ vs $(I - P_r) d_{\text{cf}}$:

| Model Arm (Split) | Exact VJP Verification (`r` / sign / ratio) | Rank | Geom NMSE | Spectral Gap $\sigma_r/\sigma_{r+1}$ | Split-Half Diag (`p50`) | VJP Energy in Frame | $d_{\text{cf}}$ Energy in Frame | Causal Patch `proj` $R^2$ (`r`) | Causal Patch `orth` $R^2$ (`r`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_qwen08b` (`train`, 32p) | `0.951` / `100%` / `1.080` | 4 | 0.4211 | 1.074 | 0.0170 | **1.03%** | **2.49%** | **0.104** (`0.326`) | **0.848** (`0.923`) |
| `stock_qwen08b` (`train`, 32p) | `0.951` / `100%` / `1.080` | 8 | 0.1888 | 1.085 | 0.0056 | **1.70%** | **3.42%** | **0.228** (`0.479`) | **0.822** (`0.924`) |
| `30m_q1_ord` (`train`, 16p) | `0.985` / `100%` / `1.064` | 4 | 0.4318 | 1.049 | 0.0038 | **1.51%** | **3.46%** | **-0.058** (`0.477`) | **0.172** (`0.584`) |
| `30m_q1_ord` (`train`, 16p) | `0.985` / `100%` / `1.064` | 8 | 0.1844 | 1.076 | 0.0033 | **2.26%** | **4.48%** | **-0.799** (`0.202`) | **0.013** (`0.621`) |
| `30m_q2_ord` (`train`, 16p) | `0.980` / `100%` / `1.008` | 4 | 0.4434 | 1.059 | 0.0027 | **1.06%** | **3.48%** | **0.035** (`0.240`) | **0.522** (`0.738`) |
| `30m_q2_ord` (`train`, 16p) | `0.980` / `100%` / `1.008` | 8 | 0.1963 | 1.071 | 0.0131 | **1.93%** | **6.26%** | **0.335** (`0.612`) | **0.615** (`0.788`) |
| `basil_1b` (`dev`, 16p) | exact autograd `t=0.50` | 4 | 0.409 | 1.06 | 0.001 | **0.28%** | **8.02%** | **0.246** (`0.501`) | **0.719** (`0.892`) |
| `basil_1b` (`dev`, 16p) | exact autograd `t=0.50` | 8 | 0.180 | 1.050 | 0.0005 | **0.69%** | **9.46%** | **0.053** (`0.306`) | **0.453** (`0.698`) |

**Key Finding:** Our exact PyTorch VJPs predict genuine finite causal tail margin shifts with `r = 0.951–0.985` and `100%` sign agreement. Yet **>97.7% of exact VJP energy** and **90%–97.5% of the actual counterfactual shift energy** lie **orthogonal** to the centered rank-4/8 token-window frames; in `stock_qwen08b`, the orthogonal complement carries **`82%–85%`** of the causal counterfactual margin variance (`r = 0.923–0.924`). Similarly, on `CentiBeige`, `71.3%–72.0%` of the ambient 3072D activation energy sits outside the 32D wire subspace (`Pythagoras 68B` sidecar) before even projecting to rank 4/8.

---

## 4. Task 3 — Corrected Four-Control Regressions & INT-4 Pilot Forensics

All regressions compare `baseline` vs `baseline + holonomy` on identical rows, identical `GroupKFold(root_id)` / root-disjoint train→test splits, identical `StandardScaler + OneHotEncoder + Ridge(alpha=1.0)` (verified `< 1e-15` exact parity with `scikit-learn`), paired root-cluster bootstrap (`n=2048`), and seeded root-permuted holonomy feature nulls (`n=64`).

### 4.1 `stock_qwen08b` (Exact INT-4 Pilot Scale: 256 Train + 96 Cal + 128 Dev Quads × 7 Visits)

| Target & Specification (Centered Frames) | Rank | Split | Base $R^2$ | Aug $R^2$ | $\Delta R^2$ (pp) | Rel SSE Red (pp) | 95% Root Boot CI (pp) | Perm $p$ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Polarity `|Δm_final|` — Full 4 Controls (w/ actual VJP)** | 4 | Train OOF (256q) | 0.7884 | 0.7900 | **+0.151** | +0.716 | `[+0.22, +1.20]` | 0.015 |
| **Polarity `|Δm_final|` — Full 4 Controls (w/ actual VJP)** | 4 | Train → Dev (128q) | 0.6484 | 0.6505 | **+0.210** | +0.598 | `[+0.07, +1.24]` | 0.015 |
| **Rewrite `|Δm_final|` — Full 4 Controls (Control)** | 4 | Train → Dev (128q) | 0.7342 | 0.7356 | **+0.142** | +0.536 | `[+0.12, +0.97]` | 0.015 |
| **Polarity `|Δm_final|` — Full 4 Controls (w/ actual VJP)** | 8 | Train OOF (256q) | 0.8032 | 0.8053 | **+0.209** | +1.062 | `[-0.65, +2.48]` | 0.031 |
| **Polarity `|Δm_final|` — Full 4 Controls (w/ actual VJP)** | 8 | Train → Dev (128q) | 0.6656 | 0.6639 | **-0.172** | **-0.515** | `[-1.23, +0.40]` | **0.877** |
| **Rewrite `|Δm_final|` — Full 4 Controls (Control)** | 8 | Train OOF (256q) | 0.7560 | 0.7721 | **+1.613** | **+6.612** | `[+5.10, +8.01]` | 0.015 |
| **Rewrite `|Δm_final|` — Full 4 Controls (Control)** | 8 | Train → Dev (128q) | 0.7595 | 0.7730 | **+1.352** | **+5.619** | `[+3.64, +7.51]` | 0.015 |
| **Polarity `|Δm_visit_step|` — Full 4 Controls** | 4 | Train OOF (256q) | 0.7482 | 0.7479 | **-0.023** | **-0.093** | `[-1.39, +1.13]` | **0.338** |
| **Rewrite `|Δm_visit_step|` — Full 4 Controls** | 8 | Train OOF (256q) | 0.5312 | 0.5601 | **+2.884** | **+6.153** | `[+4.18, +8.05]` | 0.015 |
| **SEPARATE EMPIRICAL TRANSITION PROXY ARM (no VJP)** | 8 | Train OOF (256q) | **0.2220** | **0.3414** | **+11.941** | **+15.348** | `[+9.13, +20.06]` | 0.015 |
| **Forensic: `correct_sem_shift` (unsigned VJP only)** | 8 | Train → Dev (128q) | 0.4129 | 0.4802 | +6.728 | +11.460 | `[+1.98, +18.64]` | 0.015 |
| **Forensic: `+ signed actual VJP`** | 8 | Train → Dev (128q) | 0.7110 | 0.7129 | **+0.186** | +0.643 | `[-0.41, +1.70]` | 0.031 |
| **Forensic: `+ signed VJP + seq_len_diff + subtask`** | 4 | Train → Dev (128q) | 0.8037 | 0.8037 | **+0.000** | **+0.002** | `[-0.36, +0.36]` | **0.400** |
| **Forensic: `+ signed VJP + seq_len_diff + subtask`** | 8 | Train → Dev (128q) | 0.8009 | 0.8013 | **+0.037** | **+0.188** | `[-0.22, +0.71]` | **0.200** |
| **Forensic: Equal-Length Pairs Only (`seq_len_diff==0`, +signed VJP)** | 8 | Train → Dev (98q) | 0.6440 | 0.6412 | **-0.280** | **-0.785** | `[-2.47, +1.07]` | **0.908** |
| **Family-Disjoint: `stagecraft → prime_env` (4 controls)** | 4 / 8 | Cross-family | -52.05 / -65.79 | -52.26 / -149.46 | **-21.2 / -8367.9** | **-0.40 / -125.3** | negative / blows up | 0.80 / 0.40 |
| **Admitted `within_visit_4slot` (4-ctrl + len_diff + subtask)** | 4 / 8 | Train → Dev | 0.7459 / 0.8974 | 0.7469 / 0.8964 | **+0.094 / -0.102** | **+0.37 / -1.00** | `[-0.23, 1.17]` / `[-5.45, 3.19]` | **0.185 / 0.815** |
| **Admitted `within_visit_4slot` Rewrite Drift (4-ctrl)** | 4 / 8 | Train → Dev | 0.7238 / 0.8832 | 0.7666 / 0.8943 | **+4.278 / +1.104** | **+15.49 / +9.46** | `[+8.43, 21.67]` / `[+2.27, 16.67]` | 0.015 |

**Forensic Diagnosis of INT-4's `+5.87 pp` Claim:**
1. **No VJP / Weak Linear Control**: Dropping actual neural VJP in favor of a fitted empirical transition proxy collapses `baseR2` from `0.8032 → 0.2220` and inflates apparent rank-8 holonomy lift to **`+11.941 pp`** (`+15.35%` relative SSE). Similarly, failing to sign VJP on gold-directed shifts produces `+6.73 pp`, which drops **36×** to `+0.186 pp` (`CI95=[-0.41, +1.70]`) once signed actual VJP is included.
2. **Sliding-Window Token-Length Shift Artifact (`seq_len_diff`)**: On `stock_qwen08b`, `17.6%` of polarity pairs differ in prompt token count; shifting the 16-token sliding window amplifies mean rank-8 `hol_identity_loss` **47×** (`0.000042` on equal-length pairs vs `0.001974` on mismatched-length pairs). Controlling for `signed_VJP + seq_len_diff + subtask` or restricting to equal-length pairs drives lift to **`+0.000 to +0.037 pp`** (`p = 0.20–0.40`) / **`-0.280 pp`** (`p = 0.908`).
3. **Rewrite Drift Exceeds Polarity Lift**: At rank 8, label-preserving rewrites show **`+1.613 pp` train / `+1.352 pp` dev / `+1.416 pp` cal** (`relSSE +5.6%–6.6%`) versus **`+0.209 pp` train / `-0.172 pp` dev** on verified polarity edges — the exact opposite of INT-4's claimed `+5.87 pp` vs `+0.8 pp` selectivity.
4. **Reconstruction Error Omission Bias**: Across `stock_qwen08b` rewrite drift (`+1.61 pp → +2.50 pp` on `|Δm_final|`, `+2.88 pp → +4.72 pp` on `|Δm_visit_step|`, `+0.77 pp → +2.56 pp` on spurious rewrite flips) and `CentiBeige` causal EBR cycles (`-0.218 pp → +0.395 pp` at r4, `+0.675 pp → +1.570 pp` at r8), omitting reconstruction error systematically degrades `baseR2` and transfers variance onto ungated holonomy features.

### 4.2 Cross-Model Four-Control Comparison (`30m_q1_ord`, `30m_q2_ord`, `basil_1b`, `CentiBeige`)

| Model Arm | Rank | Held-Out Polarity `|Δm_final|` $\Delta R^2$ (`p_perm`) | Held-Out `correct_sem_shift` w/ Signed VJP + Len + Subtask (`p_perm`) | Held-Out Rewrite `|Δm_final|` $\Delta R^2$ (`p_perm`) | Held-Out Physical Within-Forward $\Delta R^2$ (`p_perm`) | Frozen Lineage Admission (`polarity_verified` @ 0.90 / 0.95) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| `stock_qwen08b` | 4 | `+0.210 pp` (`0.015`) | **`+0.000 pp`** (`0.400`) | `+0.142 pp` (`0.015`) | `+0.935 pp` (`0.015`) | **0 / 1,344** / **0 / 1,344** (DORMANT) |
| `stock_qwen08b` | 8 | **`-0.172 pp`** (`0.877`) | **`+0.037 pp`** (`0.200`) | `+1.352 pp` (`0.015`) | `+1.736 pp` (`0.015`) | **0 / 1,344** / **0 / 1,344** (DORMANT) |
| `30m_q1_ord` | 4 | `+0.056 pp` (`0.046`, CI spans 0) | **`-0.001 pp`** (`0.246`) | `-0.004 pp` (`0.277`) | `+0.646 pp` (`0.015`) | **0 / 588** / **0 / 588** (DORMANT) |
| `30m_q1_ord` | 8 | `+0.009 pp` (`0.154`) | `+0.074 pp` (`0.015`, CI spans 0) | `+0.268 pp` (`0.031`) | `+0.302 pp` (`0.015`, CI spans 0) | **0 / 588** / **0 / 588** (DORMANT) |
| `30m_q2_ord` | 4 | **`-0.005 pp`** (`0.277`) | **`-0.007 pp`** (`0.492`) | `+0.013 pp` (`0.231`) | `+0.777 pp` (`0.015`) | **0 / 588** / **0 / 588** (DORMANT) |
| `30m_q2_ord` | 8 | `+0.272 pp` (`0.015`; train `-8.20 pp`!) | **`-0.224 pp`** (`0.892`) | `+0.083 pp` (`0.154`) | `+0.340 pp` (`0.046`, CI spans 0) | **0 / 588** / **0 / 588** (DORMANT) |
| `basil_1b` | 4 | **`-5.959 pp`** (`0.785`) | `+11.361 pp` (`baseR2=-0.64`, CI spans 0) | `-6.833 pp` (`0.585`) | **`-0.374 pp`** (`0.492`) | 18 / 210 (`8.6%`) / 1 / 210 (`0.5%`) |
| `basil_1b` | 8 | **`-2.538 pp`** (`0.723`) | **`-4.336 pp`** (`0.708`) | `-6.130 pp` (`0.462`) | **`-2.034 pp`** (`0.862`) | **0 / 210** / **0 / 210** (DORMANT) |
| `CentiBeige` (proxy arm) | 4 | Causal EBR: **`-0.218 pp`** (`0.708`) | Fam-disjoint EBR: **`-2.273 pp`** (`0.938`) | Pass-0 zero ctrl: `1.11e-15` | `+1.635 pp` (`0/6,115` adm) | **0 / 3,669** / **0 / 3,669** (DORMANT) |
| `CentiBeige` (proxy arm) | 8 | Causal EBR: `+0.675 pp` (CI spans 0) | Fam-disjoint EBR: **`-2.836 pp`** (`1.000`) | Pass-0 zero ctrl: `1.33e-15` | **`+0.071 pp`** (`0.138`) | **0 / 3,669** / **0 / 3,669** (DORMANT) |

---

## 5. Tasks 4 & 5 — Frozen Certificate Gates, Nanbeige / CentiBeige Banks, and Astra `0/660` Reconciliation

### 5.1 Bit-Exact Replication & Decomposition of Astra KDV-HOLONOMY-01 (`0/660`)

| Bank | Total Squares | Supported ($\sigma_2/\sigma_1 \ge 0.01$) | Admitted @ 0.95 | Admitted @ 0.90 | Max Worst-Edge Ret | Median $\sigma_1^2$ (Mean Axis) | Median $\sigma_2^2$ (Contrast Axis) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Centipede NB43 dev` | 500 | 480 | **0** | **0** | **0.081048** (Astra: `0.0810`) | 0.7218 (`cos²=0.674`) | **0.0237** (`cos²=0.022`) | **DORMANT** |
| `Inky dev` | 160 | 160 | **0** | **0** | **0.004534** (Astra: `0.0045`) | 0.6658 (`cos²=0.663`) | **0.0019** (`cos²=0.002`) | **DORMANT** |
| **Combined Astra Dev** | **660** | **640** | **0 / 660** | **0 / 660** | **0.081048** | — | — | **EXACT REPLICATION** |
| `Centipede NB43 train` | 2,500 | 2,388 | **0** | **0** | 0.108346 | 0.7250 | 0.0246 | **DORMANT** |
| `Inky train` | 320 | 318 | **0** | **0** | 0.007590 | 0.6154 | 0.0018 | **DORMANT** |
| `stock_qwen08b` (tr / dv) | 1,536 / 768 | 832 / 432 | **0 / 0** | **0 / 0** | 0.4428 / 0.4443 | — | — | **DORMANT** |
| `30m_q1_ord` (tr / dv) | 336 / 336 | 161 / 194 | **0 / 0** | **0 / 0** | 0.6991 / 0.7180 | — | — | **DORMANT** |
| `30m_q2_ord` (tr / dv) | 336 / 336 | 179 / 190 | **0 / 0** | **0 / 0** | 0.5935 / 0.5813 | — | — | **DORMANT** |
| `basil_1b` (tr / dv) | 120 / 120 | 21 / 13 | **0 / 0** | **0 / 0** | 0.1532 / 0.3844 | — | — | **DORMANT** |

### 5.2 Cohort-Pooled Rank-4/8 (`Centipede NB43`, `Inky`, `Basil Dual-Clock`) & `CentiBeige` Streaming Foundry

- **Cohort-pooled rank-4/8 on `Centipede NB43` (500 train / 100 dev roots) and `Inky` (64 / 32 roots)**: **`0/6`** within-visit 4-slot, **`0/5`** polarity-visit, and **`0/5`** rewrite-visit cycles admitted across every split and rank (`max_ret <= 0.0820`, `med_ret < 0.001`).
- **Pre-extracted `Basil-1B` dual-clock 2D `(diffusion_step s, loop_visit v)` lattice (`cal_96`, `dev_seen_72`, fresh unseen families `dev_unseen_72`)**: **`0/150`** plaquettes admitted at `0.90` or `0.95` across all splits and ranks (`max_ret = 0.691–0.821` r4, `0.067–0.388` r8; `med_ret = 0.0003–0.0256`).
- **`CentiBeige` streaming foundry (`24` frozen shards, `2,446` trajectories = `1,223` exact identical-prompt Vanilla vs BPD #477 EBR pairs across `8` prompt-template families, strictly separating physical within-forward paths from cross-condition causal intervention cycles)**:
  - **Real-Model Pass-0 Exact Zero-Holonomy Control**: Across all `2,446` Pass-0 cycles (`v0→v1`, `v1→v2`, where Vanilla and EBR are bit-identical), `max_abs_identity_loss = 1.11e-15` (r4) and `1.33e-15` (r8).
  - **Physical within-forward paths (`6,115` cycles)**: **`0/6,115`** admitted (`med_ret = 0.0030` r4, `0.0009` r8); observed mean `identity_loss` (`0.456` r4, `0.428` r8) is strictly **below** the retention-matched flat noise null p95 (`0.619` r4, `0.621` r8); `42.5%–48.6%` are `live_reversing` ($\det H = -1$).
  - **Cross-condition causal Vanilla-vs-EBR cycles (`3,669` post-EBR cycles)**: **`0/3,669`** admitted (`med_ret = 0.0093` r4, `0.0024` r8); observed `identity_loss` (`0.080` r4, `0.095` r8) is strictly **below** matched null p95 (`0.403` / `0.525`). Restoring reconstruction error turns ungated held-out lift negative at rank 4 (`-0.218 pp`, `p=0.708`, vs `+0.395 pp` omitting recon error) and family-disjoint lift strongly negative (`-2.273 pp` r4, `-2.836 pp` r8). (Because `CentiBeige` shards do not store neural VJPs, the fitted 32D affine transition map is explicitly labeled `SEPARATE_EMPIRICAL_TRANSITION_PROXY_ARM`.)

### 5.3 Exact Reconciliation of Graph, Support, and Sampling Differences

Why did Astra get `0/660` (`max_ret = 0.081`) while `stock_qwen08b` within-visit 4-slot squares reach `max_ret = 0.972` (`754/1,547` admitted)?
1. **Support construction (last-token contrast plane vs 16-token contextual window)**: Astra forms a rank-2 span from two last-token vectors (`h_sat`, `h_unsat`) whose 2nd singular direction (`h_unsat - h_sat`) rotates >81° across every edge ($\sigma_2^2 = 0.024$). A 16-token contextual window shares 15+ nearly identical prompt tokens horizontally across counterfactual slots, boosting horizontal cross-condition retention to `0.90–0.998`.
2. **Graph edges (layer-crossing vs fixed-visit)**: As soon as a cycle includes *any* vertical layer-transition edge (`v → v+1`) — whether in Astra's visit squares, INT-4's polarity-visit rectangles, physical within-forward paths, or Basil dual-clock plaquettes — discrete transformer layer transitions drop vertical retention below `0.90` (`0.33–0.68` median on Qwen0.8B/30M, `0/2,652` and `0/1,344` admitted on Qwen0.8B!).
3. **Zero curvature when fixed-visit lineage succeeds**: Removing vertical layer edges (within-visit 4-slot squares) restores retention above `0.90` (`48.7%` admitted on Qwen0.8B), but the resulting loops are nearly flat (`identity_loss = 0.0000–0.0013`), `99.0%` `orientation_forced_positive`, and carry zero incremental semantic prediction (`-0.102 pp`, `p=0.815`) beyond full controls + length/subtask.

---

## 6. Task 6 — Prospective Multiscale Near-Degenerate Support-Spectrum Test

Borrowing Astra's multiscale observation strictly as a prospective sampling hypothesis (with **zero** inference of intrinsic KdV geometry or integer structure from neural activations):

### 6.1 Part A — Planted Synthetic Curved vs Planted Flat Control under Fixed Node Budget ($B = N \times K = 256$)

| Rank | Spectral Gap $\delta$ | Coarse $N=4, K=64$ (Curved / Flat Angle, Ret) | Refined $N=32, K=8$ (Curved / Flat Angle, Ret) | Verdict under Fixed Budget $B=256$ |
| ---: | ---: | :--- | :--- | :--- |
| 4 | **0.500** (well-separated) | `0.9°±0.5°` (MAE `72.5°`) / `5.3°±2.1°`, ret `0.537` | **`72.1°±1.9°` (MAE `1.7°`, true `73.4°`)** / **`3.7°±1.6°`**, ret `0.846` | **Finer $N$ rescues discretization & keeps flat control flat** |
| 4 | **0.200** (moderate-small) | `23.5°±50.9°` / `33.9°±48.6°`, ret `0.154` | `100.4°±49.6°` / **`80.7°±82.7°`**, ret `0.053` (`N=64`: `0.006`, flat `143.3°`) | **Finer $N$ worsens retention & explodes flat false positives** |
| 4 | **0.080** (near-degenerate) | `69.4°±76.0°` / `87.3°±75.7°`, ret `0.028` | `114.4°±36.1°` / `109.2°±75.7°`, ret `0.001` | **Statistical eigenbasis mixing defeats path refinement** |
| 4 | **0.020** (near-degenerate) | `101.0°±80.2°` / `95.0°±74.7°`, ret `0.017` | `148.5°±44.2°` / `125.9°±51.5°`, ret `0.000` (`N=64`: flat `167.0°`) | **Total collapse on both curved and flat control** |
| 8 | **0.500** (well-separated) | `2.2°±0.8°` (MAE `71.2°`) / `8.8°±3.5°`, ret `0.504` | **`71.8°±2.3°` (MAE `2.2°`)** / **`6.8°±1.1°`**, ret `0.786` | **Finer $N$ rescues discretization only at large $\delta$** |
| 8 | **0.080 / 0.020** | ret `0.017 / 0.007`, flat `96.3° / 109.4°` | ret `0.000 / 0.000`, flat `156.3° / 147.2°` | **Path refinement hurts when $\delta \ll 1/\sqrt{n}$** |

### 6.2 Part B — Prospective Neural Test on 16 Fresh Equal-Length `stock_qwen08b` `dev` Quads (Fixed Budget = 80 Forward Passes)

- **B1 (Visit-Stride Refinement, `v11 → v15` vs `v11 → v12 → v13 → v14 → v15`)**: At rank 8 (`med_gap = 1.104`), refining stride improves `min_edge_retention` from `0.189 → 0.515` (`0.495` near-degenerate vs `0.533` well-separated), yet achieves **`0/16` admitted at 0.90** because discrete layers cannot be subdivided below 1 layer; at rank 4 (`med_gap = 1.112`), refining stride actually *lowers* worst-edge retention (`0.287 → 0.165`) due to a steep single intermediate hybrid layer transition.
- **B2 (Horizontal Embedding Interpolation $E(\alpha) = (1-\alpha)E_{\text{sat}} + \alpha E_{\text{unsat}}$, $M \in \{1, 2, 4\}$ on `v11→v12`)**: Horizontal retention is already `0.996–0.999`, while vertical single-layer retention stays stuck at **`0.678` (r4) / `0.685` (r8)** across all $M \in \{1, 2, 4\}$ (`0/16` admitted; median holonomy `0.157°` r4 / `0.313°` r8). The exact flat retracing control is `< 1.6e-15`, while the finite-sample 16-token bootstrap flat control collapses to `min_ret = 0.0033 → 0.00027` (`angle = 51° → 145°` r4, `141° → 170°` r8), confirming that near-degenerate finite-window estimation jitter dominates path subdivision.

---

## 7. Representative Failure Cases (`receipts/failure_cases.json`)

1. **Constant-label polarity contamination (`pe_train_1110020`, `prime_env_v1/symbolic_reasoning`; `sc_train_1100004`, `C4_redacted_unobservable`)**: Polarity slot pairs carry identical ground-truth labels (`ACTIVE == ACTIVE` via modular parity collision, or `UNKNOWN == UNKNOWN`); counting them as label-flip edges contaminates pilot denominators (`70/512` train edges).
2. **Lineage collapse masquerading as curvature (`pe_train_1110012` on `30m_q1_ord` `v36→v43`; `sc_train_1100001` on `basil_1b` `v0→v1`)**: `min_edge_retention = 7.15e-8` and `2.76e-9` produce `hol_identity_loss = 0.500–0.510` with `orientation_reversing = 1` despite complete subspace decorrelation (`NMSE = 0.39–0.45`).
3. **High-margin spurious rewrite flips (`sc_train_1100004` on `stock_qwen08b`, `|Δm| = 2.44`; `sc_train_1100013` on `30m_q1_ord`, `|Δm| = 2.45`; `sc_train_1100003` on `basil_1b`, `|Δm| = 8.41`, `hol_identity_loss = 0.830`)**: Label-preserving rewrites induce large logit shifts and larger ungated rank-8 holonomy regression lifts than verified polarity edges.
4. **Arbitrary/wrong-direction polarity flips (`pe_train_1110011`, `30m_q1_ord` & `30m_q2_ord`)**: True labels `UNKNOWN → VOID`, model predicts `UNKNOWN → ACTIVE`, giving `|Δm_final| = +0.91` / `+1.34` (positive unsigned magnitude) while gold-directed `correct_sem_shift = -0.91` / `-1.34` (wrong semantic direction).

---

## 8. Artifact Manifest & Reproduction

All code, tests, root-level predictions (`1,082` root records), failure cases (`18` structured cases), and JSON receipts (`2.21 MB` total, `0` sealed reads, `0` host path leaks) are committed directly under `research/bpd-holonomy-recon-02/` and pinned in `SHA256SUMS.txt` and `receipts/reproducible_receipt.json`.
