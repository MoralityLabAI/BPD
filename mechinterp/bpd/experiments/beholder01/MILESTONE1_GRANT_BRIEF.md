# BEHOLDER-01 — Milestone 1 Deliverable & Grant Brief (Goodfire, NDIF, Thinky)

**Milestone 1 Scope:** Shared **`Beholder-E` (`100M` observer patches)** open corpus + independently evaluated **`98.67M`-parameter `P2(R6)^2 C2` looped observer** (vs. `5` matched controls including iso-param non-looped and `arXiv:2612.32780` cheap PCA/spectral baselines).  
**Why Milestone 1 First (Not a Blind `20B–50B` Commitment):** Grounded in measured hardware throughput and exact patch economics ([`receipts/data_economics_and_codec_audit.json`](receipts/data_economics_and_codec_audit.json)), Milestone 1 requires **`11.36 GB`** total storage (`6.40 GB` `64 B` `BiBAE_Positron` codes + `2.40 GB` columnar metadata + `2.56 GB` `5%` raw-BF16 audit reserve across `45 × 256 MB` content-addressed shards) and **`28.07 H100-hours` core compute** (`$67–$103` raw cloud compute; `$400–$1,200` full grant envelope with verification buffer) — a **`325.3×` reduction in upfront capital risk** relative to committing blindly to `50B` patches (`$21,604–$33,511` / `8,844 H100-h`) before proving looped observers beat cheap statistical baselines at scale.

---

## 1. Measured Engineering Foundation Already Delivered (Zero Hype)

Every number in this grant brief is backed by runnable, hash-verified receipts committed in `MoralityLabAI/BPD`:
- **Existing Bootstrapped Data Asset (`BAE-CORPUS-01 @ 2fec7ecc`):** `896` hash-verified files (`2.1700 GiB`), `4` live extracted backbones (`stock_qwen08b`, `30m_q1_ord`, `30m_q2_ord`, `basil_1b`), `512` active roots (`1,952` plays), `34` frozen observers, `0` paid compute.
- **Verified Hive Standard (`BEHOLDER-HIVE-01`):** `10`-field strict schema with hard anti-contamination enforcement (`"Never mix unmeasured prose with causal labels"`), `300/300` (`precision=1.0, recall=1.0`) adversarial rejection rate across `10` contamination/tamper modes, `4` working contributor adapters (`Stagecraft`, `PrimeEnv`, `terminal`, `unmeasured prose annotation`), `13` protected sealed reserves untouched (`0` reads).
- **Verified Compression-vs-Causality Science:** At `64 B/patch` (`8×` compression), CPU-benchmarked `BiBAE_Positron` preserves **`F_causal = 0.9997`** at `137,880 patches/s` (`70.6 MB/s`, `0.05` CPU core-hours for `100M` patches), whereas steelmanned `SAE_topk` reaches `1 - NMSE = 0.9304` while collapsing to **`F_causal = 0.0189`** (`+0.9115` dissociation gap).
- **Verified Exact `P2(R6)^2 C2` Architecture & Controls:** Meta-device verified `98,673,558` params (`19.35 GFLOP/64p` window), matched within `0.0045%` by `NonLoopedParamMatchedObserver` (`98,669,078`) and saving `35.96%` unique parameters vs FLOP-matched untied `P2 U12 C2` (`154,074,218`).
- **Fail-Closed `arXiv:2612.32780` Anti-Theta Gate Proven Live:** Our CPU toy qualification (`350K` params, `N_train = 192`) honestly triggered `FAIL_ANTI_THETA_GATE` (`134`-param `CTRL_cheap_spectral_stats` sat on the overall 3D frontier `32.6×` faster, while `Beholder` led on held-out `A3` architecture `Acc 0.396 vs 0.188`, `ECE 0.091 vs 0.114`, `UnkF1 0.943 vs 0.842`, and `RvW AUROC 0.833 vs 0.785`). This gives funders a verifiable, pre-tested stopping mechanism.

---

## 2. Tailored Partner Deliverables & Itemized Milestone-1 Budgets

### A. Goodfire — Mechanistic Codec Science & Causal Observer Qualification
- **Deliverables:**
  1. Open content-addressed **`100M`-patch `Beholder-E` corpus** (`6.40 GB` `64 B` codes / `11.36 GB` with `24 B` columnar meta + `5%` raw BF16 reserve, `45 × 256 MB` shards, BLAKE3/SHA-256 Merkle manifests).
  2. Cross-architecture `BiBAE_Positron` vs `SAE_topk` vs `PCA` causal perturbation fidelity & dark-fiber dissociation audit across `Qwen3.5-0.8B` (`Stock/Q1/Q2`), `Basil-1B` (dual-clock), and `Nanbeige-3B` (pass-specific RMSNorm).
  3. Independently evaluated **`98.67M` `P2(R6)^2 C2` observer** vs `5` matched controls (including `arXiv:2612.32780` cheap PCA/spectral controls & iso-param non-looped) under unmodified `evalmath_preflight.py` (`bc45006d...`) + `MAM-02` non-compensatory 3D frontiers.
- **Itemized Milestone-1 Budget:** `42.1 H100-h` base compute (`$200–$600`) + `100.0 H100-h` engineering/verification buffer (`142.1 H100-h` total), `$15` 12-month object storage, `$0` local XDNA2 NPU Layer-1 -> **`$450–$1,200` total**.
- **Go/No-Go Gate before Stage 2 (`1B`):** Pass M1 Anti-Theta Gate + `MAM-02` non-compensatory floors + `5%` raw-reserve causal drift `<= 0.02` + independent EvalMath review.

### B. NDIF — Zero-Local-VRAM Remote Activation & Adjoint Harvesting
- **Deliverables:**
  1. **`10M` cross-architecture calibration patches (`10%` of M1)** harvested remotely via NDIF/`nnsight` on `Inkling-2-Mini` (`26B/3.4B` active) and frontier open-weight looped backbones with **`0 MiB` local multi-GPU CapEx** (extending `BAE-04-INKY` `af1bc525` blueprint).
  2. Bandwidth-efficient `64 B` `BiBAE_Positron` remote wire encoding cutting egress **`8×`** (`0.64 GB` compressed + `0.256 GB` `5%` raw reserve = **`1.14 GB` total vs `5.12 GB` raw** for `10M` patches).
  3. Public NDIF-native `BEHOLDER-HIVE-01` shard exporter with interned `(checkpoint_hash, lsa, clock_kind)` headers and exact identity splice parity receipts.
- **Itemized Milestone-1 Budget:** **`$300–$900` NDIF compute-credit equivalent**, `0 MiB` local GPU VRAM, `1.14 GB` total egress.
- **Go/No-Go Gate before Stage 2 (`110M` NDIF patches):** Zero-local-VRAM remote adjoint hash parity + cross-architecture CKA/`F_causal` transfer verified.

### C. Thinky — Verifiable Reasoning Transitions, Evidence-Bound Codas & Conditional Scaling
- **Deliverables:**
  1. **`25M` M1 patches** dedicated to externally verified `BLC-23/24` reasoning transitions (`15M` `RESOLVE / PRESERVE_VALID / REINFORCE_WRONG / REGRESS / UNKNOWN`) + `[Sk]` strict evidence-bound coda reports & OOD decoys (`10M`), with Layer-1 generated at `0 MiB` GPU VRAM on XDNA2 NPU.
  2. Direct head-to-head test of `P2(R6)^2 C2` looped vs iso-param non-looped and cheap statistical controls on **distinguishing stable wrong attractors (`REINFORCE_WRONG`) from genuine resolution (`RESOLVE`)** and causal intervention fidelity.
  3. Strictly gated 4-stage ladder locking **`M4` (`20B–50B`, `$8,318–$33,511` avoided upfront risk)** behind a mandatory **`M3` (`5B` patches) `196.51M` vs `990.25M` (`200M` vs `1B`) head-to-head**.
- **Itemized Milestone-1 Budget:** `122.1 H100-h` with verification (`$400–$1,100` M1); conditional follow-ons only if prior gates clear: M2 (`1B`) `$396–$615`, M3 (`5B`, `200M` vs `1B` H2H) `$1,916–$2,971`.

---

## 3. Governance & Non-Negotiable Safeguards
1. **Strict Read-Only Interpretability:** Zero base-model weight updates (`sha_before == sha_after`), zero capability steering, zero mixing of unmeasured prose with causal labels.
2. **All `13` Protected Sealed Reserves Untouched (`0` Reads):** Fresh independent root bands only (`2100001+` for `BEHOLDER-01` contributor shards).
3. **Fail-Closed Publication:** Negative results (including cheap-baseline parity or `EvalMath` `BLOCKED` status) are published verbatim with complete SHA-256 manifests.
