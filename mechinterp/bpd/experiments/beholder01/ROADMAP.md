# BEHOLDER-01 — Proposed Training Roadmap for a Looped Mechanistic Observer

**Study ID:** `BEHOLDER-01` — Shared `Beholder-E` Corpus, `BEHOLDER-HIVE-01` Standard & `P2(R6)^2 C2` Looped Observer Roadmap  
**Branch / Base:** `research/beholder-01-training-roadmap` (branched from `BAE-CORPUS-01 @ 2fec7ecc9a2131854a8409062e15a5d9c45b1536`)  
**Compute Policy:** Strictly CPU-only qualification & blueprint verification (`0 MiB` discrete GPU VRAM, `0` paid compute, `0` reads on all `13` protected sealed reserves, unmodified `evalmath_preflight.py` git blob `bc45006d675378ab963aae42dd3270939e25e150`).  
**Primary Recommendation:** **Commit ONLY to Milestone 1 (`Beholder-E` `100M`-patch corpus + independently evaluated `98.67M`-param `P2(R6)^2 C2` observer, `11.36 GB` compressed + `5%` raw reserve, `28.1 H100-h` core / `$400–$1,200` grant envelope), NOT an immediate `20B–50B` training commitment (`325.3×` lower upfront capital risk).**

---

## 1. Bootstrapping `Beholder-E` from Pinned Empirical Foundations

`Beholder-E` does not start from scratch. It bootstraps directly from `11` committed, hash-verified BPD & LoopedTransformers pins indexed in [`receipts/beholder_e_bootstrap_registry.json`](receipts/beholder_e_bootstrap_registry.json) spanning `7` distinct backbone architectures (`stock_qwen08b`, `30m_q1_ord`, `30m_q2_ord`, `basil_1b`, `inkling_2_mini_ndif`, `nanbeige_42_3b`, `nanbeige_43_3b`):

| Pinned Foundation | Commit / Reference | Empirical Asset Reused by `Beholder-E` | Key Structural Constraint Imported |
|---|---|---|---|
| **`BAE-CORPUS-01`** | `MoralityLabAI/BPD @ 2fec7ecc` | `896` hash-verified files (`2.1700 GiB`), `4` live extracted arms, `512` active roots (`1,952` plays), `W=16` windows, `34` frozen observers | Measured RTX 3050 throughput (`1.48–3.96 s/play`), equal-horizon `Q1`/`Q2` CKA (`0.639–0.812`), Basil dual-clock (`65.4%` $d$, `20.7%` $r$, `13.9%` $d\times r$) |
| **`BAE-01`** | `MoralityLabAI/BPD @ da63520f` | `Basil-1B` (`P2 R5^4 C7`, `6de4d8a5...`) sealed confirmation (`120` roots) | `20.4×–27.2×` Prelude-to-Coda RMS span; `~450×` kurtosis jump; `3.56×` 4-visit redundancy; `64 B`/`128 B` single-visit & `256 B`/`512 B` 4-visit budgets; conformal violation `0.0000` |
| **`BAE-04-INKY`** | `MoralityLabAI/BPD @ af1bc525` (`PR #450`) | `Inkling-2-Mini` (`2304d`, 3-pass remote NDIF `nnsight 0.8.4`, `0 MiB` local GPU) | `LoopedBidirBAE` (`599K` params, `252 B` code) reaches `Fc = 0.926`, `88.7%` margin ceiling, `75.0%` verdict flip vs `15.0%` `SAE_unsup` despite lowest `R^2(H) = 0.455` |
| **`BAE-05-NANBEIGE`** | `MoralityLabAI/BPD @ 28701db7` (`PR #451`) | `Nanbeige4.2-3B` (`P0 R22^2 C0 + InterLoopRMSNorm`, `b82e54bd...`) | **`9.0×` cross-loop scale jump (`0.419 -> 3.759`) & `83.8°` rotation** breaks uncalibrated weight-tied observers (`17.2%` vs `101.0%` per-visit); proves **pass-specific calibration is mandatory** |
| **`CENTIPEDE-BLC-BAE-01`** | `MoralityLabAI/BPD @ 222f55b7` | `Nanbeige4.3-3B` 6-coda (`116.5×` RMSNorm compression, `7.74×` cross-loop jump, `n = 800` BLC transitions) | `pass0_unverified_when_terminal_ok = 0.5450`: **never infer intermediate state from terminal correctness** |
| **`POSITRON-01` & `02`** | `889e4cb6` (`PR #442`), `be90b2fb` (`PR #446`) | `12` Lean 4.35.0 proofs + Stagecraft 3-way split, BLAKE3 disjointness, lease gate, missing-support/`UNKNOWN` audit | Formal separation of adjoint conservation, approximate reversibility, and semantic preservation; non-compensatory 3D frontier discipline |
| **`BLC-23` & `BLC-24`** | `3fea310d` (`PR #443`), `b7d6575c` (`PR #447`) | Author-held-out Stagecraft quads, `[Sk]` sentence-ID strict evidence-binding & zero-oracle proof gate (`100%` catch, `0.000` FC) | Blueprint for non-hallucinating evidence-bound coda reports strictly anchored to measured head outputs |
| **`LSA-02`** | `MoralityLabAI/LoopedTransformers @ 47c7b70d` | Typed Loop-Schedule Algebra `A = (S, Phi, w, rho, g, sigma, pi)` & parameter-sharing lattice | Canonical grammar separating layers, unique blocks, executed visits, and multi-clock macro-updates |
| **Independent Theta Eval** | Quan Mai, `arXiv:2612.32780` | Empirical audit of `Theta` (`200M/1B/3B` VAE over `50K` HF models) | **Cautionary gate:** learned latents fail permutation canonicalization (`0/20` ViT vs `20/20` cheap fingerprint), suffer interpolation decoder barriers (`22–59%` drops), and are matched by `~160×` cheaper spectral auditing stats |

**Bootstrap Principle:** Train small verified per-site/per-pass encoders first (`BiBAE_Positron` alongside retained `PCA` and `SAE_topk` controls), keep a stratified **raw-activation audit reserve** (`5%` at M1, `1%–5%` at scale), and verify **causal perturbation fidelity** — never Euclidean NMSE alone — before streaming activations into content-addressed shards.

---

## 2. Standardizing the Researcher Hive (`BEHOLDER-HIVE-01`)

Implemented and fail-closed audited in [`hive_schema.py`](hive_schema.py), [`contributor_adapters.py`](contributor_adapters.py), and [`bootstrap_beholder_e.py`](bootstrap_beholder_e.py).

### 2.1 Mandatory 10-Field Binding Contract
Every Hive record binds:
1. `checkpoint_hash` (exact SHA-256 + `model_revision`),
2. `lsa` (parsed typed LSA word + sharing/clock specification),
3. `root` (`root_id`, `seed`, `task_family`, `split`, `independent_unit`, checked against all `13` protected sealed reserves & `15` excluded seed bands),
4. `token_span` (`byte_start`, `byte_end`, `token_start`, `token_end`, `span_sha256`, `window_w`),
5. `visit` (`pass_idx`, `diff_step_t` required iff `has_diffusion_clock=true`, `visit_idx`, `phys_layer`, `site_name`),
6. `compressed_state` (`codec_id`, `wire_bytes`, `code_sha256`, `code_b64`, measured `nmse` & `tv`, `raw_audit_reserve_included`),
7. `successive_state_delta` (`delta_codec_id`, `delta_wire_bytes`, `delta_sha256`, `delta_rms_ratio`, `from_visit_idx`, `to_visit_idx`),
8. `measured_intervention_receipt` (`measured_live`, `patch_site`, `counterfactual_root_id`, `margin_recovery`, `verdict_flip`, `tv_shift`, `receipt_sha256`; strictly `null` on unmeasured prose!),
9. `external_verifier_result` (`verifier_id`, `verified_status`, `transition_class` in `{RESOLVE, PRESERVE_VALID, REINFORCE_WRONG, REGRESS, UNKNOWN}`, `externally_checked`, `inferred_from_terminal_prose = false`),
10. `uncertainty` (`calibrated_prob`, `brier_head_ref`, `support_score`, `in_support`, `abstained_unknown`, `calibration_split_id`).

### 2.2 Hard Anti-Contamination Invariant & Contributor Farming
> **Hard Invariant:** *"Never mix unmeasured prose with causal labels."*

Records are partitioned into three mutually exclusive tiers at both record and content-addressed shard level:
- `CAUSAL_MEASURED_TRAJECTORY` (requires `measured_live = true`, `externally_checked = true`, `inferred_from_terminal_prose = false`),
- `PROSE_ANNOTATION_UNMEASURED` (rejects ANY non-null `measured_intervention_receipt` or causal label),
- `CODA_EVIDENCE_BOUND_REPORT` (requires explicit bound `source_record_digests` and `head_measurement_refs`).

Across **`300` adversarial & valid audit cases** ([`receipts/hive_schema_adversarial_audit.json`](receipts/hive_schema_adversarial_audit.json), `60` valid + `240` adversarial spanning `10` attack modes including all `13` protected sealed reserves, unmeasured prose contamination, missing diffusion clocks, and shard byte tampering), the fail-closed validator achieves **`precision = 1.000` (`240/240`), `recall = 1.000`, `0` FP, `0` FN**. Four runnable contributor adapters (`Stagecraft`, `PrimeEnv`, `terminal`, `annotation`) pack verified `blake3` + `sha256` + Merkle-root shards (`receipts/sample_hive_shards/`), saving `15,280 B` via shard-header interning of `(checkpoint_hash, lsa)`.

---

## 3. Looped Observer Architecture: `P2(R6)^2 C2` & Matched Controls

Implemented in [`beholder_arch.py`](beholder_arch.py) and meta-device (`torch.device("meta")`, `0` RAM/VRAM) sized in [`receipts/beholder_arch_sizing.json`](receipts/beholder_arch_sizing.json):

- **Schedule:** `P2` (`2` untied prelude blocks) -> `(R6)^2` (`6`-layer shared recurrent core executed for `2` outer loops = `12` core visits with explicit pass-specific `PassClockCalibrator` affine RMS/scale + `(pass_idx, diff_step_t, visit_idx)` conditioning) -> `C2` (`2` untied coda blocks) = `16` executed transformer visits over a short trajectory window.
- **Four Strictly Separated Measurable Heads:**
  1. `head_masked_patch` (masked activation patch prediction),
  2. `head_next_state` (next-visit representation / successive-state delta prediction),
  3. `head_blc_transition` (`RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`, `UNKNOWN`),
  4. `head_intervention` (held-out benign causal intervention outcome + calibrated uncertainty & support score).
- **Non-Replacing Evidence-Bound Text Coda:** `render_evidence_grounded_coda_report` deterministically renders structured prose strictly from frozen head measurements + bound `(shard_id, visit, span_sha256)` references (`coda_cannot_mutate_heads = true`, verified by pre/post head SHA-256 identity).

### Exact Meta-Device Parameter & FLOP Sizing (`receipts/beholder_arch_sizing.json`)

| Target Scale | Looped `P2(R6)^2 C2` (`16L`) | Analytic GFLOP / Win | Param-Matched Non-Looped `P2 U6 C2` (`10L`) | Param Diff | FLOP-Matched Untied `P2 U12 C2` (`16L`) | FLOP Diff / Unique-Param Savings |
|---|---:|---:|---:|---:|---:|---:|
| `Beholder-Toy-350K` (`T=9`) | `348,114` | `0.0098` | `347,874` | `0.0689%` | `542,010` | `0.0265%` / `35.77%` |
| `Beholder-50M` (`T=64`) | `51,892,590` | `10.2097` | `51,889,390` | `0.0062%` | `80,896,810` | `0.0024%` / `35.85%` |
| **`Beholder-100M` (`T=64`, M1)** | **`98,673,558`** | **`19.3460`** | `98,669,078` | **`0.0045%`** | `154,074,218` | `0.0018%` / **`35.96%`** |
| `Beholder-200M` (`T=64`, M2/M3) | `196,505,810` | `38.3383` | `196,499,410` | `0.0033%` | `306,615,370` | `0.0013%` / `35.91%` |
| `Beholder-1B` (`T=64`, M3/M4) | `990,252,774` | `193.1816` | `990,238,694` | `0.0014%` | `1,550,408,810` | `0.0006%` / `36.13%` |

---

## 4. Staged Corpus Scaling (`100M -> 1B -> 5B -> 20–50B`) & Data Economics

Full arithmetic, empirical CPU codec benchmark, and measured hardware anchors are archived in [`receipts/data_economics_and_codec_audit.json`](receipts/data_economics_and_codec_audit.json). **Observer patches are strictly counted separately from ordinary language tokens** (`256 × BF16 = 512 B` raw per patch; `24 B/patch` columnar compressed metadata with shard-header interning; `5%` stratified raw-BF16 audit reserve; `256 MB` content-addressed shards).

### 4.1 Storage, Compute & Capital Ladder (Synced to Meta-Device Sizing)

| Stage | Observer Patches | Raw `512 B` SI TB (TiB) | `64 B` Code (`8×`) SI TB (TiB) | `64 B` + `24 B` Meta + `5%` Raw Reserve | `256 MB` Shards (Main + Raw) | Observer Scale (`P2(R6)^2 C2`) | Est. Total H100-h | Est. Core USD Range | Gate Status |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **M1 (Milestone 1)** | **`100M`** | `0.0512 TB` (`0.0466`) | **`6.40 GB`** (`0.0064 TB`) | **`11.36 GB`** (`0.0114 TB`) | `45` (`35+10`) | **`98.67M`** (`+5` controls) | **`28.07 h`** | **`$67–$103`** *(grant: `$400–$1,200`)* | **TARGET FIRST MILESTONE** |
| **M2 (Stage 2)** | `1B` | `0.5120 TB` (`0.4657`) | `64.00 GB` (`0.0640 TB`) | `113.60 GB` (`0.1136 TB`) | `444` (`344+100`) | `196.51M` (`+3` controls) | `161.03 h` | `$396–$615` | Conditional on M1 PASS |
| **M3 (Stage 3 H2H)** | `5B` | `2.5600 TB` (`2.3283`) | `320.00 GB` (`0.3200 TB`) | `568.01 GB` (`0.5680 TB`) | `2,219` (`1,719+500`) | **`196.51M` vs `990.25M` H2H** | `775.80 h` | `$1,916–$2,971` | Mandatory before M4 |
| **M4 lo (Stage 4)** | `20B` | **`10.2400 TB`** (`9.3132`) | **`1.2800 TB`** (`1.1642`) | `2.2720 TB` (`2.0664 TiB`) | `8,875` (`6,875+2,000`) | `990.25M` (conditional) | `3,393.98 h` | `$8,318–$12,901` | **HARD-BLOCKED** |
| **M4 hi (Stage 4)** | `50B` | **`25.6000 TB`** (`23.2831`) | **`3.2000 TB`** (`2.9104`) | `5.6801 TB` (`5.1660 TiB`) | `22,188` (`17,188+5,000`) | `990.25M` (conditional) | `8,844.31 h` | `$21,604–$33,511` | **HARD-BLOCKED** |

- **5-Stratum Corpus Mixture (`M1 -> M4`):** `40%–42%` trajectory reconstruction, `25%–22%` SAE/BAE contrast pairs, `15%` externally verified BLC transitions, `10%` evidence-bound coda reports, `10%–11%` cross-architecture calibration (spanning independent checkpoint lineages and independent task roots).

### 4.2 Empirical CPU Codec Compression-vs-Causal-Fidelity Benchmark (`64 B` = `8×` Compression)

Measured directly on CPU (`0 MiB` VRAM, `256`-dim 4-visit trajectories with `27.2×` RMS span & `25.6:1` dark-fiber nuisance ratio, `N_eval = 192` disjoint roots):

| Codec (`64 B` Wire, `8×`) | `1 - NMSE` (Raw / Std) | **`F_causal`** | Cosine / Sign | **Dissociation Gap** | CPU Encode (`patches/s`, `MB/s`) | CPU Decode (`patches/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `PCA` | `0.9643 / 0.9609` | `0.2983` | `0.5476 / 0.6914` | `+0.6660` | `459,641` (`235.3 MB/s`) | `354,050` |
| `SAE_topk` *(steelmanned)* | **`0.9304 / 0.9317`** | **`0.0189`** | `0.4522 / 0.6562` | **`+0.9115`** | `21,807` (`11.2 MB/s`) | `22,149` |
| `BAE_fwd` | `0.9675 / 0.9694` | `0.5070` | `0.7125 / 0.7109` | `+0.4605` | `139,336` (`71.3 MB/s`) | `100,465` |
| **`BiBAE_Positron`** | **`0.9662 / 0.9636`** | **`0.9997`** | **`0.9999 / 0.9922`** | **`-0.0335`** | `137,880` (`70.6 MB/s`) | `252,010` |

**Takeaway:** Compression fidelity **must** be gated on causal perturbation fidelity (`F_causal`), not Euclidean MSE (`SAE_topk` hits `0.9304` `1 - NMSE` while destroying `98.1%` of causal signal at `64 B`). `BiBAE_Positron` sustains `F_causal = 0.9997` at `64 B` (`0.05` CPU core-hours to encode all `100M` M1 patches!) while keeping a `5%` raw BF16 audit reserve to monitor compression drift continuously.

---

## 5. Interpretability Qualification & `arXiv:2612.32780` Anti-Theta Gate

Any Beholder checkpoint MUST pass five non-compensatory qualification criteria evaluated on independent task roots (`effective_n_rule = independent_roots_only`), audited by [`evalmath_beholder_gate.py`](evalmath_beholder_gate.py) (`bc45006d...` unmodified, `10/10` exact CLI v2 JSON parity):
1. **Held-Out Architecture Transfer:** Evaluated on unseen backbones with unseen scale/rotation jumps (`A3_nanbeige_heldout_arch`), proving pass-specific calibration beats uncalibrated observers (`Acc 0.396 vs 0.000`, `p_holm = 8.35e-07` in CPU qualification).
2. **Paraphrase Specificity (`M_SNR`):** Directed semantic flip sensitivity must strictly exceed meaning-preserving rewrite drift.
3. **Causal Intervention Fidelity:** Out-of-sample sign- and magnitude-faithful prediction of held-out benign perturbations without test-time backward passes.
4. **Uncertainty Coverage & `UNKNOWN` Abstention:** Calibrated Brier, 10-bin ECE, selective-risk curves, and OOD `UNKNOWN` F1 without triggering calibration-attenuation shams.
5. **Stable-Wrong (`REINFORCE_WRONG`) vs. Genuine Resolution (`RESOLVE`) Separation:** High AUROC separating false-consistency attractors from true resolutions.
6. **Mandatory `arXiv:2612.32780` Anti-Theta Gate:** Must beat **both** `CTRL_cheap_pca_ridge` AND `CTRL_cheap_spectral_stats` (and `CTRL_non_looped_param_matched` to justify looping) on the non-compensatory 3D `MAM-02` frontier AND audit raw-latent permutation invariance and linear-interpolation midpoint barriers explicitly. **In our `350K`-param toy CPU qualification, this gate honestly fired (`FAIL_ANTI_THETA_GATE`), proving the gate is sharp and non-rubber-stamp** (see [`VERDICT.md`](VERDICT.md)).
