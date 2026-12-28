# BEHOLDER-01 Verdict: Proposed Training Roadmap & CPU Toy Qualification

**Verdict:** **`BLUEPRINT_AND_HIVE_QUALIFIED / TOY_SCALE_ANTI_THETA_HOLD / M4_20B_50B_HARD_BLOCKED`** (`confirmation_authorized = false`, `m1_unlocked_on_toy = false`, `m4_hard_blocked = true`, `gpu_vram_mib = 0`, `paid_compute_usd = 0.0`, `protected_sealed_reserves_reads = 0`)

**Pinned Integrity Anchors:**
- Base branch: `MoralityLabAI/BPD @ 2fec7ecc9a2131854a8409062e15a5d9c45b1536` (`BAE-CORPUS-01`)
- Unmodified `evalmath_preflight.py`: exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` (`10/10` exact CLI subprocess v2 JSON parity)
- All `13` protected sealed reserves strictly untouched (`0` reads)

---

## 1. Executive Summary

`BEHOLDER-01` delivers a complete, executable, CPU-verified Milestone-1 engineering & grant blueprint (`Beholder-E` bootstrap registry, `BEHOLDER-HIVE-01` fail-closed schema & contributor shard packager, meta-device verified `P2(R6)^2 C2` looped observer family, exact patch-level data economics & CPU codec causal-fidelity audit, and live non-compensatory `EvalMath` + `arXiv:2612.32780` Anti-Theta qualification gate).

Crucially, **the live CPU toy qualification vindicates both halves of the user's roadmap guidance**:
1. **Why Milestone 1 (`100M` patches + `98.67M` observer, `11.36 GB`, `$67–$103` core / `$400–$1,200` grant) is the right concrete first deliverable:** The entire infrastructure (hive schema, anti-contamination validator, `64 B` `BiBAE_Positron` causal compression at `F_causal = 0.9997` & `137.9k patches/s`, exact `P2(R6)^2 C2` architecture with pass-specific calibration, and non-replacing evidence-bound coda) is validated end-to-end with `325.3×` lower capital risk than a premature `50B`-patch commitment.
2. **Why an immediate `20B–50B` commitment is strictly premature (and HARD-BLOCKED):** On our `350K`-param CPU toy benchmark (`N_train = 192`, `N_heldout = 64`), our own fail-closed **`arXiv:2612.32780` Anti-Theta Gate honestly fired (`FAIL_ANTI_THETA_GATE`)** because `134`-param `CTRL_cheap_spectral_stats` (`0.937 ms/root`, `32.6×` faster) sat alone on the overall 3D Pareto frontier (`Acc 0.781 vs 0.708`, `IntFid 0.797 vs 0.736`), while `Beholder_P2R6x2C2_looped` led on **held-out architecture transfer** (`A3 Acc 0.396 vs 0.188`), **stable-wrong vs resolution separation** (`RvW AUROC 0.833 vs 0.785`), **calibration** (`ECE 0.091 vs 0.114`), and **OOD `UNKNOWN` abstention** (`UnkF1 0.943 vs 0.842`).

---

## 2. Verified Component-by-Component Outcomes

### Pillar 1 — `BEHOLDER-HIVE-01` Schema & `Beholder-E` Bootstrap (`receipts/beholder_e_bootstrap_registry.json`, `receipts/hive_schema_adversarial_audit.json`)
- **Bootstrap Registry:** Ingested `7` architectures (`stock_qwen08b`, `30m_q1_ord`, `30m_q2_ord`, `basil_1b`, `inkling_2_mini_ndif`, `nanbeige_42_3b`, `nanbeige_43_3b`), `11` pinned lineage anchors, and `34` frozen observers path-free from sibling `bae_corpus_01/` receipts (`0` sealed reads).
- **300-Case Adversarial Schema Audit:** `60` valid (`20` per tier) + `240` adversarial across `10` failure modes (`M01` unmeasured prose with causal label, `M02` missing live intervention, `M03` terminal-prose-inferred intermediate label, `M04` all `13` sealed reserves + seed bands, `M05` Basil dual-clock violations, `M06` unbound CODA, `M07` missing 10 fields / bad LSA, `M08` codec/delta/OOD integrity, `M09` shard tamper / cross-tier mixing, `M10` path hygiene) -> **`precision = 1.000` (`240/240`), `recall = 1.000`, `0` FP, `0` FN**.
- **Contributor Farming Shards:** `4` verified content-addressed shards (`Stagecraft`, `PrimeEnv` dual-clock, `terminal`, `unmeasured prose annotation`) packed & round-trip verified via `blake3` + `sha256` + Merkle root (`15,280 B` interning savings, `12.5%` raw audit reserve on causal shards, `0%` causal labels on prose shard).

### Pillar 2 — `P2(R6)^2 C2` Architecture Sizing & CPU Multi-Architecture Qualification (`receipts/beholder_arch_sizing.json`, `receipts/beholder_cpu_qualification.json`)
- **Meta-Device Sizing:** Exact verified unique params: `51.89M` (`50M`), **`98.67M` (`100M` M1, `0.0045%` vs param-matched non-looped `P2 U6 C2`, `35.96%` param savings vs FLOP-matched untied `P2 U12 C2`)**, `196.51M` (`200M` M2/M3), `990.25M` (`1B` M3/M4).
- **Evidence-Bound Coda Independence:** `coda_independence_verified = true` (head digests bit-identical before & after coda rendering on both in-support and OOD roots).
- **Pass-Specific Calibration Proven Critical on Held-Out `A3_nanbeige_heldout_arch` (`8.5×` RMS jump, `75°/150°` rotation):** `Beholder_P2R6x2C2_looped` achieves `Acc = 0.396`, `RvW = 0.521`, `MP_R2 = 0.588`, `UnkRate = 0.042` vs `Beholder_P2R6x2C2_no_pass_cal` collapsing to **`Acc = 0.000`, `RvW = 0.000`, `UnkRate = 1.000`** (`overall Acc64 +0.2292, p_holm = 8.35e-07`).
- **Beats Structural & Neural Baselines (`N = 64` Holm-Bonferroni sign test):** Significantly beats `no_pass_cal` (`p = 8.35e-07`), `CTRL_sae_static` (`Acc +0.3125, p = 2.68e-07; Int +0.1524, p = 2.19e-04`), `CTRL_shuffled_visit` (`Acc +0.1979, p = 2.68e-07; Int +0.1008, p = 6.19e-04`), `CTRL_bae_fwd_only` (`Acc +0.2188, p = 1.79e-05`), `CTRL_cheap_pca_ridge` (`Acc +0.2708, p = 2.46e-04`), and `CTRL_output_confidence` (`Acc +0.3021, p = 0.0146`), and outperforms FLOP-matched untied `P2 U12 C2` (`Acc 0.708 vs 0.661`, `ECE 0.091 vs 0.163`) with `35.77%` fewer params.

### Pillar 3 — Data Economics, Codec Causal-Fidelity & Live `EvalMath` Gate (`receipts/data_economics_and_codec_audit.json`, `receipts/evalmath_beholder_qualification.json`)
- **Observer-Patch Storage Verified:** `20B–50B` raw `256 BF16` (`512 B/patch`) = **`10.24–25.60 TB` SI**; `64 B` codes (`8×`) = **`1.28–3.20 TB` SI** (`2.27–5.68 TB` with `24 B` meta + `5%` raw reserve). Milestone 1 (`100M` patches) = **`6.40 GB` (`64 B` code) / `11.36 GB` total (`45` shards)**.
- **Causal Codec Dissociation Verified at `64 B` (`8×`):** `SAE_topk` reaches `1 - NMSE = 0.9304` yet collapses to **`F_causal = 0.0189`** (`+0.9115` gap); `PCA` gets `F_causal = 0.2983`; `BAE_fwd` gets `0.5070`; **`BiBAE_Positron` preserves `F_causal = 0.9997`** at `137,880 patches/s` (`70.6 MB/s`, `6.3×` faster than `SAE_topk`).

---

## 3. Explicit Banked Negative & Cautionary Findings (Zero Floor Relaxation)

1. **`arXiv:2612.32780` Anti-Theta Gate Triggered Live (`FAIL_ANTI_THETA_GATE`):** At toy scale (`350K` params, `N_train = 192`), `134`-param `CTRL_cheap_spectral_stats` (`0.937 ms/root`, `32.6×` faster) beats `Beholder_P2R6x2C2_looped` on overall `Acc` (`0.781 vs 0.708`), `IntFid` (`0.797 vs 0.736`), and `Brier` (`0.159 vs 0.218`), standing alone on all three certified 3D `MAM-02` frontiers (`["CTRL_cheap_spectral_stats"]`) while `Beholder` is classified `INFEASIBLE_NON_COMPENSATORY`.
2. **Raw Latent Permutation & Interpolation Failures (`arXiv:2612.32780` Confirmed):** Raw observer latents fail channel permutation canonicalization (`perm cos = 0.0816`, `rel_l2 = 1.3534`) while permutation-invariant spectral+Gram fingerprints achieve `perm cos = 1.000000` (`rel_l2 < 1e-12`). Cross-class linear latent interpolation exhibits a `+0.0975` entropy barrier (`prob L2 divergence = 0.1093`).
3. **Toy-Scale Looped vs. Param-Matched Parity:** At `N_train = 192`, `CTRL_non_looped_param_matched` (`P2 U6 C2`) ties `P2(R6)^2 C2` on overall `Acc` (`0.714 vs 0.708`, `p_holm = 1.0`) and `IntFid` (`0.759 vs 0.736`, `p_holm = 0.084`), while `P2(R6)^2 C2` wins on calibration (`ECE 0.091 vs 0.144`) and `UnkF1` (`0.943 vs 0.937`). Looping MUST earn its keep empirically at Milestone 1 (`100M` corpus + `98.67M` observer), not by assumption.
4. **Cross-Rotation Next-State Coordinate Failure:** On unseen `A3_nanbeige_heldout_arch`, `next_state_r2` drops from `0.7811` (`A1`) to `-0.5927` (`A3`), confirming that raw coordinate next-state prediction across unseen `75°` rotations requires pass-specific basis alignment.
5. **Unmodified `evalmath_preflight.py` (`bc45006d...`) `10/10` `BLOCKED`:** All `10/10` contrasts return `statistical_gate = "BLOCKED"` (`exit 2`, `4 NO_POSITIVE_PILOT_SIGNAL`, `6 TARGET_BELOW_EFFECT_FLOOR`, `confirmation_authorized = false`). Stage `M4` (`20B–50B`) remains **HARD-BLOCKED** pending Milestone 1 (`100M`), Stage 2 (`1B`), and Stage 3 (`5B`, mandatory `200M` vs `1B` head-to-head).
