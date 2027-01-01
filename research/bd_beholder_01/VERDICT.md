# BD-BEHOLDER-01 Verdict

## Overall Verdict: **`MIXED / CONDITIONAL_NEGATIVE_FOR_SINGLE_WIRE_BEHOLDER`**

Do **not** expand the current single-wire `Beholder_Looped_BAE` or `BAE_Transition` architecture directly to real language models on the strength of synthetic invariance or sparse intervention claims. The ground-truth synthetic benchmark succeeds cleanly and identifies the exact architectural bottleneck—**merging gauge-invariant computation auditing and coordinate-equivariant causal splicing into a single shared `k_lat`-dim wire creates a strict Pareto failure**—which must be resolved by a dual-channel wire before real-model scaling.

---

## Gate-by-Gate Qualification Summary

| Gate | Requirement | Outcome | Exact Evidence |
|---|---|---|---|
| **Pin & Astra Audit** | Exact SymPy PDE/jet/Hirota-KP + Bezout `DomainMatrix` + pinned digests | **PASS** | `6/6` zero-residual SymPy identities; `B = L + 3` (`L = 2, 3, 4 -> B = 5, 6, 7`, Sylvester ranks `91, 103, 115`); all 4 Astra files & `evalmath_preflight.py` blob `bc45006d...` exact |
| **Algebraic Benchmark** | Float64 exact gauges (`O(d)`, `GL(d)`), rectangular intertwiners, isospectral negatives, chart-deconfounded | **PASS** | `462` roots / `2,772` pairs; pos Markov diff `<= 1.47e-14`, CF err `<= 1.27e-14`, intertwiner defect `<= 4.07e-15`, isospectral charpoly diff `<= 1.94e-10`; zero root overlap |
| **Wire Identifiability** | Ground-truth invariants recoverable OOD from raw `96 B`/step wire without labels | **PASS** | `ORACLE_Exact_Bilinear_21d`: `0.9906–0.9962` AUROC, `0.9775–0.9894` hard-quadrant AUROC, `0.97–0.98` isospectral TNR, `+0.987–+0.989` Markov `R²` across all 4 splits |
| **Matched Exposure** | Equal step tokens & fp16 bytes across all gradient observers; CPU-only | **PASS** | Exact `302,400` step tokens (`29,030,400` fp16 bytes) across all 10 gradient-trained arms; `0 MiB` GPU VRAM, `$0.00` compute |
| **Gate 1: Invariant Recovery** | Recover invariants, reject isospectral negatives, generalize to held-out families & ranks (`k_lat = 16`) | **FAIL (All 13 compressed observers)** | `-31 to -49 pp` hard-quadrant gap vs `21d` bilinear oracle; unseen-rank `R² <= +0.103` everywhere; `Beholder_Looped_BAE` fails to beat `Random_Control` on all 3 OOD splits (`0.787/0.680/0.714` vs `0.823/0.706/0.750`); `PCA_Matched` & `SAE_Bilinear` beat `Beholder_Looped_BAE` by `+12.5–13.9 pp` DOOD (`Holm p <= 1.84e-4`) |
| **Gate 2: Live Causal Interventions** | Genuine live rollout counterfactual fidelity beyond `20x` dose-matched shams, `Random_Control`, and `StepShuffled_Sham` | **SPLIT (PASS for `PCA_Matched` & `SAE_Static`; FAIL for `Beholder_Looped_BAE` & Tier B)** | `SAE_Static` (`+0.749–+0.827` `k=16`) and `PCA_Matched` (`+0.679–+0.714` sparse `k=4`, `98–99%` retained energy) strongly beat all controls & shams; `Beholder_Looped_BAE` beats `StepShuffled_Sham` on `k=16` (`+0.175–0.221`) but **loses to `StepShuffled_Sham` on sparse `k=4`** (`-0.082 to -0.108`; DOOD Holm `p = 0.0394`, replicating `BPD #482`) and loses to `PCA_Matched` on every split (`Holm p <= 0.0101`) |
| **Tier A vs Tier B Trade-off** | Intrinsic bilinear stem in shared `k_lat = 16` wire | **PARETO CONFLICT** | Lifts Gate 1 (`SAE_Bilinear` #1 compressed observer; `Beholder` DOOD hard `+7.1 pp`) while cutting Gate 2 live fidelity `-0.143 to -0.299` across every architecture (`Holm p < 1e-4`) |

---

## Mandatory Next Gate Before Real-Model Expansion

Before running any real-model (`Nanbeige` / `Qwen` / `Gimme`) Beholder campaign, build and verify a **Dual-Channel Beholder (`BD-BEHOLDER-02`)** on this exact frozen synthetic suite:
1. **Dedicated Gauge-Invariant Audit Channel (`z_inv`):** Explicitly compute/compress bilinear & Markov invariants (never sharing capacity with state reconstruction) and require `>= 0.95` hard-quadrant AUROC and `>= 0.90` isospectral negative rejection on `eval_double_ood`.
2. **Dedicated Equivariant Causal Splice Channel (`z_eq`):** Preserve chart-equivariant state geometry (`PCA`/`SAE` basis) and require sparse `k = 4` live intervention fidelity to beat **all four** controls (`20x` orthogonal sham, `20x` null-complement sham, `Random_Control` JL floor, and `StepShuffled_Sham`) on `eval_heldout_rank`, `eval_heldout_family`, and `eval_double_ood`.
3. **Rank Extrapolation Module:** Replace coordinate-norm rank probes with an explicit spectral/Hankel effective-rank estimator that extrapolates across unseen ranks `{3, 5, 7}` with `R² >= 0.80`.
