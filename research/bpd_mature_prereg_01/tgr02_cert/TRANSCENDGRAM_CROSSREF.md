# Mathematical Cross-Reference: `BPD-TGR-02` ↔ `patrickdugan/TranscendgramReals`

This note pins the exact mathematical and engineering crosswalk between **`BPD-TGR-02`** (`MoralityLabAI/BPD#438`, `research/bpd_mature_prereg_01/tgr02_cert/`) and **`patrickdugan/TranscendgramReals`** without duplicating upstream source code or overclaiming transcendental properties.

## 1. Pinned Upstream Revisions

| Repository / Branch | Exact Commit SHA | Role in Crosswalk |
|---|---|---|
| `patrickdugan/TranscendgramReals` (`main`) | `6cb1be8aea40753de4fce61f719badb4e25fd581` | `TGR-CREAL-INTERPRETER-01` (`experiments/check_creal_invariant.js`), `TGR-SPECTRAL-JEPA-01`, `TGR-RELATION-SIEVE-01`. |
| `patrickdugan/TranscendgramReals` (`phase1/math-core`) | `5a0de9df8eadce4d3d35a056477a8dead616065b` | `transcendgram/schema.py` (`RigorTier`, `DEFAULT_GUARDRAILS`), `analyzers/{bifurcation,discretization,automaticity,diophantine,decoy}.py`. |
| `patrickdugan/TranscendgramReals` (`research/qtp-certified-readout`) | `c363d2f1de82e6f04f7a7d6bfd67f97d135c27ab` | Exact integer/rational readout pruning & `certified_token_readout/` outer-guard bounds. |
| `patrickdugan/TranscendgramReals` (`research/atg36-moments`) | `918b6a73f1f51383ab8c4c73bcbbfcd3d737db47` | Exact lowest-index tie-breaking and integer moment/slab bounds (`READOUT.md`). |
| `MoralityLabAI/EvalMath` (`main`) | `8d151cae012dcb8a763577cd3c2b75d9b5baa001` | `docs/rl_environment_admission.md` (`RLEA-01`: hard gate `G(t)`, `UNKNOWN`/`INVALID`, independent verification). |
| `MoralityLabAI/BPD` (`research/bpd-mature-prereg-01`) | `7af3e5ccafa5f3841d18c2be4d2f645e016021c8` | `BPD-TGR-01` (`REPORT_TGR01.md`, `npu_depth_diag_receipt.json`, `tgr01_receipt.json`). |

## 2. Theorem & Symbol Crosswalk

| Concept in `BPD-TGR-02` | `TranscendgramReals` Origin | Exact Mathematical Link | Explicit Guardrail / Non-Claim |
|---|---|---|---|
| **P1: Numerical error envelope $E_L$ + domain containment $B_2(x_k, E_k) \subseteq \Omega_k$** | `phase1/math-core`: `discretization.py` (`γ`, continuous-vs-quantized overhang & boundary-flip sensitivity) + `check_creal_invariant.js` (out-of-domain → `UNKNOWN`) | Discrete Grönwall induction $E_{k+1} = L_k E_k + \eta_k$ tracks per-visit discretization overhang $\eta_k$ in exact `Fraction` arithmetic; domain containment prevents local-Lipschitz lies (`CE-5`). | Euler-Mascheroni $\gamma$ is NOT claimed irrational/transcendental or proved to govern neural quantization; it indexes the discretization-overhang axis only. |
| **P2: Contraction, norm, cosine metadata** | `phase1/math-core`: `bifurcation.py` (`δ`, Benettin QR FTLE & cycle spectral radius) | Explicitly separated from P3 (`sufficient_for_certification = False`). `CE-1`, `CE-2`, and Nanbeige `L=3,4` (`g_3 = 0.9009`, `cos = 0.7838 -> 0.9270`, `0/32` exact) prove contraction + bounded norm + high cosine can converge to a **wrong** attractor. | Feigenbaum $\delta \approx 4.6692$ is NOT claimed irrational/transcendental or present in transformers; only finite-time sensitivity/contraction is measured. |
| **P3: Verified decision preservation ($y_{\text{ref}} = y_{\text{gold}} \land m_j^2 > \|w_{y^*} - w_j\|_2^2 E_L^2$)** | `phase1/math-core`: `automaticity.py` (`τ`, exact finite-state / zero-mismatch replay) + `atg36-moments` (`READOUT.md`: integer gap squaring without `sqrt` rounding, lowest-index tie-break) | Exact integer/rational squaring eliminates IEEE-754 square-root rounding ambiguity; strict `>` rejects exact boundary contacts (`CE-4`, `test_tgr02.py`). | Certifies finite-horizon label preservation on declared rational circuits ONLY; does NOT establish infinite-horizon stability or certify unverified neural checkpoints. |
| **Zero-trust 3-valued checker (`CERTIFIED` / `VIOLATED` / `UNKNOWN`)** | `TGR-CREAL-INTERPRETER-01`: `experiments/check_creal_invariant.js` + `RLEA-01 §2` | Independent pure-stdlib module (`cert_checker.py`) with zero generator imports; rejects IEEE floats, empirical-only $L_k$/$\eta_k$, missing domains, and proxy-to-BF16 conflation (`UNKNOWN`). | Conservatively abstains (`UNKNOWN`) on loose safe bounds (`40/40` in `safe_loose_bound_abstain`), preserving `0%` false certification at the cost of lower coverage when tight bounds are unavailable. |
| **`RigorTier` separation** | `phase1/math-core`: `transcendgram/schema.py` | Pure `Fraction` circuit checks carry `EXACT` (cross-verified with 128-bit `mpmath.iv`); empirical Nanbeige receipt replays carry `EMPIRICAL_OBSERVATION`; cross-checkpoint extrapolations (`4.2-npu -> 4.3-bf16`) are explicitly labeled unverified hypotheses. | Never upgrades `EMPIRICAL_OBSERVATION` or local FD sensitivity (`g_k`) to `EXACT` certification. |

## 3. Recommended Upstream Bridge for Future `TranscendgramReals` Work

If a future `TranscendgramReals` PR incorporates `cert_checker.py`'s finite-circuit contract alongside `TGR-CREAL-INTERPRETER-01`:
1. Keep the exact 3-way split `(P1 numerical error + domain containment) ⊥ (P2 contraction/norm/cosine) ⊥ (P3 verified oracle + pairwise margin)`.
2. Retain `CE-1..CE-5` (especially `CE-1` stable wrong attractor, `CE-2` contractive depth shift, and `CE-5` domain escape) as mandatory negative regression fixtures for any proposed stability/certification metric.
3. Require any future neural-scale certificate to supply **certified region Lipschitz $L_k$ and kernel rounding $\eta_k$** rather than empirical finite differences (`TGR-CREAL-INTERPRETER-01 §6` open hurdle).
