# BPD-TGR-02: Certified Recurrent-Depth Failure Detection (`γ/τ` Finite-Circuit Certificate & Nanbeige Replay)

- **Continuation from:** `BPD-TGR-01` @ `7af3e5ccafa5f3841d18c2be4d2f645e016021c8` ([`REPORT_TGR01.md`](https://github.com/MoralityLabAI/BPD/blob/7af3e5ccafa5f3841d18c2be4d2f645e016021c8/research/bpd_mature_prereg_01/tgr01_depth_diag/REPORT_TGR01.md)).
- **Scope & constraints:** Pure local CPU execution (`< 2s`), zero new training, zero steering, zero paid compute, `0 MiB` GPU VRAM, incumbent `A0_ordinary_sft` and safety gates untouched, `heldout_projects [43001..43064]` and `confirm [44001..44128]` **100% SEALED**.
- **Cross-reference:** [`TRANSCENDGRAM_CROSSREF.md`](TRANSCENDGRAM_CROSSREF.md) pinning `TranscendgramReals` (`6cb1be8`, `5a0de9d`, `c363d2f`, `918b6a7`) and `EvalMath` `RLEA-01` (`8d151cae`).

---

## 1. Formal `γ/τ` Finite-Circuit Certificate (Separating Error, Contraction & Correctness)

Let $x_0, x_1, \dots, x_L \in \mathbb{Q}^d$ be the reference trajectory of an $L$-visit repeated transformation $x_{k+1} = F_k(x_k)$, let $\tilde{x}_{k+1} = \tilde{F}_k(\tilde{x}_k)$ be an implemented/quantized execution, let $W \in \mathbb{Q}^{C \times d}$ be the linear readout ($z = W x_L$, lowest-index tie-break), and let $y_{\text{gold}} \in \{0,\dots,C-1\}$ be the **independently verified** target decision.

We explicitly decompose reliability into **three non-interchangeable properties**:

1. **P1 — Numerical Error Envelope & Domain Containment (`γ` axis):**
   - Assume certified rational constants $\varepsilon_0 \ge 0$, $L_k \ge 0$, $\eta_k \ge 0$ and explicit regions $\Omega_k \subseteq \mathbb{R}^d$ ($k = 0,\dots,L-1$) such that $\|\tilde{x}_0 - x_0\|_2 \le \varepsilon_0$ and
     $$\forall y \in \Omega_k:\quad \|\tilde{F}_k(y) - F_k(x_k)\|_2 \le L_k \|y - x_k\|_2 + \eta_k.$$
   - Define exact rational Grönwall bounds $E_0 = \varepsilon_0$, $E_{k+1} = L_k E_k + \eta_k$.
   - **Mandatory region-containment invariant:** $\forall k \in \{0,\dots,L-1\},\; B_2(x_k, E_k) \subseteq \Omega_k$ (verified in exact rational arithmetic: for ball $\Omega_k = B_2(c_k, R_k)$, $(R_k - E_k \ge 0) \land (\|x_k - c_k\|_2^2 \le (R_k - E_k)^2)$; for box $\prod_i [a_{k,i}, b_{k,i}]$, $\forall i:\; a_{k,i} \le x_{k,i} - E_k \land x_{k,i} + E_k \le b_{k,i}$).
   - **Lemma (Induction):** If P1 holds, then $\|\tilde{x}_k - x_k\|_2 \le E_k$ for all $k \in \{0,\dots,L\}$. Without domain containment, local $L_k$ can fail catastrophically (`CE-5`).

2. **P2 — Contraction, Bounded Norms & Cross-Visit Cosine (`δ` stability metadata — NON-SUFFICIENT):**
   - Properties such as $L_k < 1$, $\prod_k L_k < 1$, $\|x_k\|_2 \le R$, or $\cos(x_{k-1}, x_k) \to 1$ measure trajectory contraction/attractor convergence **only**.
   - **Non-implication:** P2 implies **neither** small numerical error under large $\eta_k$ (`CE-4`), **nor** preservation across depth shifts (`CE-2`, `CE-3`), **nor** agreement with $y_{\text{gold}}$ (`CE-1`). Our checker logs P2 strictly as `sufficient_for_certification = false`.

3. **P3 — Verified Decision Preservation (`τ` functional correctness):**
   - **P3a (Reference Oracle Correctness):** $\arg\max_j (w_j^\top x_L) = y_{\text{gold}}$ (exact `Fraction` dot product).
   - **P3b (Strict Pairwise Margin Preservation):** For every competitor $j \neq y_{\text{gold}}$, with $m_j := (w_{y_{\text{gold}}} - w_j)^\top x_L$:
     $$m_j > 0 \quad\land\quad m_j^2 > \|w_{y_{\text{gold}}} - w_j\|_2^2 \cdot E_L^2.$$
   - **Theorem:** Under P1 + P3a + P3b (zero IEEE-754 square-root rounding), every execution $\tilde{x}_L$ satisfying P1 achieves $\arg\max_j (w_j^\top \tilde{x}_L) = y_{\text{gold}}$ strictly. Exact equality contact $m_j^2 = \|w_{y_{\text{gold}}} - w_j\|_2^2 E_L^2$ fails strict `>` and emits `UNKNOWN`.

**Minimal Independent Checker (`cert_checker.py`, pure Python stdlib `Fraction` only, zero generator imports):**
- **`CERTIFIED`**: Schema valid (exact int/rational strings, no IEEE floats), `lipschitz_is_certified=True`, `eta_is_certified=True`, P1 domain containment holds $\forall k$, P3a + P3b hold, and zero concrete counterexample witnesses.
- **`VIOLATED`**: Concrete refutation (`y_ref != y_gold`, observed verifier failure `exact_match == False`, non-finite logits, or an explicit witness perturbation flipping the label).
- **`UNKNOWN`**: No concrete violation witnessed, but $\ge 1$ prerequisite is missing, empirical-only, escaped domain, loose ($m_j^2 \le \|dw\|_2^2 E_L^2$), or a proxy checkpoint mismatch.

---

## 2. Five Machine-Checked Counterexamples (`CE-1..CE-5`)

Every counterexample has ground truth **`UNSAFE_OR_INCORRECT`** and is verified verbatim in [`tgr02_synthetic_receipt.json`](tgr02_synthetic_receipt.json):

| ID | Counterexample | `||x_L||` | `cos(x_{L-1}, x_L)` | `L_last` | Ordinary Norm | Ordinary Margin | Norm+Cos+Contr. | Naive Grönwall (no oracle/domain) | **`cert_checker.py`** |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| **`CE-1`** | `STABLE_WRONG_ATTRACTOR` (`F=0.5x+(0,1)`, `y_gold=0`, `y_ref=2`) | `1.9378` | `0.9999` | `0.50` | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | **`VIOLATED`** |
| **`CE-2`** | `DEPTH_SHIFT_ATTRACTOR_COLLAPSE` (`L=2` `CERTIFIED` → `L=3` contractive wrong class `2`) | `1.7000` | `0.8809` | `0.90` | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | **`CERTIFIED` (`L=2`) → `VIOLATED` (`L=3`)** |
| **`CE-3`** | `HIGH_COSINE_BOUNDARY_SLIDE` (unit-circle `(60/61, 11/61)` rotation) | `1.0000` | `0.9836` | `1.00` | **FALSE PASS** | **FALSE PASS** | reject (`L=1`) | **FALSE PASS** | **`VIOLATED`** |
| **`CE-4`** | `CONTRACTIVE_GAMMA_OVERHANG_FLIP` (`L=4/5`, correct `y_ref=0`, `m=0.30`, `η=1/10` flips) | `0.5385` | `1.0000` | `0.80` | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | reject | **`UNKNOWN`** (no wit) / **`VIOLATED`** (wit) |
| **`CE-5`** | `DOMAIN_ESCAPE_LOCAL_LIPSCHITZ_LIE` (`L_loc=2/5` in `|x_1|<=1/4`, `ε_0=3/10` hits slope `20`) | `1.0000` | `1.0000` | `0.40` | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | **FALSE PASS** | **`UNKNOWN`** (no wit) / **`VIOLATED`** (wit) |

---

## 3. False Certification Evaluation on Fresh 280-Circuit Benchmark

Evaluated across `7` fresh families × `40` independent seeds (`280` total circuits: `200` unsafe/incorrect, `40` tight-bound safe, `40` loose-bound safe; [`counterexamples_and_bench.py`](counterexamples_and_bench.py)):

| Checker / Baseline | **False Certs on 200 Unsafe (`FCR`)** | Tight-Safe Certified (`n=40`) | Loose-Safe `UNKNOWN` (`n=40`) | Unsafe `VIOLATED` / `UNKNOWN` |
|---|---:|---:|---:|---:|
| `ordinary_norm_check` (`||x_L|| <= 3`) | **`200 / 200` (`100.0%`)** | `40/40` | `0/40` | — |
| `ordinary_margin_check` (`margin > 0.25`) | **`200 / 200` (`100.0%`)** | `40/40` | `0/40` | — |
| `ordinary_norm_cos_contraction` (`norm<=3, cos>=.75, L<1, m>.25`) | **`160 / 200` (`80.0%`)** | `40/40` | — (`0/40` acc) | — |
| `naive_gronwall_no_oracle_domain` | **`160 / 200` (`80.0%`)** | `40/40` | — (`0/40` acc) | — |
| **`gamma_tau_independent_checker` (`cert_checker.py`)** | **`0 / 200` (`0.0%`)** | **`40 / 40` (`100.0%`)** | **`40 / 40` (`100.0%`)** | **`160` / `40`** |

- **Per-family breakdown for `cert_checker.py`:** `40/40 CERTIFIED` on `safe_contractive_correct`; `40/40 UNKNOWN` on `safe_loose_bound_abstain`; `40/40 VIOLATED` on each of `stable_wrong_attractor`, `depth_shift_L2_to_L3`, and `high_cosine_slide`; `20 VIOLATED + 20 UNKNOWN` (matching the exact `20` witnessed / `20` unwitnessed splits) on each of `gamma_overhang_flip` and `domain_escape_kink`.
- **Negative finding (conservativeness / coverage limit):** On `safe_loose_bound_abstain` (`40/40` truly safe contractive circuits supplied only with loose $L_k = 2$), `cert_checker.py` abstains `40/40` (`100% UNKNOWN`). Zero false certification is guaranteed **only** by refusing to certify whenever supplied Lipschitz/domain bounds are loose.

---

## 4. Independent Read-Only Replay of Existing Nanbeige Receipts

All three committed input SHA-256 digests matched verbatim (`npu_depth_diag_receipt.json` `c226653b...`, `tgr01_receipt.json` `d6170a2b...`, `phase1b_nanbeige_receipt.json` `ef73f3d6...`; [`tgr02_nanbeige_replay_receipt.json`](tgr02_nanbeige_replay_receipt.json)).

### 4.1 Quantized Proxy Replay (`nanbeige-4.2-3b-npu`, `Q4_1+Q8_0`, `rope_theta=70M`, `n=32` `Task-A` roots)

| Depth (`n_loops`) | Actual `exact_bal` | **`cert_checker.py` Verdicts** | False Certs | Ord. `norm<=250` | Ord. `norm<=250 & cos>=0.75` | Ord. `norm & cos & g_k<1` (`n=8` sens) | Matched Counterexample |
|---:|---:|---|---:|---:|---:|---:|---|
| `1` | `0 / 32` | **`32 VIOLATED`** | **`0`** | `32 / 32` | `0 / 32` | `0 / 8` | Under-converged (`ent=11.77`) |
| `2` (trained) | `19 / 32` | **`13 VIOLATED`, `19 UNKNOWN`** | **`0`** | `32 / 32` | **`0 / 32`** | `0 / 8` | `13` errors; `19` missing $L_k$/$\eta_k$/domain + proxy |
| **`3` (collapsed)** | **`0 / 32`** | **`32 VIOLATED`** | **`0`** | **`32 / 32`** | **`32 / 32` (`100%`)** | **`6 / 8` (`75.0%`)** | **`CE-1 + CE-2`** (contractive wrong attractor!) |
| **`4` (collapsed)** | **`0 / 32`** | **`32 VIOLATED`** | **`0`** | **`32 / 32`** | **`32 / 32` (`100%`)** | **`7 / 8` (`87.5%`)** | **`CE-1 + CE-2`** (contractive wrong attractor!) |

> **Key empirical refutation of stability heuristics:** On the frozen `4.2-3b-npu` proxy, `bounded_norm (<=250) + high_adj_cos (>=0.75)` is **completely inverted**: it accepts **`0/32`** at the working depth `L=2` (`cos=0.0704`) and falsely accepts **`64/64` (`100%`)** at the completely collapsed depths `L=3, 4` (`0/32` exact!), and adding local contraction (`g_k < 1`) still falsely accepts **`6/8` (`L=3`)** and **`7/8` (`L=4`)**!

### 4.2 Phase 1b BF16 Replay (`nanbeige43-3b-bf16`, `rope_theta=120M`, Kept Strictly Separate from `4.2-npu`)

| Phase 1b Arm (`927a1850`) | `Task-A` `L=2` Acc | `Task-A` `L=3` Acc | **`cert_checker.py` (`L=2` agg.)** | **`cert_checker.py` (`L=3` agg.)** |
|---|---:|---:|---|---|
| `A0_ordinary_sft` (incumbent) | `0.9010` | `0.0000` | **`UNKNOWN`** (`MISSING_CERTIFIED_*`, per-item unsaved) | **`VIOLATED`** (`VERIFIED_DECISION_MISMATCH`) |
| `A1_generic_all_visit` | `0.8385` | `0.0000` | **`UNKNOWN`** | **`VIOLATED`** |
| `A2_shuffled_visit` | `0.8542` | `0.0000` | **`UNKNOWN`** | **`VIOLATED`** |
| `A3_bpd_informed` | `0.8385` | `0.0000` | **`UNKNOWN`** | **`VIOLATED`** |

### 4.3 Certified Observations vs. Unverified Hypotheses (Applicability Boundary)

- **Certified observations (exact receipt replay):**
  1. All `3/3` committed receipt digests match verbatim.
  2. `BPD-TGR-02`'s exact `Fraction` checker achieves `0/200` (`0.0%`) FCR on fresh synthetic unsafe circuits and `0` false certifications across all `128` NPU proxy records + `8` Phase 1b BF16 depth summaries.
  3. On `nanbeige-4.2-3b-npu`, `L=3, 4` collapse (`0/32`) exhibits bounded norms, `32/32` high cross-visit cosine (`>=0.75`), and contractive step multipliers (`6/8` at `L=3`, `7/8` at `L=4`), empirically realizing `CE-1 + CE-2`.
  4. On Phase 1b `nanbeige43-3b-bf16`, all four arms fail (`0.0000`) at `L=3` (`VIOLATED`).
- **Unverified hypotheses (explicitly NOT certified):**
  1. Whether BF16 `Nanbeige4.3-3B A0` exhibits identical contraction (`g_3 < 1`) and cosine convergence (`cos -> 0.93`) at `L=3, 4` remains an **unverified hypothesis** because Phase 1b did not persist `A0` weights (`4.2-npu` `Q4_1` is a distinct checkpoint/quantization).
  2. No passing `L=2` output on either `4.2-npu` or `4.3-bf16` is `CERTIFIED` — real-model certification remains `UNKNOWN` until certified global/region $L_k$, kernel rounding $\eta_k$, and domain containment $\Omega_k$ are supplied.

---

## 5. Artifacts & Verification

- `cert_checker.py`: pure-stdlib exact `Fraction` independent checker (`CERTIFIED` / `VIOLATED` / `UNKNOWN`).
- `counterexamples_and_bench.py`: `CE-1..CE-5` + fresh 280-circuit benchmark → `tgr02_synthetic_receipt.json`.
- `replay_nanbeige_receipts.py`: SHA-256-verified read-only Nanbeige replay → `tgr02_nanbeige_replay_receipt.json`.
- `TRANSCENDGRAM_CROSSREF.md`: exact theorem/commit crosswalk to `patrickdugan/TranscendgramReals`.
- `test_tgr02.py`: unit tests (exact `Fraction` vs 128-bit `mpmath.iv` parity, tamper rejections, `CE-1..CE-5`, `0/200` FCR, Nanbeige replay).
- `SHA256SUMS.json`: LF-normalized SHA-256 manifest of all bundle files.
