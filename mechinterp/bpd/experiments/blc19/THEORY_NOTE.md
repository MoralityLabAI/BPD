# BLC-19 Theory Note — Compositional Narrative Extraction: Losing Privileged Familiarity & Formal Discourse Primitives

**Series:** BLC-19 (`Stagecraft: Compositional Narrative Extraction`)  
**Foundation Pins:**
- `BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c` (`mechinterp/bpd/experiments/blc18`)
- `BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1` (`mechinterp/bpd/experiments/blc17`)
- `GPTStoryworld #29 @ 93a6ec9c62dd99178bca2baa3a300102ee9eac93` (canonical replay/verification semantics)
- `EvalMath MAM-02 #149 @ dc5a0d28b731c2d25cfff02d5b08ec0062767577` (3D simultaneous-interval Pareto frontier)
- `evalmath_preflight.py` unmodified verbatim git blob `bc45006d675378ab963aae42dd3270939e25e150`

**Scientific Scope Boundary (No Overlap with Nietzsche's Key):** BLC-19 studies **compositional constraint discovery from rendered theatrical discourse** when deterministic extractors lose privileged familiarity with the generator's language. It does not study representation stability across recurrent hidden-state visits (Nietzsche's Key). BLC-17's `72`-world reserve (`blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) remains strictly unopened (`evaluated: false`).

---

## 1. Revoking Privileged Familiarity: Linguistic Shift vs. Compositional Discourse

BLC-18 showed that once a Stage 1 extractor recovers the exact CSP, exact symbolic solving dominates end-to-end (`1.000` verified at `9.86 ms`). However, BLC-18's `evidence_grounded` parser succeeded because it had **privileged familiarity** with the generator's surface templates and explicit lexical hedging tags (`[Rumor]`, `[Rescinded]`, `[Counterfactual]`).

BLC-19 removes both crutches via two orthogonal stress axes over certified Stagecraft CSPs $C$:

1. **Held-Out Linguistic Realization (`L_seen` vs. `L_unseen`):**
   - BLC-18's winning extractor $\mathcal{E}_{\mathrm{BLC18}}$ (`blc18/stagecraft_extractor.py`) is imported **frozen and byte-unmodified**.
   - `L_unseen` introduces genuinely new literary/dramaturgical syntax (Roman-numeral `Tableau I..X`, `Staging (A)` variants, litotes `"must not be absent"`, passive incompatibility bars, `Initial Placement`, `Final Curtain Conditions`) strictly disjoint from $\mathcal{E}_{\mathrm{BLC18}}$'s grammar.
2. **Non-Local Compositional Constraint Discovery (`C0`–`C4`):**
   Even for an extractor $\mathcal{E}_{\mathrm{stateless}}$ that parses every individual `L_unseen` sentence cleanly, the canonical CSP $C$ is **no longer present as a set of self-contained single sentences**. Instead, discovering $C$ from prose $\tau$ is itself a multi-sentence formal reasoning problem governed by three orthogonal discourse operators:
   - **`C1` — 2-Hop Indirect Obligation Chaining ($\bowtie_{\mathrm{proto}}$):** Each obligation is factored across separated sections into a trigger $(s \mapsto \pi)$ and a mandate $(\pi \mapsto t)$ over a shared Dramatic Protocol codeword $\pi$, with untriggered/unenforced decoy protocols. Only the relational join $\{(s, t) : \exists \pi, (s, \pi) \in \mathcal{T} \land (\pi, t) \in \mathcal{M}\}$ binds.
   - **`C2` — Contradictory Testimony & Epistemic Corroboration ($\mathcal{K}_{\mathrm{wit}}$):** Constraints appear solely as witness depositions $(w, r)$ with **zero lexical hedging markers**, governed by a Witness Provenance Registry partitioning witnesses into Sworn ($W_S$, sole testimony binds), Discredited/Perjured ($W_P$, always void), and Provisional Wardens ($W_C$, binds iff $|\{w \in W_C : (w, r) \in \mathcal{D}\}| \ge 2$).
   - **`C3` — Non-Monotonic Temporal Revision ($\Delta_{\mathrm{decree}}$):** Act I decrees $\{(d, r_d)\}$ are chronologically amended by later-act `Edict of Repeal` ($\text{del}(d)$) and `Superseding Edict` ($\text{replace}(d, r'_d)$).
   - **`C4` — Full Joint Composition:** Combines `L_unseen` + $\bowtie_{\mathrm{proto}}$ + $\mathcal{K}_{\mathrm{wit}}$ + $\Delta_{\mathrm{decree}}$ in one play.

Every derived constraint $r \in \hat{C}$ must carry a **multi-span verbatim provenance chain** $\mathbf{q}(r) = [(s_{0,k}, s_{1,k}, q_k)]_{k=1}^{m}$ with $\tau[s_{0,k}:s_{1,k}] = q_k$ for all $k$ (`m >= 2` for chained, corroborated, and superseded rules).

---

## 2. Formal Propositions & Failure Modes

### Proposition 1 (Collapse of Template-Familiar Extractors Under Zero Familiarity)
*Let $\mathcal{E}_{\mathrm{frozen}}$ be a deterministic parser frozen on language family $L_{\mathrm{seen}}$.*
1. *On held-out syntax $L_{\mathrm{unseen}}$, $\mathcal{E}_{\mathrm{frozen}}$ fails structural parsing (`parse_complete = false`), forcing any non-cheating Stage 2 solver to abstain (`Ver = 0.000`, `Abst = 1.000`).*
2. *Even when surface syntax stays familiar ($L_{\mathrm{seen}}$), introducing compositional operators (`C1`–`C4`) collapses $\mathcal{E}_{\mathrm{frozen}}$ from `1.000` (`C0`) down to `0.250–0.313`, proving compositional extraction is strictly harder than surface template matching.*

### Proposition 2 (Irreducibility of Epistemic & Temporal Composition to Stage 2 Confidence Relaxation)
*In BLC-18 (`A2_noisy_rumor`), lexical hedging cues gave false-positive clauses strictly lower observable confidence $c(e) = 0.42 < \gamma = 0.70 \le c(e^\star)$, letting Stage 2 confidence gating rescue `+56.8 pp` for exact search (`para_plus_exact_bounded`) and `+31.8 pp` for bounded BLC (`para_plus_blc_bounded`).*

*In BLC-19 (`C2_contradictory_testimony` and `C3_temporal_exception`), perjured depositions, uncorroborated warden depositions, and repealed Act I decrees are stated in **identical assertive syntax** to binding clauses ($\max_{e \in \mathrm{FP}} c(e) \ge \gamma$). Consequently, for any stateless extractor $\mathcal{E}_{\mathrm{stateless}}$:*

$$\Delta_{\mathrm{relax}}(\mathcal{S}) = U(\mathcal{S}_{\mathrm{bounded}} \circ \mathcal{E}_{\mathrm{stateless}}) - U(\mathcal{S}_{\mathrm{hard}} \circ \mathcal{E}_{\mathrm{stateless}}) = 0$$

*for **both** exact symbolic search (`+0.0000`, `0/0/64` roots) and bounded BLC (`+0.0000`, `0/0/64` roots). Epistemic truth-maintenance and non-monotonic temporal revision cannot be simulated by lexical confidence thresholds.*

### Proposition 3 (Orthogonal Causal Decomposition of Compositional Primitives)
*Removing exactly one discourse primitive from $\mathcal{E}_{\mathrm{comp}}$ induces orthogonal, regime-specific failure modes under zero silent repair:*
1. ***Ablating $\bowtie_{\mathrm{proto}}$ (`comp_no_chaining`):** Induces massive False Negatives on `C1` (`rules_goal R = 0.549`) and `C4` (`R = 0.767`), causing **`-60.2 pp` verified / `+33.6 pp` False Consistency** on `C1` (`57/0/7` roots) and **`-45.3 pp` verified / `+27.3 pp` FC** on `C4` (`49/0/15` roots), while leaving `C0`/`C2`/`C3` at `1.000`.*
2. ***Ablating $\mathcal{K}_{\mathrm{wit}}$ (`comp_no_epistemic`):** Induces unhedged False Positives on `C2` (`rules_goal P = 0.894`) and `C4` (`P = 0.894`), causing **`-6.25 pp`** False-UNSAT crashes on `C2` (`8/0/56` roots, $p = 0.00781$) and **`-5.47 pp`** on `C4` (`7/0/57`, $p = 0.0156$), while leaving `C0`/`C1`/`C3` unaffected.*
3. ***Ablating $\Delta_{\mathrm{decree}}$ (`comp_no_temporal`):** Retains repealed/superseded Act I decrees (`rules_goal P = 0.850` on `C3`, `0.869` on `C4`), causing **`-6.25 pp`** False-UNSAT crashes on `C3` (`8/0/56` roots, $p = 0.00781$) and **`-3.91 pp`** on `C4` (`5/0/59`), while leaving `C0`/`C1`/`C2` unaffected.*

### Proposition 4 (Codeword Aliasing & Neural Generalization Frontier)
1. ***Symbol Aliasing Limit:** In `C1`, when the count of indirect chains exceeds the finite codeword vocabulary (`|PROTOCOL_CODEWORDS| = 16` on dense `G=10, W=3` worlds), codeword reuse creates genuine semantic cross-talk (`comp_full` exact match `0.906` on `C1`, verified `0.984`, `0.997` overall — an honest natural ambiguity witness!).*
2. ***Neural Zero-Shot Generalization vs. Compositional Fidelity:** Unlike frozen deterministic parsers (`0.000` on `L_unseen`), a zero-shot neural model (`Dory 1.0-4B` on AMD XDNA2 NPU, `0 MiB` GPU VRAM) requires **zero privileged grammar access** and transfers immediately across `L_unseen` syntax — yet its empirical Precision/Recall/AUROC gradient across `C0 -> C1 -> C2 -> C3` quantifies the exact frontier where semantic grounding becomes the primary reasoning bottleneck.

---

## 3. Continuous-Root Assurance (`EvalMath` Unmodified `bc45006d...`)

Using BLC-18's banked continuous root-cluster design (`N = 64 >= 59` independent `10`-world compositional season roots covering `5 regimes × {SAT, UNSAT}`, exact rational resolution `1/10`), unmodified `evalmath_preflight.py` (`bc45006d...`) resolves the sham ceiling (`upper_sham_quantile = 0.30` for `shuffled_blc` and `0.20` for `blc_seed_noise` across `5/5` contrasts), clearing both `comp_full_plus_exact - frozen_blc18_evid_exact` (`+0.9969 > 0.30`) and `comp_full_plus_exact - stateless_plus_blc_bounded` (`+0.3078 > 0.30`) to `READY_FOR_REVIEW` (`confirmation_authorized = false`) while honestly blocking the null confidence-gating contrast (`+0.0000`) and smaller solver-only deltas.
