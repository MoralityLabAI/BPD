# BLC-21 Exact Counterexamples: Why Dual-Side Evidence, Rewrite Invariance & Audited Independence Are All Required

Every counterexample below is **executable and verified** in [`qualify_blc21.py`](qualify_blc21.py), [`run_blc21_eval.py`](run_blc21_eval.py) (`64` independent roots, `512` quads = `2,048` fresh unseen plays), and [`test_blc21.py`](test_blc21.py).

---

## CE-21.1 — The Ungrounded One-Sided Flip (`NaiveFlip = 1.000`, `RewInv = 1.000`, `EvidFlip = 0.000`)

- **Contestant:** `ungrounded_no_void_evid_exact` (`stagecraft_quad_extractors.py::extract_ungrounded_no_void_evidence`).
- **Mechanism:** Solves both $W^+$ (`SAT`) and $W^-$ (`UNSAT`) with exact replay-verified answers across all `384` `N1–N3` quads (`orig` and `rewrite`), achieving **`NaiveFlip = 1.000`**, **`RewInv = 1.000`**, **`PosRec = 1.000`**, **`NegSp = 1.000`** (`FEASIBLE` under BLC-20's anti-Goodhart gate!), **yet emits ZERO void-side provenance** (`voided_constraints = []`) explaining *why* $r_{\mathrm{piv}}$ does not bind on $W^+$.
- **Why BLC-20 misses it:** Under BLC-20's naive paired flip metric, `nested_evid_ref_plus_exact - ungrounded_no_void_evid_exact` has **`delta = 0.000`** (`0/0/64` roots, `p = 1.0`).
- **How BLC-21 catches it:** Independent Stage 3 dual-side auditing checks verbatim void-side spans (`sat_void_evidence_rate = 0.000`), dropping `ungrounded_no_void_evid_exact` from `1.000` to **`0.000`** on `evidence_checked_directed_flip` and `joint_evid_flip_and_invariance` (**`delta = +1.000`**, `64/0/0` roots, `sign_test_p = 0.0`, unmodified `EvalMath` `READY_FOR_REVIEW` with `upper_sham_q = 0.16667`).

---

## CE-21.2 — The Brittle Template-Memorizing Solver (`EvidFlip_orig = 1.000`, `RewInv = 0.000`, `Joint = 0.000`)

- **Contestant:** `unstable_rewrite_sens_exact` (`stagecraft_quad_extractors.py::extract_unstable_rewrite_sensitive`).
- **Mechanism:** Achieves **`1.000`** on BOTH `NaiveFlip` AND **single-shot dual-side `EvidFlip_orig`** (`1.000` verbatim void-side AND active-side evidence on all `384` `orig` twins!), passing BLC-20's anti-Goodhart gate AND even single-shot BLC-21 dual-side evidence auditing (`delta = 0.000`, `0/0/64` roots on `EvidFlip_orig`). Yet it relies on brittle canonical section order (`Direct Continuity Stipulations` preceding nested discourse) and small ID numbering (`#1`/`#2`).
- **How BLC-21 catches it:** Under meaning-preserving rewrites (`#11/#12`, swapped protocol codewords, reordered bullets and section ordering) with **identical canonical CSPs**, `unstable_rewrite_sens_exact` collapses to **`EvidFlip_rew = 0.000`**, **`RewInv = 0.000`**, and **`Joint = 0.000`** (**`delta = +1.000`**, `64/0/0` roots, `sign_test_p = 0.0`, unmodified `EvalMath` `READY_FOR_REVIEW` with `upper_sham_q = 0.16667`).

---

## CE-21.3 — The Trivially Invariant Goodhart Collapse (`RewInv = 1.000`, `UNSAT = 1.000`, `Joint = 0.000`)

- **Contestant:** `goodhart_overconstrain_exact` (`blc20/stagecraft_nested_extractors.py::extract_goodhart_overconstrain`).
- **Mechanism:** Proves the converse of `CE-21.2`: **rewrite invariance alone is NOT a sufficiency criterion!** Because `goodhart_overconstrain_exact` greedily treats every mentioned rule as binding (ignoring all repeals, countermands, and corroboration charters), it predicts `UNSAT` on every single play — achieving **`RewInv = 1.000`** (`100%` invariant!) and **`UNSAT_ver = 1.000`**, yet **`SAT_ver = 0.000`**, **`NegSp = 0.000`** (`GOODHART_FLAGGED`), and **`Joint = 0.000`** (`64/0/0` roots vs `nested_evid_ref_plus_exact`).

---

## CE-21.4 — The MAM-02 Trivial-Cheap Zero-Utility Frontier Artifact

- **Observation (from `mam02_3d_invariance_frontiers` on `384` `N1–N3` quads):**
  - `nested_evid_ref_plus_exact` achieves **`Joint = 1.000`** at `2.60 ms` (`Amort64`), strictly dominating both `nested_evid_ref_plus_blc_bounded` (`Joint = 0.385` at `4.14 ms`) and `nested_evid_ref_plus_eq_cost_rr` (`Joint = 0.242` at `3.92 ms`).
  - Yet `frozen_blc19_comp_full_exact` (`1.82 ms`), `unstable_rewrite_sens_exact` (`2.03 ms`), and `ungrounded_no_void_evid_exact` (`2.27 ms`) also appear on the certified 3D Pareto frontier *solely because they run `0.33–0.78 ms` faster while scoring **`Joint = 0.000`**!*
- **Lesson:** In multi-objective `(fidelity, utility, -cost)` Pareto analysis (`MAM-02`), fast zero-utility systems sit on the degenerate low-cost leg of the frontier unless reported alongside the **positive-utility frontier (`Joint > 0`)**, where `nested_evid_ref_plus_exact` is the **unique** narrative-only winner on `N1–N3`.

---

## CE-21.5 — Unresolved Cross-Author Prose Gap (`N4` Author Pack A vs Author Pack B)

- **Observation (`128` `N4` quads = `512` unseen plays across `64` independent roots):**
  - Quantitatively verified authorship independence (`N1–N3` vs `N4` Author A epistolary letter vs `N4` Author B legal audit memorandum):
    - Entity-scrubbed 4-gram Jaccard: `0.00020` (`N1–N3` vs `N4_A`), `0.00020` (`N1–N3` vs `N4_B`), **`0.00000`** (`N4_A` vs `N4_B`).
    - Structural-template marker Jaccard: **`0.00000`** across all three pairs.
    - Zero-shot BoW transfer AUROC from `N1–N3`: `0.58191` (`N4_A`), `0.54047` (`N4_B`).
  - Every deterministic parser — including the `100%` `N1–N3` ceiling `nested_evid_ref_plus_exact` — scores **`Joint = 0.000`** (`Abst = 1.000`) on BOTH Author Pack A and Author Pack B, while `ORACLE_CTRL_exact` confirms `1.000` solvability (`delta = +1.000`, `64/0/0` roots).
