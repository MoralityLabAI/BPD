# GAUGE-WHIR-04 — Independent Example/Root-Disjointness Evidence Specification

- **Schema Version:** `gauge-whir-04/disjointness-evidence/v1`
- **Closes Open Gap Flagged in:** `GAUGE-WHIR-03` (`6bcbaba8ce96c5852445cabaa4843ff35c3aefe4`, `PROVENANCE_CONTRACT.md` §5)
- **Lean 4.35 Formal Soundness:** `formal/GaugeWhir04.lean` (`sorted_strict_union_implies_disjoint`, `sorted_strict_union_no_internal_duplicates`, `unequal_splits_insufficient_for_disjointness`, `goldilocks_u60_disjointness_no_wraparound`)

---

## 1. Why Unequal Dataset Digests Alone MUST NOT Qualify

Checking `calibration_split_blake3 != eval_split_blake3` proves **only** that two serialized files are byte-distinct. It does **not** prevent:
1. **Partial overlap with distinct file digests:** Copying 1 or more calibration prompts into the evaluation split (even with renamed `root_id`, e.g., `GAUGE04-CAL-000` → `GAUGE04-EVAL-000`) while leaving other rows distinct produces unequal split hashes yet leaks calibration examples into evaluation.
2. **Within-split duplicates:** Repeating identical prompts inside the calibration split inflates nominal `N_cal` while still producing a different hash from the eval split.

Therefore, **`gauge-whir-04/projected-mature-contract/v1` requires an explicit verified `disjointness_cert_blake3`** (rejecting hash-inequality-only receipts fail-closed as `REJECT_MISSING_DISJOINTNESS_EVIDENCE`).

---

## 2. Canonical Content-Based Example Identity

To prevent `root_id` renaming attacks, every example $x$ is canonicalized by **normalized prompt content** (`\r\n → \n`, trimmed), never by `root_id` alone:
$$h(x) = \mathrm{BLAKE3}\big(\text{"GAUGE-WHIR-04/ITEM-PROMPT-CANON/V1"}, \mathrm{canon}(x.\text{prompt})\big) \in \{0,1\}^{256}.$$
Each split's canonical partition root is:
$$\mathrm{root}(S) = \mathrm{BLAKE3}\big(\text{"GAUGE-WHIR-04/SORTED-ITEM-ROOT/V1"}, |S| \,\|\, h_{(0)} \,\|\, \dots \,\|\, h_{(|S|-1)}\big)$$
where $h_{(0)} \le \dots \le h_{(|S|-1)}$ are the sorted 256-bit item digests of split $S$.

---

## 3. Three Independent Disjointness Validation Regimes

| Method | Verifier Inputs Required | Reveals Raw Prompts? | Cryptographic / Algebraic Proof | Complexity & Asymptotic Cost |
|---|---|---|---|---|
| **D1: Classical Set-Intersection Replay** | Full raw calibration + evaluation prompt lists | Yes | Direct canonical hashing + `BTreeSet` intersection + duplicate check | $O((N_{\text{cal}}+N_{\text{eval}})\log M)$ time; ships full prompt text |
| **D2: Witness-Free Sorted-Union Strict-Monotonicity Certificate (`SortedUnionDisjointnessCert`)** (+ optional Ed25519 signature) | Sorted tagged union $U = [(h_i, b_i)]_{i=0}^{M-1}$ ($b_i \in \{0=\text{cal}, 1=\text{eval}\}$) + committed `(cal_sorted_root, eval_sorted_root)` | **No** (32-byte item digests only) | Linear check: $h_0 < h_1 < \dots < h_{M-1}$ strictly ascending (Lean Theorem 1: implies $A \cap B = \emptyset$ and zero duplicates!), exact counts, and recomputed partition roots match committed manifests | $O(M)$ time (`< 0.1 ms` for `96+96`); **`33 B/item`** binary (`~6.3 KB` for `96+96`) |
| **D3: In-Circuit WHIR+LogUp Sorted-Union Proof (`WhirDisjointnessReceipt`)** | Committed 60-bit tags `(cal_tags_u60, eval_tags_u60)` + `p3-whir` proof (`zero_knowledge = false`) | **No** | Haböck LogUp binds `(tag_i, bit_i)` multiset to committed splits; R1CS proves $b_i(1-b_i)=0$, $\sum b_i = N_{\text{eval}}$, and $t_{i+1} - t_i - 1 = \mathrm{lo}_i + 2^{30}\mathrm{hi}_i$ with $\mathrm{lo}_i, \mathrm{hi}_i \in [0, 2^{30})$ (zero Goldilocks wraparound: $2^{60} < p/2$) | $O(M \log M)$ prove, $O(M)$ public table eval + $O(\log^2 M)$ WHIR opening; `~60–90 KB` proof |

### Recommendation for `GAUGE-05+`, ControlTower & EvalMath Receipts
**Standardize D2 (`SortedUnionDisjointnessCert`) as the reusable disjointness receipt artifact** (paired with D1 whenever raw splits are public) for ControlTower and EvalMath receipts: it closes the hash-inequality gap with machine-checked soundness (`Lean Theorem 1`), reveals zero prompt text, requires only `33 B/item` (`6.27 KB` for `96+96`), and verifies in `< 1 ms` without WHIR prover overhead. D3 (`WhirDisjointnessReceipt`) is implemented and benchmarked for completeness, but adds orders of magnitude more proving/verification cost without reducing verifier input size (since public tag lists must still be checked against the split commitments unless wrapped in an in-circuit Merkle/BLAKE3 hash tree).

> **Explicit Scope Caveat (Exact Normalized Separation $\neq$ Semantic Independence):** Canonical prompt-hash witnesses (`D1`, `D2`, `D3`) establish **exact normalized-example separation** (zero byte-identical normalized prompts across splits or within a split). They do **not** establish semantic independence, family/root-template disjointness, or absence of near-duplicate paraphrases; those remain separate data-generation / audit checks (e.g., family/seed-level partition manifests).
