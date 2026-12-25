# `NB-EBR-PT-01` — Stagecraft Transition Dataset Manifest & Seal Custody

**Generator Anchor:** [`MoralityLabAI/BPD@805f235d`](https://github.com/MoralityLabAI/BPD/tree/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21) (`BLC-21` benign Stagecraft 4-play Quad contract)
**Machine-Readable Manifest:** [`configs/dataset_manifest.json`](configs/dataset_manifest.json) · [`configs/sealed_cohort_exclusions.json`](configs/sealed_cohort_exclusions.json) · [`receipts/dataset_manifest_receipt.json`](receipts/dataset_manifest_receipt.json)

---

## 1. Task Contract: Verifier-Labeled Intermediate Transitions

Unlike general reasoning SFT, `NB-EBR-PT-01` builds a narrow, independently verifier-labeled post-training corpus around frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` (`22` physical layers × `2` loops = `44` visits, `skip_loop_final_norm = false`).

Every independent root is a **4-play Stagecraft Quad** `(orig_sat, orig_unsat, rew_sat, rew_unsat)` spanning four benign constraint regimes derived from `BLC-21`:
- `N1_repealed_protocol`, `N2_conditional_witness`, `N3_cascade_override`: structured nested authority/repeal rules with meaning-preserving rewrites (`Pact #1 -> #11`, `Decree #2 -> #12`, reordered sections, identical canonical CSP).
- `N4_cross_author_prose`: Author Pack A (*Epistolary Director Letter*) vs. Author Pack B (*Formal Legal Continuity Audit Memorandum* with inverted section order).

An independent deterministic Stagecraft Horn + CSP verifier (`solve_stagecraft_verifier` in [`src/stagecraft_transitions_dataset.py`](src/stagecraft_transitions_dataset.py)) assigns every play one of **four mutually exclusive transition labels** across Nanbeige's frozen two passes:

| Class ID | Transition Label | Pass 1 Verified | Pass 2 Verified | Semantic Progress Valid? | Role in Qualification |
|---:|---|---:|---:|---:|---|
| `0` | **`CORRECT_REVISION`** | No | **Yes** | **Yes (`1`)** | Genuine loop-2 constraint resolution |
| `1` | **`REGRESSION`** | Yes | **No** | No (`0`) | Loop-2 degradation / contradiction injection |
| `2` | **`STABLE_VALID`** | Yes | **Yes** | **Yes (`1`)** | Valid persistence across passes |
| `3` | **`STABLE_WRONG`** | No | **No** | No (`0`) | Persistent failure — **includes `50%` hard-negative `STATIONARY_WRONG` attractors** (near-zero latent move $\|\Delta h\|$, tight angular contraction, overconfident terminal logits) specifically to separate verified semantic progress from mere latent stationarity |

---

## 2. Root-Disjoint Splits (Planned Stage B vs. Executed CPU Reference)

All splits are stratified by **independent Stagecraft root quad** (4 plays per root never cross split boundaries):

| Split | Planned Stage B (`Nanbeige 4.3-3B`, *Unauthorized Here*) | Executed CPU Reference (`Bench A` & `Bench B`) | Purpose |
|---|---:|---:|---|
| `train` | `120` roots (`480` plays) | `48` roots (`192` plays) | Observer post-training (`ctrl0`–`ctrl3`) with train-only rewrite pairing |
| `cal` | `24` roots (`96` plays) | `16` roots (`64` plays) | Post-hoc 2-parameter Platt/temperature calibration only (`0` gradient steps on observer weights) |
| `dev_unseen_worlds` | `48` roots (`192` plays) | `36` roots (`144` plays) | Unseen Stagecraft worlds + meaning-preserving rewrites + shuffled-visit controls + Stage-1 gates |
| `sealed_confirm` | `64` roots (`256` plays) — **SEALED UNOPENED** | Hash-committed only (**UNOPENED**) | Strictly withheld until decoupled observer passes all 5 Stage-1 gates + explicit human approval |

---

## 3. Cryptographic Disjointness & Sealed Cohort Custody

- **`BLC-17` `72`-World Reserve Exclusion:** All `72` exact `canonical_csp_sha256` hashes from `BLC-17`'s `sealed_cohort_manifest.json` (`evaluated: false`) are embedded as a cryptographic blocklist in [`configs/sealed_cohort_exclusions.json`](configs/sealed_cohort_exclusions.json). Every generated play asserts `canonical_csp_sha256 not in blc17_sealed_72` (`blc17_sealed_72_overlap == 0`).
- **Sorted-Digest Disjointness Witness:** All normalized passage SHA-256 digests across `train`, `cal`, `dev_unseen`, and `nb_ebr_pt_01_sealed_confirm_64` are strictly ascending (`0` pairwise overlap).
- **Protected Reserves Strictly Unopened (`accessed = false`):** `blc17_72world_reserve`, `gauge05_conf_split_sealed`, `nk01_confirm_seen_72`, `nk01_confirm_unseen_72`, `nk03_confirm_24`, `nc09_fixed12_confirm`, `amm11_128_confirm_roots`, `nb_sphere_energy_01_sealed_confirm_48`, `qwen_gimme_ebr_01_confirm_sealed`, and `nb_ebr_pt_01_sealed_confirm_64`.
- **Zero Prompt Leakage:** Every passage is checked by `audit_zero_leakage` (zero label/split leak tokens).
