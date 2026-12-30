# NK-RIVER-01 SCHEMA — deterministic root-disjoint dataset schema

Export root: `mechinterp/bpd/experiments/nk_river_01/receipts/` on branch `research/nk-river-01`
(branch point 49b6bfd15e2154b70ea6a045ccee424a820428a1 = PR #461 head, ref pr461). Deterministic:
fixed seeds (20261230 pair split, family SVD seeds 0, probe lam 1.0), no RNG from wall clock, no GPU,
no network. Root-disjoint: representation fit roots are bank train-fit roots; pair/eval roots are
disjoint unsealed dev roots; pair train/eval hash split disjoint by construction.

## Files

| file | kind | contents |
|---|---|---|
| `EVAL.md` `SYNTH.md` `PAIRS.md` `LABELS.md` `SCHEMA.md` `INVARIANTS.md` | docs | this strand |
| `synth_bos_law.py` | CPU script | BOS-law replication (numpy) |
| `banks.py` | loader | read-only bank loaders + SealedReserveGuard + SHA-256 manifest check |
| `representations.py` | library | pca_visit / bae_64b / transport families |
| `labels.py` | CPU script | label table from intervention receipts -> `receipts/labels_receipt.json` |
| `build_pairs.py` | CPU script | pair construction -> `receipts/pairs.jsonl`, `receipts/pairs_manifest.json` |
| `run_eval.py` | CPU script | T1/T2/coherence -> `receipts/nk_river_01_eval_receipt.json` |
| `receipts/synth_bos_law_receipt.json` | receipt | SYNTH numbers |
| `receipts/labels_receipt.json` | receipt | label counts/magnitudes/shams |
| `receipts/pairs.jsonl` | dataset rows | 239 pairs |
| `receipts/pairs_manifest.json` | manifest | pair counts by type/bank |
| `receipts/nk_river_01_eval_receipt.json` | receipt | eval numbers |

## pair row schema (`receipts/pairs.jsonl`, one JSON object per pair)

```
pair_id      str   unique
type         "A" | "B"
bank         "nb43" | "inky" | "basil" | "dory"
clock        dict  visit index / token span or bucket / family or regime / root_seed (matched or contrasted per type)
members      list  2 member dicts {record_id|root_id|quad_id, label|correct, ...}
outcome_diff | outcome_equiv  str
root_key     str   pair root key for disjointness hashing
split_p      "train_pairs" | "eval_pairs"  SHA-256(seed) deterministic
```

## Bank input schema (read-only, unsealed splits)

nb43/inky: `H_6 (N,V,d) float16`, `margins (N,V)`, `gt_label (N,)`, `root_idx`, `variant_idx`
(0 orig 1 flip 2 rewrite 3 flip_rewrite; rows root-major variant-minor). basil: `prefill_last
(N,6,2048)`, `diff_block_mean (N,6,6,2048)` dual clock, records with `verification.correct`,
`prompt_tokens`, `family`, `root_id`. dory: `visits (N,4,2560)`, `final (N,2560)`, records with
`logit_margin_yes_no`, `gold_binding`, `prompt_tokens`, `quad_id`, `split`, `nested_regime`.

Outcome definitions: nb43/inky signed gold margin `s = where(gt_label==1, margins, -margins)`,
terminal correct `s[:,-1]>0`; basil `verification.correct`; dory `err = (logit_margin_yes_no>0) !=
(gold_binding==1)`, correct = err==0.

## Receipt label schema (from `labels_receipt.json`)

row fields: shard, record_id, tier, transition_class, label (gain/harm/irrelevant/unknown),
verified_status, externally_checked, inferred_from_terminal_prose, margin_recovery, tv_shift,
verdict_flip, patch_site, counterfactual_root_id, audit_reserve_sham, tau_margin_train_locked.
Gates: tier CAUSAL_MEASURED_TRAJECTORY AND externally_checked AND NOT inferred_from_terminal_prose
AND NOT audit_reserve_sham.

## Invariants of the schema itself

* deterministic replay: rerun scripts in order synth -> labels -> build_pairs -> run_eval reproduces the
  same numbers given the same bank files (fixed seeds, no wall-clock RNG, no timestamps in receipts;
  SHA-256 manifest check asserts bank-file integrity before any read).
* root-disjoint: fit roots ∩ eval roots = empty; pair roots hash-disjoint train/eval.
* sealed reserves: 0 reads enforced by guard (receipt `sealed_reads = 0` per bank).
