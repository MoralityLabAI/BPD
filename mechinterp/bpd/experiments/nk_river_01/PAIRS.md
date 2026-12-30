# NK-RIVER-01 PAIRS — paired evaluable trajectories from existing receipts

Constructed from existing receipts only (hive shards + bank records); **no new expensive harvest**,
no new forward passes. Deterministic seed 20261230; root-disjoint train/eval pair split by SHA-256
hash of the pair root key (`split_of` in `build_pairs.py`). Manifest: `receipts/pairs_manifest.json`;
rows: `receipts/pairs.jsonl` (239 pairs: **154 Type A, 85 Type B**).

## Type A — same positions / same visits, DIFFERENT semantic outcomes (clock-matched)

| bank | pairs | construction |
|---|---|---|
| nb43 | 14 | receipt shard: same root seed + same visit v, variants orig vs flip share token span (203->204), transition labels gain vs harm |
| inky | 15 | same, inky dev sample shard |
| basil | 68 | dev_seen/dev_unseen records: same split + family + prompt_tokens bucket, different `verification.correct` across roots |
| dory | 57 | dev quads: same split + regime + prompt_tokens bucket, different decision error across probes |

Clock is identical within every pair by construction (visit index, token span/bucket, family);
outcome differs. A causal representation must separate them; the clock cannot.

## Type B — equivalent outcomes, DIFFERENT positions / visits (outcome-equivalent)

| bank | pairs | construction |
|---|---|---|
| nb43 | 22 | receipt shard: same transition label (gain) at different visit indices within same seed/variant |
| inky | 6 | same |
| basil | 9 | same outcome across different prompt_tokens buckets (64 vs 192) within split+family |
| dory | 48 | same decision outcome across different prompt_tokens buckets within split+regime |

Outcome is equivalent within every pair; position/visit clock differs. Position alone must not
separate them (clock purity test T2).

## Pair validation against bank outcomes

Receipt transition classes align with bank per-visit signed-margin outcomes: nb43 dev shard v5
gain/harm classes vs bank terminal correctness 45/45 concordant (11 UNKNOWN skipped); per-visit
PRESERVE_VALID 82/82 concordant with visit-correct, REGRESS 43/43 with visit-incorrect,
REINFORCE_WRONG 72/72, RESOLVE 80/80; inky shard 231/231 concordant (57 UNKNOWN skipped). This
binding is what lets receipt labels stand in for bank outcomes in pair tests.

## Root-disjointness

Representation fitting uses bank train-fit roots (nb43 roots 0..419 of train; inky roots 0..51;
basil cal_96 roots; dory cal_12_quads quads). All pair roots come from dev/unsealed splits
disjoint from fit roots; pair roots additionally hash-split train_pairs/eval_pairs for any
future within-pair CV. `assert` disjointness checks run in `run_eval.py` loaders where orders
allow.
