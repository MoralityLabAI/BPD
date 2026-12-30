# NK-RIVER-01 LABELS — BPD labels from available causal intervention receipts

Label vocabulary: **verified gain / harm / irrelevant / unknown**. Labels come ONLY from existing
`CAUSAL_MEASURED_TRAJECTORY` receipts (Beholder hive shards, 10-field contract); **never equate
probe coherence with causality** (hard invariant). Prose receipts (`PROSE_ANNOTATION_UNMEASURED`)
are never mixed with causal labels.

Primary label = `external_verifier_result.transition_class` mapped as:

| transition_class | label | receipt semantics |
|---|---|---|
| RESOLVE | gain | transition resolved toward the correct semantic outcome |
| PRESERVE_VALID | irrelevant | patch preserved validity; no gain, no harm |
| REINFORCE_WRONG | harm | transition reinforced the wrong outcome |
| REGRESS | harm | transition regressed away from correct |
| UNKNOWN | unknown | verifier undecidable |

Label gates: `externally_checked = true`, `inferred_from_terminal_prose = false` (0 prose-inferred
records in the causal shards), `record_tier = CAUSAL_MEASURED_TRAJECTORY`, audit-reserve sham records
excluded. Script `labels.py` -> `receipts/labels_receipt.json`.

## Counts (causal rows after gates: 618)

| label | count |
|---|---|
| harm | 212 |
| gain | 134 |
| irrelevant | 165 |
| unknown | 107 |

Per shard (before gates): nb43_dev_sample_shard 336 records (PRESERVE_VALID 82, UNKNOWN 59,
RESOLVE 80, REINFORCE_WRONG 72, REGRESS 43; verdict_flip true 50 / false 286; audit-reserve shams 24);
inky_dev_sample_shard 288 records (REINFORCE_WRONG 92, PRESERVE_VALID 76, UNKNOWN 57, RESOLVE 46,
REGRESS 17); stagecraft/prime_env/terminal_trace shards 16 records each; annotation prose shard 8
records excluded from the causal tier.

## Intervention magnitude matching

`measured_intervention_receipt.margin_recovery`, `tv_shift`, `verdict_flip` are reported per class;
labels are claimed only where the receipt itself is measured live (`measured_live = true`) and the
magnitude is the receipt's own (nb43 shard margin_recovery means 0.999-1.001, range 0.929-1.083;
inky shard margin_recovery ranges -10..10 with class means 0.39 (UNKNOWN) to 1.36 (REGRESS) — wider, so inky labels carry magnitude caveats
and are not pooled with nb43 in magnitude-matched contrasts). tv_shift means by class (nb43 shard):
RESOLVE 0.193, PRESERVE_VALID 0.109, UNKNOWN 0.100, REGRESS 0.026, REINFORCE_WRONG 0.015 —
harm classes carry the smallest tv_shift in this shard (negative finding: magnitude does not
monotone with label valence there).

## Sham controls

* Audit-reserve shams: records with `compressed_state.raw_audit_reserve_included = true` (24 in the
  nb43 shard, 24/288 inky shams) are excluded from the causal label tier and counted
  as shams.
* BEHOLDER-01/bae03 `CTRL_mean_ablation` `matched_norm_rand` controls (verbatim from
  `bae03/receipts/bae03_wp3_live_interventions.json`): matched-norm random interventions carry
  flip_rate and mean_abs_delta_logit comparable to real patches; label claims require the real
  patch to beat its matched-norm random sham on the same probe, which no coherence probe here
  substitutes for.

## Binding check (receipts <-> banks)

Receipt transition classes bind to bank per-visit signed margins: nb43 dev shard v5 gain/harm
45/45 concordant with bank terminal correctness; per-visit PRESERVE_VALID 82/82, REGRESS 43/43,
REINFORCE_WRONG 72/72, RESOLVE 80/80 concordant with visit-correct sign; inky shard 231/231 (UNKNOWN
skipped). This binding is what allows receipt labels to label bank plays in pair tests without
new interventions.
