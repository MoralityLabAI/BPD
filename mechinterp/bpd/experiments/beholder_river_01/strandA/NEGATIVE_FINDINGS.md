# BEHOLDER-RIVER-01 strand A — negative findings (binding failures), verbatim preserved

Scope: existing Beholder-hive receipts audited read-only on branch `research/beholder-river-01-strandA`
(base `49b6bfd1`, PR #461 head). Nothing here modifies any receipt; sealed reserves untouched (0 reads).
Findings are ordered by severity. Verbatim text is quoted exactly as it appears in the receipt files.

## NF1. `beholder_gln_qual_01/SHA256SUMS.txt` fails binding on every host (line-ending inconsistency)

`beholder01/` and `beholder_hive_02/` pin `* text=auto eol=lf` in their `.gitattributes`
("Pin LF line endings for reproducible SHA-256 receipts across Windows and Linux");
`beholder_gln_qual_01/` has **no** `.gitattributes`, and this clone runs `core.autocrlf=true`.

Result of `sha256sum`-style verification over all 23 entries:

* 15 entries bind the **git-blob LF bytes** (`git show HEAD:<file>` SHA-256 matches the sum). On this Windows
  checkout those files are CRLF on disk, so disk-hash verification fails for all 15 (e.g.
  `gln_diagnostics.py`: sum `e387d74b60c3896c3d8837ce86ca35e4d01389dd3c935794efd8382aff9fcab6` = LF blob;
  working-tree CRLF file hashes `8c7ba71692faa0b7e7fb843a3cf49cd53e0400fceafdb93d644ef0a250606459`).
* 8 entries bind the **CRLF working-tree bytes**; their git blobs (LF, autocrlf-normalized at commit time) hash
  differently, so a fresh LF checkout (Linux/macOS) fails these 8. Verbatim sums file line, e.g.:

  `d1339171dbc77ddf927051524537e490a68bb3e77f40652f951e8bb18fa25876  receipts/evalmath/nb43_dev_marginreg_base_plus_gln_vs_base_preflight.json`

  Disk (CRLF, 1613 bytes) SHA-256 = `d1339171dbc77ddf927051524537e490a68bb3e77f40652f951e8bb18fa25876` (matches the sum);
  git blob (LF, 1580 bytes) SHA-256 = `dc1447ea602f6f1fab891174b0696e0001c323113e4dcdf511eb9eaa81603a79` (does not match).
  The same disk-vs-blob split holds for all 8 preflight receipts:
  `nb43_dev_marginreg_base_plus_gln_vs_base_preflight.json`, `nb43_dev_marginreg_gln_pcurv_vs_jacobian_preflight.json`,
  `nb43_dev_premconv_base_plus_gln_vs_base_preflight.json`, `nb43_dev_premconv_gln_nonnormal_vs_jacobian_preflight.json`,
  `nb43_dev_termfail_base_plus_gln_vs_base_preflight.json`, `nb43_dev_termfail_gln_trio_vs_jacobian_preflight.json`,
  `nb43_dev_termfail_gln_trio_vs_pca_preflight.json`, `nb43_dev_termfail_pcaridge_plus_gln_vs_pcaridge_preflight.json`.

Binding verdict: `SHA256SUMS.txt` of `beholder_gln_qual_01` is **unsatisfiable on any single host** (15/23 fail on a
CRLF checkout, 8/23 fail on an LF checkout); 8 receipt files FAIL checksum binding to their committed git blobs.
`beholder01` (0 mismatches, disk and blob) and `beholder_hive_02` (0 mismatches) are clean.

## NF2. Embedded coda sample reports carry causal claims without CODA binding fields

`beholder01/receipts/beholder_cpu_qualification.json` → `coda_audit.in_support_example.sample_report` (and
`missing_support_ood_example`) and `beholder_hive_02/receipts/real_observer_head_to_head.json` →
`coda_audit.sample_report` embed evidence-coda reports (`coda_version: beholder01.evidence_coda.v1`,
`coda_cannot_mutate_heads: true`) whose claims assert causal labels while binding only shard/root/regime/span/visits.
Missing for the 10-field contract / CODA_EVIDENCE_BOUND_REPORT tier: checkpoint sha256 + model_revision, token
byte/token positions, visit pass/site wiring per claim, verifier id + verified_status + externally_checked,
compressed-state wire budget, `source_record_digests`, `head_measurement_refs`. Verbatim provenance tags and claims:

* cpu_qualification in-support example, provenance values verbatim: shard_id `beholder01_cpu_qual_v1`, root_id `heldout_root_000_A1_inky_3pass`, arch_regime `A1_inky_3pass`, visit_ids `[0,1,2,3,4,5,6,7,8]`, span_id `visits_0_8`; claims verbatim: provenance_tag `[shard=beholder01_cpu_qual_v1 root=heldout_root_000_A1_inky_3pass regime=A1_inky_3pass span=visits_0_8 visits=0..8]`, `{"claim_id": "blc_transition_state", "measured_class": "RESOLVE", "measured_prob": 0.837882}` and `{"claim_id": "causal_intervention_prediction", "measured_margin_shift": 0.735732, "measured_positive_sign_prob": 0.949928, "measured_support_prob": 0.993494}`; rendered prose verbatim (single line in file): `[shard=beholder01_cpu_qual_v1 root=heldout_root_000_A1_inky_3pass regime=A1_inky_3pass span=visits_0_8 visits=0..8] IN_SUPPORT: BLC=RESOLVE (p=0.8379; P(RESOLVE)=0.8379, P(REINFORCE_WRONG)=0.0168); intervention_margin=+0.7357 (POSITIVE, p_pos=0.9499, support=0.9935); fit=(masked_r2=0.7175, next_state_r2=0.8603).`
* head_to_head sample, provenance values verbatim: shard_id `centipede_nb43_dev`, root_id `nb43_dev_root_0000`, arch_regime `Nanbeige4.3-3B (2-pass recurrent, 3072d, 6 visits)`, visit_ids `[0,1,2,3,4,5]`, span_id `v0..v5`; claim verbatim provenance_tag `[shard=centipede_nb43_dev root=nb43_dev_root_0000 regime=Nanbeige4.3-3B (2-pass recurrent, 3072d, 6 visits) span=v0..v5 visits=0..5]` with `{"claim_id": "blc_transition_state", "measured_class": "PRESERVE_VALID", "measured_prob": 0.959051}` and `causal_intervention_prediction` with `"measured_margin_shift": -3.663339`.

Binding verdict: these two receipt files FAIL CODA_EVIDENCE_BOUND_REPORT binding for their embedded causal coda prose
(missing fields above); they are not `record_tier`-tagged hive records, so the fail-closed validator does not catch them.

## NF3. Bootstrap registry quotes causal measurement keys outside hive records

`beholder01/receipts/beholder_e_bootstrap_registry.json`, lineage anchor `BAE-04-INKY` `key_measurements`, verbatim:
`"stage3_looped_bibae_swap": {"causal_fc": 0.926, "full_state_ceiling": 0.7, "margin_recovery": 0.621, "params": 599000,
"sae_unsup_verdict_flip_rate": 0.15, "verdict_flip_rate": 0.75, "wire_bytes": 252}` — causal label keys
(`causal_fc`, `margin_recovery`, `verdict_flip_rate`) appear in registry prose outside any hive record, without the
10-field binding. Not a validator violation (registry is not a hive record), but a binding caveat for corpus reuse.
Minor path-binding caveat in the same file: `source_receipts_verified` keys are relative
`"../bae_corpus_01/ASTRA_MANIFEST.json"` etc., which resolve from `beholder01/` (verified: all 5 SHA-256 + bytes match)
but NOT from `receipts/` where the registry itself lives; a reader resolving from `receipts/` finds no file.

## NF4. GLN-qual receipt: banks bound by name and input-file hash only; checkpoint_hash absent; bank files not in clone

`beholder_gln_qual_01/receipts/beholder_gln_qual_01_receipt.json` contains **zero** occurrences of `model_revision` or
`checkpoint` (grep count 0). Banks are identified by `arch_description` strings verbatim, e.g.
`"Nanbeige4.3-3B (2-pass recurrent, 6 visits x 3072d, real InterLoopRMSNorm)"`, `"Inkling-2-Mini (NDIF 3-pass recurrent,
6 visits x 2304d)"`, `"Basil-1B BF16 (6 visits x 2048d + 6x6 dual-clock diff_block_mean, strictly dev-only)"`,
`"dory-1.0-4b (4 visits x 2560d, strictly dev-only)"`, `"huginn-0125 (4 visits x 5280d, strictly dev-only)"` — no
checkpoint SHA-256 / model revision binding per bank. Its `input_sha256_manifest` records 17 bank files by SHA-256
(e.g. `"nb43_full_train_dev_train.npz"`, `"inky_ndif_full_train.npz"`, `"cal_96_activations.npz"`,
`"suite1_dory-1.0-4b_activations.npz"`, `"suite1_huginn-0125_records.jsonl"`), but **none of the 17 files exist in this
clone** (repo-wide search: 0 `.npz` / bank files under `mechinterp/bpd/experiments`), so the receipt's bank inputs cannot
be re-verified locally; binding rests on unverifiable-external-file hashes plus name-only model identity. The experiment
REPORT.md governance row states verbatim: "Read-only archived `.npz` / `.jsonl` banks (`17` files audited by SHA-256)".

## NF5. hive_02 receipts: bank inputs external, staging volume unmounted (receipt's own verbatim note)

`beholder_hive_02/receipts/real_patch_yield_and_export.json` → `bae_corpus_01_yield_audit` verbatim:
`"bae_corpus_01_e_drive_mounted": false`; `live_e_drive_export_note` verbatim (single line in file): "External BAE-CORPUS-01 staging volume is unmounted on this host; exact yields are computed from SHA-256 verified repository manifests and the plug-in exporter `export_bae_corpus_01_staging` is verified end-to-end on synthetic schema-exact Qwen3.5-0.8B and dual-clock Basil-1B shards." Bank input files referenced by SHA-256 (`inky_ndif_full_*.npz`, `nb43_full_*.npz`,
`inky_ndif_extraction_receipt_full.json`, …) are absent from the clone (0 hits repo-wide), and
`real_codec_causal_fidelity.json` repeats the same external file hashes per bank without checkpoint-sha binding
(`model_label` strings only, e.g. `"thinkingmachines/inkling-2-mini (NDIF)"`). Binding caveat: live-bank yields are
manifest-derived, not staging-verified, on this host.

## NF6. Frozen-observer receipt leaks absolute Windows staging paths; files absent locally

`mechinterp/bpd/experiments/bae_corpus_01/frozen_observers_manifest.json` binds 34 observer checkpoints by SHA-256 but
records absolute staging paths verbatim, e.g. (JSON text, backslashes as stored) `"path": "E:\\bae_corpus_01_staging\\observers\\stock_qwen08b\\role_matched\\sae_per_visit_s1101.pt"`. `hive_schema._check_no_local_paths` rejects Windows drive paths in hive records
(`_WIN_DRIVE_PATH_RE`); this BAE receipt carries them outside hive records, and the `.pt` files are not in the clone
(binding by hash only). Same receipt family: `data_farm_manifest.json` `confirm_sealed_digest_only.path` verbatim
`"E:\\bae_corpus_01_staging\\data_farm\\confirm_sealed_digest_only.json"` (digest-only, 256 roots, unopened).

## NF7. CODA_EVIDENCE_BOUND_REPORT: zero real records anywhere in the existing hive

Repo-wide grep: `CODA_EVIDENCE_BOUND_REPORT` occurs only in `beholder01/{hive_schema.py,bootstrap_beholder_e.py,
contributor_adapters.py,ROADMAP.md}` and `receipts/hive_schema_adversarial_audit.json`. No committed shard payload and no
receipt file contains a real CODA-tier record (tier totals: CAUSAL 672, PROSE 8, CODA 0 across all 45 receipt files).
The only CODA-shaped objects are (a) adversarial cases — mode `M06_coda_report_missing_evidence_binding`, 24/24 REJECT,
rejection codes verbatim `CODA_MISSING_SOURCE_DIGESTS 9, CODA_MISSING_HEAD_REFS 5, CODA_INVALID_SOURCE_DIGEST 4,
CODA_INVALID_HEAD_REF 4, UNMEASURED_INTERVENTION_RECEIPT 2` — and (b) in-memory templates
(`contributor_adapters.build_coda_evidence_bound_report_record`). The roadmap's 10% evidence-bound-coda corpus stratum
therefore has **no committed receipts** to audit; strand-A binding inventory for that tier is empty by absence, not by
omission of the audit.

## NF8. Blocked / failed gates preserved verbatim (receipt files that fail their own gates, not binding)

* `beholder01/receipts/evalmath_beholder_qualification.json` → summary verbatim: `"anti_theta_gate_passed": false`, `"anti_theta_gate_status": "FAIL_ANTI_THETA_GATE"`,
  `"beholder_floor_status": "INFEASIBLE_NON_COMPENSATORY"`, `"confirmation_authorized": false`,
  `"evalmath_all_contrasts_blocked": true`, `"evalmath_total_contrasts_checked": 10`,
  `"evalmath_verdict_histogram": {"NO_POSITIVE_PILOT_SIGNAL": 4, "TARGET_BELOW_EFFECT_FLOOR": 6}`, `"m1_unlocked": false`,
  `"m4_hard_blocked": true`; certified 3D frontiers all `["CTRL_cheap_spectral_stats"]`.
  `beholder01/VERDICT.md` Banked Negative #1 verbatim (head): "`arXiv:2612.32780` Anti-Theta Gate Triggered Live
  (`FAIL_ANTI_THETA_GATE`): At toy scale (`350K` params, `N_train = 192`), `134`-param `CTRL_cheap_spectral_stats`
  (`0.937 ms/root`, `32.6×` faster) beats `Beholder_P2R6x2C2_looped` on overall `Acc` (`0.781 vs 0.708`), `IntFid`
  (`0.797 vs 0.736`), and `Brier` (`0.159 vs 0.218`), standing alone on all three certified 3D `MAM-02` frontiers …".
* `beholder_gln_qual_01/receipts/evalmath/*_preflight.json` (8 files) verbatim: `"confirmation_authorized": false,
  "compute_allocation_reason": "audit_split_and_root_provenance", "compute_allocation_verdict": null,
  "approx_worlds_for_80pct_power": null` and `"limits": "Normal-based power is planning only. A zero-effect zero-variance
  pilot cannot support extrapolating a hypothetical positive effect. Root and sham independence, symmetry, readout
  sealing, and the scientific effect floor require independent audits. Repeated outcomes within a root are never
  additional worlds."` (example: `nb43_dev_termfail_base_plus_gln_vs_base_preflight.json`); `evalmath_preflight_summary.json`
  carries `BLOCKED` 8.
* Sealed-reserve hygiene holds in every audited receipt (verbatim pattern `"protected_sealed_reserves_reads": 0`,
  `"sealed_reserves_reads": 0`, `"protected_reserves_reads": 0`); strand A added zero reads (0 new forward passes,
  CPU-only, `gpu_vram_mib: 0` in all execution envelopes re-checked).

## NF9. Pilot rows are paired-effect bootstrap rows, not causal example records

`beholder_gln_qual_01/receipts/evalmath/nb43_dev_*_pilot.json` (8 files) each carry 100 per-root pilot rows with values verbatim
`"paired_effect": "3/35779"`, `"sham_effects": ["0","0"]`, `"unit_id": "nb43_dev_root_0000"` (pretty-printed in the file) with
`"independent_unit": "nb43_dev_root"`, `"confirm_units_planned": 200`, `"heldout_sealed": false`. These rows are
bootstrap contrasts, not hive records and not causal-example counts; do not conflate them with tier records
(deliverable-4 distinction).
