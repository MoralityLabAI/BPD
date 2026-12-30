# BEHOLDER-RIVER-01 strand A — receipt audit inventory (Beholder hive)

Strand A scope only: inventory and audit the existing Beholder-hive receipts in the local clone
`C:/Users/patri/Documents/GitHub/MoralityLabAI/BPD` (remote `MoralityLabAI/BPD`), branch
`research/beholder-river-01-strandA` (branch point `49b6bfd15e2154b70ea6a045ccee424a820428a1` = PR #461 head,
ref `pr461`; merge-base with current HEAD `ab93e4da986beef87897f8d1244c7fe7564b5bde` is `ab93e4da` itself, so the
branch carries current HEAD as ancestor). Roadmap pin: commit `4da8067dc8d968f9e0e4c0557ce6dbc5981d282c`,
`mechinterp/bpd/experiments/beholder01/ROADMAP.md`. CPU-only, existing data only, no GPU, no paid compute, sealed
reserves untouched (0 reads; every audited receipt itself claims `protected_reserves_reads = 0`, re-checked below).

Receipt files audited: **45** — 40 under `mechinterp/bpd/experiments/{beholder01,beholder_hive_02,beholder_gln_qual_01}/receipts/`
plus the 5 BAE/SAE/BLC/BPD source receipts that the roadmap bootstrap registry
`receipts/beholder_e_bootstrap_registry.json` verifies (`source_receipts_verified`, `../bae_corpus_01/...`), all present
with SHA-256 + byte size matching the registry when resolved from `beholder01/`. Anchors whose receipts are NOT present
locally (BAE-01 `da63520f`, BAE-04-INKY `af1bc525`, BAE-05-NANBEIGE `28701db7`, CENTIPEDE-BLC-BAE-01 `222f55b7`,
POSITRON-01/02 `889e4cb6`/`be90b2fb`, BLC-23 `3fea310d`, BLC-24 `b7d6575c`, LSA-02 `LoopedTransformers@47c7b70d`)
are excluded per the task's "if present" rule; their commits are not objects in this clone.

## 1. Receipt inventory manifest (MD form; machine form in `manifest.json`)

Tiers per the BEHOLDER-HIVE-01 contract: `CAUSAL_MEASURED_TRAJECTORY`, `PROSE_ANNOTATION_UNMEASURED`,
`CODA_EVIDENCE_BOUND_REPORT`. 10-field contract: checkpoint_hash, lsa, root, token_span, visit, compressed_state,
successive_state_delta, measured_intervention_receipt, external_verifier_result, uncertainty.

| # | receipt file (repo-relative) | kind | CAUSAL_MEASURED_TRAJECTORY | PROSE_ANNOTATION_UNMEASURED | CODA_EVIDENCE_BOUND_REPORT | 10-field binding (record level) | receipt-level 10-field keys present |
|---|---|---|---|---|---|---|---|
| 1 | `beholder01/receipts/beholder_arch_sizing.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 2 | `beholder01/receipts/beholder_cpu_qualification.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 3 | `beholder01/receipts/beholder_e_bootstrap_registry.json` | bootstrap_registry | 0 | 0 | 0 | no hive records (n/a) | checkpoint_hash,lsa |
| 4 | `beholder01/receipts/data_economics_and_codec_audit.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 5 | `beholder01/receipts/evalmath_beholder_qualification.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 6 | `beholder01/receipts/hive_schema_adversarial_audit.json` | adversarial_audit_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 7 | `beholder01/receipts/sample_hive_shards/annotation_prose_unmeasured_shard/manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 8 | `beholder01/receipts/sample_hive_shards/annotation_prose_unmeasured_shard/records.jsonl` | hive_shard_payload | 0 | 8 | 0 | all 10 present (n=8 records) | checkpoint_hash,lsa,root,token_span,visit,compressed_state,successive_state_delta,measured_intervention_receipt,external_verifier_result,uncertainty |
| 9 | `beholder01/receipts/sample_hive_shards/prime_env_causal_shard/manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 10 | `beholder01/receipts/sample_hive_shards/prime_env_causal_shard/records.jsonl` | hive_shard_payload | 16 | 0 | 0 | all 10 present (n=16 records) | checkpoint_hash,lsa,root,token_span,visit,compressed_state,successive_state_delta,measured_intervention_receipt,external_verifier_result,uncertainty |
| 11 | `beholder01/receipts/sample_hive_shards/stagecraft_causal_shard/manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 12 | `beholder01/receipts/sample_hive_shards/stagecraft_causal_shard/records.jsonl` | hive_shard_payload | 16 | 0 | 0 | all 10 present (n=16 records) | checkpoint_hash,lsa,root,token_span,visit,compressed_state,successive_state_delta,measured_intervention_receipt,external_verifier_result,uncertainty |
| 13 | `beholder01/receipts/sample_hive_shards/terminal_trace_causal_shard/manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 14 | `beholder01/receipts/sample_hive_shards/terminal_trace_causal_shard/records.jsonl` | hive_shard_payload | 16 | 0 | 0 | all 10 present (n=16 records) | checkpoint_hash,lsa,root,token_span,visit,compressed_state,successive_state_delta,measured_intervention_receipt,external_verifier_result,uncertainty |
| 15 | `beholder_hive_02/receipts/evalmath_hive02_qualification.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 16 | `beholder_hive_02/receipts/real_codec_causal_fidelity.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 17 | `beholder_hive_02/receipts/real_observer_head_to_head.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 18 | `beholder_hive_02/receipts/real_patch_yield_and_export.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | checkpoint_hash,lsa |
| 19 | `beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 20 | `beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/records.jsonl` | hive_shard_payload | 288 | 0 | 0 | all 10 present (n=288 records) | checkpoint_hash,lsa,root,token_span,visit,compressed_state,successive_state_delta,measured_intervention_receipt,external_verifier_result,uncertainty |
| 21 | `beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 22 | `beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl` | hive_shard_payload | 336 | 0 | 0 | all 10 present (n=336 records) | checkpoint_hash,lsa,root,token_span,visit,compressed_state,successive_state_delta,measured_intervention_receipt,external_verifier_result,uncertainty |
| 23 | `beholder_gln_qual_01/receipts/beholder_gln_qual_01_receipt.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 24 | `beholder_gln_qual_01/receipts/evalmath_preflight_summary.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 25 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_marginreg_base_plus_gln_vs_base_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 26 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_marginreg_base_plus_gln_vs_base_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 27 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_marginreg_gln_pcurv_vs_jacobian_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 28 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_marginreg_gln_pcurv_vs_jacobian_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 29 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_premconv_base_plus_gln_vs_base_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 30 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_premconv_base_plus_gln_vs_base_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 31 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_premconv_gln_nonnormal_vs_jacobian_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 32 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_premconv_gln_nonnormal_vs_jacobian_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 33 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_base_plus_gln_vs_base_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 34 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_base_plus_gln_vs_base_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 35 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_gln_trio_vs_jacobian_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 36 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_gln_trio_vs_jacobian_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 37 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_gln_trio_vs_pca_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 38 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_gln_trio_vs_pca_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 39 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_pcaridge_plus_gln_vs_pcaridge_pilot.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 40 | `beholder_gln_qual_01/receipts/evalmath/nb43_dev_termfail_pcaridge_plus_gln_vs_pcaridge_preflight.json` | experiment_receipt | 0 | 0 | 0 | no hive records (n/a) | none |
| 41 | `bae_corpus_01/ASTRA_MANIFEST.json` | source_receipt_registry_referenced | 0 | 0 | 0 | no hive records (n/a) | none |
| 42 | `bae_corpus_01/data_farm_manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 43 | `bae_corpus_01/frozen_observers_manifest.json` | hive_shard_manifest | 0 | 0 | 0 | no hive records (n/a) | none |
| 44 | `bae_corpus_01/math_corpus/geometry_and_spectra.json` | source_receipt_registry_referenced | 0 | 0 | 0 | no hive records (n/a) | none |
| 45 | `bae_corpus_01/scores/basil_observer_results.json` | source_receipt_registry_referenced | 0 | 0 | 0 | no hive records (n/a) | none |

Totals across all 45 receipt files: **CAUSAL_MEASURED_TRAJECTORY 672, PROSE_ANNOTATION_UNMEASURED 8,
CODA_EVIDENCE_BOUND_REPORT 0** (680 hive records, all inside the 6 shard payloads; every other receipt file carries
zero hive records). Binding fields at record level: all 10 contract fields present as keys in **every** hive record of
all 6 shards (key-presence 680/680 per field; the only null-valued contract field is
`measured_intervention_receipt = null` on all 8 PROSE records, which the hard invariant requires). Receipt-level
10-field key presence for non-shard receipts is listed per file in the table above (`none` = the receipt carries
aggregate measurements, not hive records; shard `manifest.json` files bind checkpoint_hash/lsa through their
`intern_table`, see `manifest.json` → `shards`).

## 2. Shard-level binding (repo validator, CPU-only, read-only)

`hive_schema.unpack_and_verify_shard` passes on all 6 shards (cryptographic + tier + hard-invariant checks). Per shard:
roots, records, tier, checkpoint binding (intern table), transition-class counts are in `manifest.json` → `shards`.
Independent re-check of the hard invariant ("Never mix unmeasured prose with causal labels") over all 680 records:
0 violations (PROSE records: receipt null, `externally_checked=false`, `transition_class=UNKNOWN`, no causal keys;
CAUSAL records: `measured_live=true`, `externally_checked=true`, `inferred_from_terminal_prose=false`, no unmeasured-prose
keys). Basil dual-clock invariant: prime_env 16/16 records `has_diffusion_clock=true` with finite `diff_step_t` in
[0,1]; all other shards `false` with `diff_step_t` null/absent. Sealed-reserve/seed-band collisions: 0 in every shard
manifest (`seal_check.collisions == 0`, 13 reserves checked).

Adversarial-audit rerun (repo's own `bootstrap_beholder_e.run_adversarial_schema_audit`, CPU-only): 300 cases =
60 valid ACCEPT + 240 adversarial REJECT, precision 1.0, recall 1.0, f1 1.0, `all_assertions_passed=true`;
summary and all 300 `case_outcomes` equal the committed receipt `receipts/hive_schema_adversarial_audit.json` field for
field. Repo pytest suites, CPU-only: beholder01 7 passed, beholder_hive_02 7 passed, beholder_gln_qual_01 8 passed.
`SHA256SUMS.txt`: beholder01 0 mismatches (disk and git blob), beholder_hive_02 0 mismatches; beholder_gln_qual_01
fails — see NEGATIVE_FINDINGS.md #1.

Registry↔shard binding: all 4 beholder01 sample shards match the registry's `sample_hive_shards_and_raw_audit_reserve`
digests (shard_sha256, shard_blake3, payload_sha256, records_merkle_sha256, n_records, n_independent_roots, shard_id,
shard_tier); shard-header interning savings 1984+4432+4160+4704 = **15,280 B** matches the ROADMAP §2.2 claim. The two
committed beholder_hive_02 dev-sample shards match `real_patch_yield_and_export.json` `committed_dev_sample_shard`
digests (records.jsonl / manifest.json SHA-256 and byte size).

## 3. Examples bound to model/checkpoint, token position, loop visit, intervention, verifier root, information budget

Full machine-readable samples (file + line in `records.jsonl` + all 10 fields resolved through the shard intern table)
are in `manifest.json` → `samples` (first record of each of the 6 shards). Representative filled bindings:

| shard payload (file, line) | record_id | tier | model/checkpoint | token position | loop visit | intervention | verifier root | information budget |
|---|---|---|---|---|---|---|---|---|
| `beholder01/receipts/sample_hive_shards/prime_env_causal_shard/records.jsonl` line 1 | `bh01_pe_dev_2110001_t020_v2` | CAUSAL | `hf:Rhine-AI/basil-1b@4a6f256d…` sha256 `6de4d8a5…31f0b92`, weights_unchanged=true, lsa `P2 R5^4 C7` dual_diffusion clock | byte 0–54, token 0–16, W=16, span_sha256 `7135c6e1…3186a` | pass 0, visit_idx 2, phys_layer 6, site `core_v0`, diff_step_t 0.20 | `counterfactual_root_id bh01_pe_cf_2110001`, patch_site `core_v0@t=0.20`, margin_recovery 0.41, verdict_flip false, tv_shift 0.0105, receipt_sha256 `1e883556…e956` | verifier `prime_env_symbolic_state_verifier.v1`, VERIFIED_PASS, RESOLVE, externally_checked=true, inferred_from_terminal_prose=false | codec `centipede_coda_ctx_w16_int8_32b_v1` 32 B wire, nmse 0.3016; uncertainty calibrated_prob 0.76, brier_head_ref `basil_1b::core_t050::centipede_coda_ctx_s1101`, calibration_split `bae_corpus_01_basil_cal_t050` |
| `beholder_hive_02/receipts/exported_hive_shards/inky_dev_sample_shard/records.jsonl` line 1 | `centipede_inky_ndif_dev_s1202065_orig_v0` | CAUSAL | `thinkingmachines/inkling-2-mini@af1bc525…` sha256 `aa82beec…ed7e98`, lsa `P6 R12^3 C6 (MoE 26B/3.4B active)` | byte 0–50, token 203–204, W=1 | pass 0, visit_idx 0, phys_layer 11, site `p0_B1_L11` | `counterfactual_root_id centipede_inky_ndif_dev_s1202065_flip`, patch_site `p0_B1_L11`, margin_recovery 1.175334, verdict_flip false, tv_shift 0.002017 | verifier `centipede_blc_stagecraft_o1o2o3_verifier.v1`, VERIFIED_CORRECT, PRESERVE_VALID (gt_label=1, o1/o2/o3=1), externally_checked=true | codec `bibae_positron_fp16_64b_v1` 64 B wire nmse 0.037782, raw_audit_reserve_included=true; uncertainty calibrated_prob 0.494823, brier_head_ref `inky_ndif::bibae_positron_64b::platt_train_locked` |
| `beholder_hive_02/receipts/exported_hive_shards/nb43_dev_sample_shard/records.jsonl` line 1 | `centipede_nb43_dev_s1201501_orig_v0` | CAUSAL | `Nanbeige/Nanbeige4.3-3B@1839e48b…` sha256 `f7dfdb90…520403`, weights_unchanged=true, lsa `P0 R22^2 C0 + InterLoopRMSNorm` tied_22layer_2loop_rmsnorm | byte 0–42, token 203–204, W=1, span_sha256 `d469c5fc…a8130` | pass 0, visit_idx 0, phys_layer 7, site `p0_B07`, no diffusion clock | `counterfactual_root_id centipede_nb43_dev_s1201501_flip`, patch_site `p0_B07`, margin_recovery 1.000895, verdict_flip false, tv_shift 0.000525 | verifier `centipede_blc_stagecraft_o1o2o3_verifier.v1`, VERIFIED_CORRECT, PRESERVE_VALID, externally_checked=true | codec `bibae_positron_fp16_64b_v1` 64 B wire nmse 0.042264 tv 1.1e-05 reserve_included=true; uncertainty calibrated_prob 0.513775 brier_head_ref `nb43::bibae_positron_64b::platt_train_locked` |

PROSE example (contract-null by design): `beholder01/receipts/sample_hive_shards/annotation_prose_unmeasured_shard/records.jsonl`
line 1 `bh01_prose_dev_2130001_note0`: model `lsa02:reference_looped_decoder@47c7b70d` sha256 `d155f4c3…b6aa1`,
token 0–20/byte 0–99 W=16, visit pass 1 visit_idx 13 site `coda_prose_observation_only` (no diffusion clock),
`measured_intervention_receipt = null`, verifier `none_unmeasured_prose` UNMEASURED_PROSE_ONLY / UNKNOWN /
externally_checked=false, wire_bytes 0, prose_annotation advisory_only=true note_text "Annotator observes apparent
hesitation in reasoning prose; hypothesis only, no live patch measured.", uncertainty abstained_unknown=true
in_support=false support_score 0.0.

Per-shard transition-class counts (independent causal labels carried by the shards) are in `manifest.json` → `shards`;
e.g. nb43 dev-sample shard 336 records over 14 roots with PRESERVE_VALID 82 / RESOLVE 80 / REINFORCE_WRONG 72 /
REGRESS 43 / UNKNOWN 59, task_family strata orig/flip/rewrite/flip_rewrite 84 each.

## 4. Raw-token counts vs independent causal examples per bank (distinct units, never conflated)

The receipts' own unit-separation contract (`beholder01/receipts/data_economics_and_codec_audit.json`,
`observer_patch_vs_language_token_accounting.unit_separation_contract`) states verbatim: observer patch =
"Continuous 256-dim BF16 activation vector (512 B raw) anchored at exact (checkpoint_hash, lsa_word, root_idx, visit_idx,
token_span)"; ordinary language token = "Discrete vocabulary ID (2-4 B raw uint16/uint32) indexed by (doc_id,
token_pos). NEVER equated with observer patches."; effective_n = "independent_roots ONLY; neither patches nor language
tokens multiply statistical N." Ordinary-language token counts are NOT derivable from these receipts (no doc/token
corpus counts); the raw unit the receipts do count per bank is raw visit-token vectors (`n_visit_token_vectors`) and
observer patches (`n_observer_patches_256`), which must not be read as causal N.

Per bank (source receipts in parentheses), raw visit-token vectors vs independent causal examples (independent roots):

| bank | raw visit-token vectors | independent roots (causal N) | plays | observer patches 256 | source |
|---|---|---|---|---|---|
| bae_corpus_01 arm 30m_q1_ord (`gimme:QWEN-GIMME-02/30M/Q1_ord_step610`) | 249,856 | 512 | 1,952 | 999,424 | `beholder_hive_02/receipts/real_patch_yield_and_export.json` manifest_yield_audit.arms.30m_q1_ord.totals |
| bae_corpus_01 arm 30m_q2_ord | 249,856 | 512 | 1,952 | 999,424 | same |
| bae_corpus_01 arm basil_1b (dual-clock) | 110,592 | 96 | 384 | 884,736 | same |
| bae_corpus_01 arm stock_qwen08b | 218,624 | 512 | 1,952 | 874,496 | same |
| 4 arms pooled | 828,928 contextual visit-token vectors | 512 unique non-sealed independent roots | 6,240 arm plays pooled | 3,758,080 | same (`totals_across_4_arms`) |
| centipede inkling-2-mini-ndif bank | (split sums not keyed in receipt; bank totals) | 144 | 576 | 31,104 (3,456 visit records) | same `live_centipede_export.inkling_2_mini_ndif.totals` |
| centipede nanbeige4.3-3B bank | (not keyed) | 800 | 3,200 | 230,400 (19,200 visit records) | same `nanbeige_43_3b.totals` |
| centipede both banks pooled | — | 944 | 3,776 | 261,504 observer patches / 22,656 visit records | same `combined_live_exported` |

GLN-qual banks carry causal-example cohorts per target split instead (roots = independent units), e.g. nb43
terminal_failure dev 400 obs / 100 roots, confirm 800 obs / 200 roots (receipt
`beholder_gln_qual_01/receipts/beholder_gln_qual_01_receipt.json` banks.*.target_suite_1_failure_prediction.*.splits;
full per-bank table in `manifest.json` → `banks.gln_banks`). Raw token-vector counts are not derivable from the GLN
receipts (zero token fields); do not conflate their per-root bootstrap rows (100 pilot rows per contrast, unit_id
`nb43_dev_root_XXXX`) with hive records — they are paired-effect pilot rows, not hive tiers.

Cross-corpus patch yield (same receipt `cross_corpus_patch_yield_comparison`): bae_corpus_01 4-arm total 3,758,080
patches/256 + centipede live 261,504 = combined measured real patches 4,019,584 = 4.02% of the M1 100M-patch target
(`fraction_of_milestone_1_100M_target = 0.040196`).

## 5. Files that fail binding

See `NEGATIVE_FINDINGS.md` (verbatim findings preserved there). Headline: no hive shard payload fails binding; the
failures are (1) `beholder_gln_qual_01` SHA256SUMS line-ending binding (8 preflight receipts CRLF-bound, unsatisfiable
cross-host), (2) embedded coda sample reports with causal claims in `beholder_cpu_qualification.json` and
`real_observer_head_to_head.json` missing CODA binding fields, (3) registry anchor causal-key quoting outside hive
records, (4) GLN/bank receipts without checkpoint-hash binding whose 17+ bank input files are absent locally,
(5) zero real CODA_EVIDENCE_BOUND_REPORT records anywhere in the existing hive.
