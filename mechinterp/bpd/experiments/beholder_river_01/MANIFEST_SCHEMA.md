# BEHOLDER-RIVER-01 corpus manifest schema (deterministic, root-disjoint)

Manifest fields per shard/record, deterministic JSON Lines with blake3+sha256 content-addressed
shard headers (hive_schema.py contract, roadmap S2.2): checkpoint_hash, lsa, root
(root_id, seed, task_family, split, independent_unit, sealed_reserve_check), token_span
(byte_start, byte_end, token_start, token_end, span_sha256, window_w), visit (pass_idx,
diff_step_t iff has_diffusion_clock, visit_idx, phys_layer, site_name),
compressed_state (codec_id, wire_bytes, code_sha256, code_b64, nmse, tv,
raw_audit_reserve_included), successive_state_delta (...), measured_intervention_receipt
(measured_live, patch_site, counterfactual_root_id, margin_recovery, verdict_flip, tv_shift,
receipt_sha256; null on unmeasured prose), external_verifier_result (verifier_id,
verified_status, transition_class, externally_checked, inferred_from_terminal_prose=false),
uncertainty (calibrated_prob, brier_head_ref, support_score, in_support,
abstained_unknown, calibration_split_id).

Tier partition CAUSAL_MEASURED_TRAJECTORY / PROSE_ANNOTATION_UNMEASURED /
CODA_EVIDENCE_BOUND_REPORT at record AND shard level; hard invariant never mix unmeasured
prose with causal labels. Raw tokens counted separately from independent causal examples:
manifest reports T_raw_serialized_tokens, P_observer_patches, n_causal_independent_roots,
transitions_per_root, independence divisor d, rho tokens-per-causal-example.
Numbers filled from strandA receipt audit (commit-pinned); placeholders marked UNFILLED until
strandA report integrated; negative findings preserved verbatim in NEGATIVES.md.
