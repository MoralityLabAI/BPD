"""NDIF-P2-05: General-Purpose Single-Visit Block-State-Aware Readout Qualification.

Fixed interface, fixed visit schedule ([20, 24, 29, 32, 35, 36, 39, 41, 43, 44]),
and fixed unmodified official Phase 2 scoring rule.

Compares:
  - Arm 0 (Banked zero-weight baseline): `ilb_core_orth01` (0 B external weights)
  - Arm 1 (One prespecified block-state-aware candidate): `coda_self_decode_19`
    (0 B external weights; single-position native early-Coda L18..L19 self-decoder
     transporting (h, block_states) onto Inkling-2-Mini's canonical L20 entry plane)
  - Negative controls: `orth_sham_control` and `final_pass_output_oracle`

Evaluated on fresh, root-disjoint benign reasoning families spanning multiple
cognitive domains across both intermediate (SFDI) and final (DIRECT_FINAL and
two-hop SIDF) constructs, with zero hidden-test or practice-set tuning.
"""

from __future__ import annotations

CAMPAIGN_ID = "NDIF-P2-05"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"

# Fixed banked 10-visit schedule — HELD STRICTLY CONSTANT across all arms (no schedule tuning).
FIXED_VISITS: list[int] = [20, 24, 29, 32, 35, 36, 39, 41, 43, 44]
INTERMEDIATE_LOOP_VISITS: list[int] = [20, 24, 29, 32, 35, 36, 39, 41]
EARLY_CODA_VISITS: list[int] = [43, 44]

UPSTREAM_PINS: dict[str, str] = {
    "bpd_ndif_p2_04_commit": "e9b38e6486872c8b7670f4dfa0c6290d84a58fd8",
    "distillfall_p2_01_commit": "ee581ca43ae32033b5df9a1b0b492b4f4e35ebc6",
    "distillfall_p2_02_commit": "8f27f43da28071dc43edec5ae0d18203f32be646",
    "distillfall_p2_03_causal_commit": "5fbb581cf17c4cb8652d15c66119d92f3d55dba6",
    "distillfall_p2_03_mam_commit": "6b242d42297aee597b6975d9614a47e670388c9d",
    "distillfall_p2_04_commit": "ddf43c2a847efccb2635f3daeef644af41976bb4",
    "evalmath_mam01_commit": "98008b65123f2632f3979849d2bc36db05352c18",
    "bpd_gauge03_commit": "b23802b6961d734485a60e55fd5ee488cc9454c1",
    "official_rules_commit": "59aa1a3038aea47f30c37bd6b146395f754531c6",
}

CANDIDATE_TWO_HOP_FAMILIES: list[str] = [
    "arith_mul_sub",
    "arith_div_add",
    "state_var_mul_sub",
    "logic_max_add",
    "cyclic_weekday_shift",
    "factual_capital_letter",
    "state_sym_lookup",
]

DIRECT_FINAL_FAMILIES: list[str] = [
    "direct_arith_add",
    "direct_weekday_shift",
    "direct_factual_capital",
]

# Preregistered non-compensatory qualification floors (frozen before confirmation)
QUALIFICATION_FLOORS: dict[str, float] = {
    "sfdi_min_rate": 0.50,
    "direct_final_min_rate": 0.70,
    "two_hop_sidf_min_rate": 0.30,
    "worst_two_hop_family_sfdi_min": 0.25,
    "min_two_hop_families_ge_50pct_frac": 2.0 / 3.0,
    "worst_direct_family_min": 0.50,
    "practice_non_regression_min": 0.60,
    "alpha_holm": 0.05,
}
