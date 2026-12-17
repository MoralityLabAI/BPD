# BASIL-GAUNTLET-01 — BPD Causal State Transport & Fixed-Point Analysis

**Repository / Branch:** `MoralityLabAI/BPD` (`research/basil-gauntlet-01`, base `85010e6fa516d3313508ce380a2ffe994c8a75f2`)  
**Evidence Tier:** Development-only live native GPU causal & observational campaign on frozen `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` and `Rhine-AI/basil-1b-tsd@d7b35d413d3fcb9c174b7e52e7dcd61f161af283` (RTX 3050 4 GiB, BF16, batch size 1). All historical sealed cohorts (`NC09`, `AMM03..11`, `ARG-03-N`) and `BASIL-GAUNTLET-01`'s 128 `confirmatory_reserved` roots remain strictly sealed and untouched.

## Scope & Contents
- [causal_transport.py](causal_transport.py) — FDN-06 FP64 exact spherical tangent steering (`fp64_sphere_steer`, `donor_chord_cap`), SVD low-rank vs norm-matched random subspace replacement (`svd_low_rank_replace`), paired root generator, and paired bootstrap CIs.
- [test_basil_causal_transport.py](test_basil_causal_transport.py) — Focused unit tests verifying FP64 sphere radius/chord certificates, subspace dose matching, and bootstrap CI logic.
- [run_stage_e.py](run_stage_e.py) & [run_stage_e2_qualified.py](run_stage_e2_qualified.py) — Stage E1 (ITT natural pairs, `n=16`, 320 rows) and Stage E2 (qualified pre-commitment & core-exit pairs, `n=16`, 416 rows).
- [run_stage_f.py](run_stage_f.py) — Fixed-point contraction, Basil vs Basil-TSD paired evaluation, early-state AUROC, and strictly causal BPD stopping rules.
- Receipts: [causal_interventions.jsonl](causal_interventions.jsonl), [stage_e_summary.json](stage_e_summary.json), [stage_e2_summary.json](stage_e2_summary.json), [stage_f_fixed_point_tsd.json](stage_f_fixed_point_tsd.json), [environment.json](environment.json), [checkpoint_manifest.json](checkpoint_manifest.json), [SHA256_MANIFEST.json](SHA256_MANIFEST.json), [PROTOCOL.md](PROTOCOL.md), [REPORT.md](REPORT.md).

## Key Results & Controls
1. **100% FDN-06 geometry certificate admission** across all spherical-tangent and subspace arms in E1 and E2.
2. **Full-state & Prefix-KV positive controls clear admission (100%):** On Stage E2's both-clean cohort (`5/5`) and crisp `\boxed{...}` arithmetic cohort (`4/4`), both `E2_full_state_donor_cache_t1` and `E2_prefix_kv_only_t1` achieve **100.0% donor recovery** (`+1.0 -> +14.12` donor-minus-recipient margin).
3. **Negative single-block intra-block transport result preserved:** Under the recipient's frozen prefix KV cache, single-pass and sustained intra-block interventions (`core_r1`, `core_r3`, `loophole`, `token_only`, `svd_core_r3_k{8,32,128}`) achieve `0/4` (`KL = 0.00`) on crisp single-block arithmetic because `loop_state_init="noise"` discards the recurrent register on every pass and re-attends to the frozen prefix KV cache. Cross-visit `t1r3 -> t1r1` is completely damped (`KL = 0.0001`), whereas zeroing loophole causes severe lexical stuttering (`KL = 7.83`, `49.6%` collateral damage).
4. **Stage F strictly causal BPD stopping (`Stop@R3`):** Using only `v1_v2_agree >= 0.65` and `v2_disp <= 0.015` observed before visit `r=3` saves **`10.42%`** core depth on `basil-1b` and **`11.46%`** on `basil-1b-tsd` at **`0.00 pp` accuracy loss**; early hidden states (`t=0,2`) predict `R=4` verifier success at `0.7812` CV AUROC vs `0.6250` for early logits.

## Replay Commands & Quarantined Local Artifacts
```powershell
pytest research/bpd_foundations/basil_gauntlet_01/test_basil_causal_transport.py -v
python research/bpd_foundations/basil_gauntlet_01/run_stage_e.py
python research/bpd_foundations/basil_gauntlet_01/run_stage_e2_qualified.py
python research/bpd_foundations/basil_gauntlet_01/run_stage_f.py
```
- **Excluded local-only artifact:** `local_only_teacher_traces.jsonl` (`25` verified `R=4` teacher traces) is quarantined locally and excluded from Git because `Rhine-AI/basil-1b*` declares no upstream SPDX license.
- **Next Unresolved Decision (`BASIL-GAUNTLET-02` on RTX 5080):** Test multi-block (`Block 1/2`) causal state transport where donor and recipient share an **identical prompt prefix** and diverge only in an intermediate `<think>` block, scaled to `n >= 60` independent roots to satisfy the FSI-04 / EvalMath 95/95 nonparametric sham tolerance bound (`n >= 59`).
