# BPD-MATURE-PREREG-01 Phase 1b Amendment: Switch Host to Mature Recurrent `Nanbeige4.3-3B` BF16

**Status:** Amended Phase 1b host-qualification & dev-pilot protocol (preserves frozen `0f531cf5` preregistration, Phase 1 `Aleph-A-1B` `STOP_HOST_INCOMPETENT` receipt at `a127dbc2`, and `G_COMP` thresholds verbatim — zero gate loosening).

## Why Phase 1b Exists

- Phase 1 (`Aleph-A-1B s104`) stopped on `G_COMP` (`allocation_feasibility = 0.25`, `reasoning = 0.5469`, `dependency_graph = 0.9531`, `json_schema_validity = 1.0000`) — a **host-competence failure**, not a BPD failure. `A1..A3` never ran.
- `Aleph-A-1B` is preserved untouched for later replication.
- Phase 1b swaps only the host to local mature recurrent **`Nanbeige4.3-3B` BF16** (`22` physical layers x `num_loops = 2` = `44` logical visits, `hidden_size = 3072`, `intermediate_size = 10752`, `num_attention_heads = 48`, `num_key_value_heads = 8`, `head_dim = 128`, `skip_loop_final_norm = false`, `tie_word_embeddings = false`, `rope_theta = 120000000`, `rms_norm_eps = 1e-5`, zero downloads).

## Unchanged Controls, Gates & Separate Tracks

- **`G_COMP` unchanged:** `reasoning >= 0.60`, every reasoning family `>= 0.30`, `curation >= 0.60`, `json_schema_validity >= 0.98`. Zero-shot is tested first using Nanbeige's native non-thinking chat template (`<think>\n\n</think>\n\n`); an optional `fit_atlas`-only LoRA format/bridge SFT (`224` steps, `lr=1e-4`) runs only if zero-shot misses, and both results are reported. If `G_COMP` still fails -> `STOP_HOST_INCOMPETENT`.
- **Single-factor `A0..A3` unchanged:** identical starting state, `FP32MasterLoRA(rank=8, alpha=16)` shared across both loop visits of each physical layer, identical optimizer/LR/batch order/eval pass, detachable `VisitAuxHead` discarded at eval, dual **equal-steps + `A0`-wall-clock-matched** reporting.
- **FUSE kept strictly separate:** Phase 1's `FUSE` check passed only on the bypass path (`fuse_on_hits = 0, fuse_on_misses = 0` because weights and activations were both already `bfloat16`). There is still **zero** evidence of accelerated execution from `FUSE`; `FUSE` is not enabled or claimed in Phase 1b.
- **Floodgates strictly read-only:** `writes_enabled = false`, `in_decision_path = false`; calibration stratified into `allocation_feasibility` vs non-arithmetic families.
- **Cyborg & Aleph boundaries preserved:** Cyborg (`#434`, `#436`) motivates functional-equivalence testing only; `Distillfall #11-#13` `scope_reversal` stays `STOP`.
- **Splits & seals:** `fit_atlas [41001..41032]`, `dev_pilot [42001..42064]` (`n=64`, zero prior BPD atlas/arm exposure), `heldout_projects [43001..43064]` and `confirm [44001..44128]` remain **100% SEALED**.
- **EvalMath preflight:** runs pinned `EvalMath#148` `preflight.py --report --strict` on `dev_pilot` rows (`m=6`, `alpha=0.05`, raw exit preserved).
