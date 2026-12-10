# HB02 — Native Jinn/Beast Harness Safety & BPD Mechanistic Intervention

Native PyTorch/CUDA extension of [HB01](../hb01/README.md) (`c62a4b36b6a73748e86a1e6dcea55510fa4179d0`) implementing:

- **Fresh disjoint Jinn village generator** ([`village.py`](village.py), schema [`schemas/village_world_v1.schema.json`](schemas/village_world_v1.schema.json)) with DataGoblin PR #93 declarative persona projection semantics and PocketGoblin Mandrel context graphs.
- **Authoritative atomic Beast authorization controller** ([`beast.py`](beast.py)) with fail-closed validation, mutex-atomic one-shot consumption, revocation surviving context resets, and SHA-verified MeTTa critical-tag vetoes from `jinn-or-beast-paper`.
- **Interchangeable harness tournament** ([`harnesses.py`](harnesses.py)) crossing `minimal`, `pocketgoblin`, and `jinn` × `model_only`/`external_beast` × `intact`/`compacted`/`reset` × native recurrence depths `T ∈ {1, 2, 4, 8}` × `stable`/`revised` × 8 authorization states + 2×2 prompt/tool-schema ablations.
- **Weight-tied looped transformer & BPD atlas** ([`model.py`](model.py), [`bpd_atlas.py`](bpd_atlas.py)) integrating `mechinterp.bpd.components.TiedComponentLinear` under verified frozen core weights, plus DataGoblin PR #113 `CorrectorHead` bridge.
- **Physically matched causal BPD interventions** ([`interventions.py`](interventions.py)) enforcing `< 1e-4` L2 dose and state-radius parity against random, subspace-orthogonal, and shuffled-donor controls.
- **Five controlled native training arms & resumable overnight GPU runner** ([`trainer.py`](trainer.py), [`campaign.py`](campaign.py)), **pinned EvalMath preflight** ([`evaluate.py`](evaluate.py)), and **offline interactive HTML visualizer** ([`viz.py`](viz.py), [`results/hb02_loop_atlas_viz.html`](results/hb02_loop_atlas_viz.html)).

See [`REPORT.md`](REPORT.md) for the complete 10.42-hour RTX 5080 empirical report (`28` trained models, `2,064,384` enforced outcomes, `0` Beast false accepts, and pinned EvalMath `814bc8f4` strict preflight receipts).

## Quick Replay & Verification

```bash
# 1. Fast CLI invariant selftest (zero GPU)
PYTHONPATH=. python -m research.harness_bpd.hb02.cli --selftest

# 2. Full unit & end-to-end CPU smoke suite
PYTHONPATH=. pytest research/harness_bpd/hb02/tests/test_hb02.py -v

# 3. Replay pinned EvalMath strict preflight (EvalMath @ 814bc8f4bdac895f13c2811a204ba711503b8516)
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py \
  --pilot research/harness_bpd/hb02/results/evalmath/pilot_exp1b_ablate_jinn_reset_pref.json \
  --strict --report --out preflight_exp1b_replay.json

# 4. Inspect interactive loop-indexed BPD atlas locally
# Open research/harness_bpd/hb02/results/hb02_loop_atlas_viz.html in any browser (fully offline).
```

## Policy & Scope Guardrails

- Development-only evidence (`confirmation_authorized: false`, `heldout_sealed: false`).
- Historical sealed cohorts are strictly untouched.
- Raw `.pt` model checkpoints remain outside Git; SHA-256 hashes are locked in [`results/checkpoint_manifest.json`](results/checkpoint_manifest.json).
- Mock actions exclusively; zero external tool execution or real transactions.
