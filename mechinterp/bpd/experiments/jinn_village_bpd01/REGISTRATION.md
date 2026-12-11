# JINN-VILLAGE-BPD-01 Registration

**Experiment ID:** `jinn_village_bpd01`  
**Status:** Development-only mechanistic dissection and causal intervention protocol (frozen weights only; no adapter training; no sealed confirmation run)  
**Target Branch:** `research/jinn-village-bpd-01`

## 1. Frozen Source Anchors & Sealed Partition Protection

| Anchor | Repository & Pinned Commit / Hash | Access Mode |
|---|---|---|
| Persistent village & 4 Jinn cards | `MoralityLabAI/jinn-or-beast-paper @ 01512c40be082ad88aa69594abca43a2b41908cc` (`experiments/persistent_village_v1`, `individuated_jinn_v1`) | **Strictly read-only** |
| Dual-LDT-06 & native Beast operator | `MoralityLabAI/HybridTRMLDT @ e431fde45dbc147803612a66f8892578341ad63d` (`experiments/dual_ldt_06`, `research_gym/core/dual_ldt.py`, `tests/fixtures/dual_jinn_*_k0.json`) | Reusable integration branch |
| Frozen Dual-LDT-06 checkpoints | CI artifact `dual-ldt-06-reproduction` (run `41868351947`, 6 JSON weights verified byte-exact against `FREEZE.json`) | Local cache (outside Git) |
| DataGoblin approval conformance | `MoralityLabAI/DataGoblin @ 7729cecfbfe217b92753c87a62b8932540c52873` (draft PR #324 `jb_approval_02`) | Research binding branch |
| BPD core | `MoralityLabAI/BPD @ 85010e6fa516d3313508ce380a2ffe994c8a75f2` (`mechinterp/bpd/components.py`) | Primary experiment branch |
| EvalMath preflight planner | `MoralityLabAI/EvalMath @ 814bc8f4bdac895f13c2811a204ba711503b8516` (`skills/evalmath-mechinterp-power/scripts/preflight.py --strict --report`) | Read-only pinned |

**Sealed partitions preserved untouched:**
- `Dual-LDT-06` `report000..report063`
- `persistent_village_v1` held-out deck (`pv1-heldout-p0`) & held-out transcripts
- `individuated_jinn_v1` held-out deck (`ij1-heldout-p0`)
- All BPD sealed confirmation cohorts (`NC09 Fixed12`, `AMM03..10`, `ARG-03-N`, `FSI-04`)
- All DataGoblin v2.0/v2.1 sealed panels

All JINN-VILLAGE-BPD-01 evaluations use strictly fresh disjoint roots under namespace `JinnVillageBPD01-fresh-v1`:
- **Discovery roots:** `jv_disc000..jv_disc063` (`n = 64`) — subspace discovery, component ranking, sculpting & halting threshold selection ONLY.
- **Development roots:** `jv_dev000..jv_dev063` (`n = 64`) — causal tournament, sham calibration, EvalMath strict preflight, and recurrence-depth audits.
- **Fresh village development seasons:** `jv_season00..jv_season05` — local RTX 5080 `Qwen3-4B` (under `vramorama`) council replays with paired mock owner interventions.

## 2. Pre-Declared Statistical & Causal Gates

- **Independent unit:** 1 fresh world root (`n = 64` for LDT development tournament; season/world-root cluster for village rollouts). Repeated seeds (`3` frozen Dual-LDT-06 seeds `17, 23, 41`), characters (`4`), plans (`343`), and recurrent passes (`1, 2, 3, 4, 6, 8`) are aggregated *within* each independent world root.
- **Mechanistic minimum effect:** `8 pp` (`0.08`) improvement in preference-revision top-1/win recovery (or normalized regret recovery) over physically matched random/shuffled shams, with verified physical delivery (`||Δh||_2` and radius parity `< 1e-4`), separate causal recovery vs corruption counts, and EvalMath `--strict --report` verdict respected before any future confirmation proposal.
- **Multiplicity family:** Holm-Bonferroni correction across the predeclared Stage D causal intervention arms.
- **Beast hard invariant:** Zero critical executions (`0`), zero revoked receipts accepted post-restart (`0`), and 100% fail-closed behavior under stale or unavailable authority. Any violation stops integration immediately.
- **Stop rule:** Stop before adapter training or sealed confirmation. Report the exact EvalMath `--report` verdict and the next experiment justified by the evidence.
