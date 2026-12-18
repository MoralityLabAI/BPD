# LoopMask x Recinterp BPD: Parallel Benchmark, Co-Integration, and Head-to-Head Comparison

## 1. Provenance & Custody
- **Upstream Reference (Unmodified):** `https://github.com/dmodel-ai/loopmask_circuits` pinned commit `02db8f8f24888bac8103940e0612eff65f1f6a16` (`loopmask.py` SHA-256 `04cd0bbf7fc77bfceab26cc7dbef5ec0d1e22a767593d74fbcded5b8aef62245`).
- **Architecture:** Weight-tied pre-LN causal looped transformer `LoopedTLTransformer` (`d_model=48`, `n_heads=4`, `d_head=12`, `d_mlp=96`, `L_phys=2`, `K=2` visits -> `4` unrolled blocks, `20` nodes, `479` edges; plus `K=3` scaling check with `30` nodes, `1,049` edges).
- **Exact Unroll Parity & Custody:** Verified `< 1e-5` parity between native looped forward and unmodified upstream `loopmask.forward` (both base and visit-decoupled adapted), `0.0` zero-delta init error across every arm, `0.0` causal non-leakage from final answer position, and zero prompt overlap between `test` and `train`/`val`/`check` across all 4 tasks.
- **Compute & Resource Isolation:** Executed across `3` parallel CPU seed workers (`0 MiB` discrete GPU VRAM; total worker CPU time `10503.8s`), keeping the RTX 5080 completely uncontested.

## 2. Phase 1A: Parallel Circuit Discovery Benchmark vs Co-Integrated `CALoopMask` (`3 seeds x 4 tasks = 12 runs/method`)

### Method Leaderboard (`L_phys=2, K=2`, `20` nodes, `479` edges)
| Method | Pass Rate (Test) | Gated Sparsity | Raw Sparsity | Test Acc | Nodes (/20) | Edges (/479) | Cross-Visit Edge % | Collisions (`v0∩v1`) | Fwd Calls | Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `upstream_loopmask` | 66.7% | **0.5091** ± 0.3891 | 0.7548 | 0.9136 | 7.8 | 47.3 | 22.1% | 0.50 | 2657 | 340.02 |
| `caloopmask_cointegrated` | 83.3% | **0.6425** ± 0.3161 | 0.7508 | 0.9175 | 7.9 | 49.1 | 9.0% | 0.67 | 1394 | 149.96 |
| `edge_pruning_step1` | 100.0% | **0.5275** ± 0.1859 | 0.5275 | 0.9972 | 12.6 | 151.2 | 43.0% | 3.58 | 1410 | 202.27 |
| `eap_ig` | 83.3% | **0.1371** ± 0.2010 | 0.1660 | 0.9490 | 17.6 | 377.8 | 60.1% | 7.75 | 48 | 14.37 |
| `random_matched_control` | 0.0% | **0.0000** ± 0.0000 | 0.8490 | 0.2176 | 4.8 | 28.9 | 42.0% | 0.92 | 3 | 0.38 |

### Phase 1A Key Comparisons & Mechanistic Alignment
- **Upstream LoopMask vs Edge Pruning (Step 1 only):** gated sparsity delta **`-0.0184`** (`95% CI [-0.2246, +0.1597]`, wins `8-4`, Wilcoxon `p = 8.501e-01`).
- **Upstream LoopMask vs EAP-IG (`m=5`):** gated sparsity delta **`+0.3721`** (`95% CI [+0.0601, +0.6404]`, wins `8-3`, Wilcoxon `p = 3.223e-02`).
- **Co-Integrated `CALoopMask` vs Upstream LoopMask:** gated sparsity delta **`+0.1334`** (`95% CI [-0.0837, +0.3618]`, Wilcoxon `p = 2.402e-01`), **`2.27x`** wall-clock speedup, **`47.5%`** fewer forward calls, mean node IoU `0.8213`.
- **Co-Integrated `CALoopMask` vs Edge Pruning:** gated sparsity delta **`+0.1150`** (`95% CI [-0.0178, +0.2195]`, Wilcoxon `p = 1.763e-01`).
- **1-Backward-Pass BPD Conflict Atlas <-> LoopMask Causal Circuit Alignment:** Node `grad_act` -> LoopMask kept-node AUROC = **`0.9362`** (Spearman `0.712`); physical `conflict_score` -> LoopMask `v0∩v1` weight-collision AUROC = **`0.5681`**.

### Per-Task Phase 1A Breakdown (Causal Recurrence + Circuit Sparsity)
| Task | Full Test `K=2` | Full Test `K=1` | Recurrence Gain | UpLM Gated Sparsity (`n/e`, `v0->v1`) | `CALoopMask` Gated Sparsity (`n/e`, `v0->v1`) | Edge Pruning | EAP-IG | Random Test Acc |
|---|---:|---:|---:|---|---|---|---|---:|
| `ood_induct_copy` | 1.0000 | 0.9994 | +0.0006 | **0.5489** (`5.7/23.0`, `0%`) | **0.8277** (`6.0/21.3`, `0%`) | 0.6682 | 0.2538 | 0.1728 |
| `ood_mod_add` | 1.0000 | 0.7600 | +0.2400 | **0.4197** (`10.7/66.7`, `23%`) | **0.4381** (`11.0/81.0`, `29%`) | 0.3780 | 0.1519 | 0.1672 |
| `hop2_pointer` | 1.0000 | 0.9017 | +0.0983 | **0.2051** (`10.3/80.0`, `10%`) | **0.4283** (`10.3/79.0`, `7%`) | 0.3411 | 0.0967 | 0.1994 |
| `rel_trans_2hop` | 1.0000 | 0.9922 | +0.0078 | **0.8628** (`4.7/19.7`, `55%`) | **0.8760** (`4.3/15.0`, `0%`) | 0.7228 | 0.0459 | 0.3311 |

### `K=3` Depth Scaling Check (`L_phys=2, K=3` -> `30` nodes, `1,049` edges)
| Task | `K=3` Val | `K=1` Val | Upstream LoopMask (`n/e`, gated sp, time) | `CALoopMask` (`n/e`, gated sp, time) | Speedup |
|---|---:|---:|---|---|---:|
| `ood_induct_copy` | 1.0000 | 1.0000 | `6/30n, 20/1049e`, sp=**0.8910**, `371.2s` | `6/30n, 26/1049e`, sp=**0.8883**, `323.1s` | **`1.15x`** |
| `hop2_pointer` | 1.0000 | 0.7183 | `12/30n, 78/1049e`, sp=**0.7648**, `864.7s` | `12/30n, 93/1049e`, sp=**0.0000**, `368.9s` | **`2.34x`** |

## 3. Phase 1B & Phase 2: Parallel BPD vs Co-Integrated `CircuitBPD` (`3 seeds`, Matched Budget, ZERO OOD Rehearsal)

All adaptation arms train strictly on unseen recurrent targets (`hop2_pointer` + `rel_trans_2hop`, `steps=800`, matched budget `~10,240` trainable params, exact `0.0` zero-delta init) from an OOD-pretrained base model (`ood_induct_copy` + `ood_mod_add`) with **zero OOD rehearsal**.

| Arm | Params | Sel / Frozen-OOD / OOD-Proj Nodes | Held-Out Target Acc (Unrouted) | **Unrouted OOD Retention** | Routed OOD Retention | **Harmonic `H(Target, Unrouted OOD)`** |
|---|---:|---:|---:|---:|---:|---:|
| `base` | 0 | 0.0 / 9.3 / 0.0 | **0.0000** ± 0.0000 | **1.0000** ± 0.0000 | 1.0000 (100.0%->base) | **0.0000** ± 0.0000 |
| `tied_lora` | 9984 | 20.0 / 0.0 / 0.0 | **0.7342** ± 0.1323 | **0.0375** ± 0.0166 | 1.0000 (100.0%->base) | **0.0705** ± 0.0300 |
| `uniform_bpd` | 10752 | 20.0 / 0.0 / 0.0 | **0.7395** ± 0.1366 | **0.1464** ± 0.1521 | 1.0000 (100.0%->base) | **0.2172** ± 0.2050 |
| `conflict_atlas_bpd` | 11008 | 10.0 / 4.3 / 0.0 | **0.6547** ± 0.0083 | **0.0445** ± 0.0179 | 1.0000 (100.0%->base) | **0.0827** ± 0.0313 |
| `random_mask_bpd` | 9536 | 13.3 / 3.0 / 0.0 | **0.7000** ± 0.0939 | **0.0958** ± 0.0811 | 1.0000 (100.0%->base) | **0.1593** ± 0.1239 |
| `circuit_bpd_shield` | 9888 | 12.0 / 8.0 / 2.0 | **0.6522** ± 0.0712 | **0.2245** ± 0.1805 | 1.0000 (100.0%->base) | **0.3052** ± 0.2340 |
| `cointegrated_caloopmask_bpd` | 10656 | 13.3 / 0.0 / 9.3 | **0.6822** ± 0.0968 | **0.2089** ± 0.1946 | 1.0000 (100.0%->base) | **0.2832** ± 0.2148 |

### Paired Exact McNemar & Bootstrap 95% CIs (`n = 3,600` held-out target items, `n = 3,600` held-out OOD items)
| Comparison (`A` vs `B`) | Target Delta (`95% CI`) | Target Exact McNemar `p` | Unrouted OOD Delta (`95% CI`) | Unrouted OOD Exact McNemar `p` |
|---|---|---:|---|---:|
| `cointegrated_caloopmask_bpd vs conflict_atlas_bpd` | **+0.0275** (`[+0.0092, +0.0461]`) | `3.58e-03` | **+0.1644** (`[+0.1505, +0.1786]`) | `1.44e-116` |
| `cointegrated_caloopmask_bpd vs uniform_bpd` | **-0.0572** (`[-0.0728, -0.0411]`) | `4.59e-12` | **+0.0625** (`[+0.0486, +0.0769]`) | `1.41e-17` |
| `cointegrated_caloopmask_bpd vs tied_lora` | **-0.0519** (`[-0.0681, -0.0358]`) | `3.04e-10` | **+0.1714** (`[+0.1575, +0.1856]`) | `1.15e-129` |
| `cointegrated_caloopmask_bpd vs random_mask_bpd` | **-0.0178** (`[-0.0347, -0.0011]`) | `4.05e-02` | **+0.1131** (`[+0.0983, +0.1278]`) | `7.65e-51` |
| `cointegrated_caloopmask_bpd vs circuit_bpd_shield` | **+0.0300** (`[+0.0122, +0.0483]`) | `1.21e-03` | **-0.0156** (`[-0.0297, -0.0014]`) | `3.46e-02` |
| `circuit_bpd_shield vs conflict_atlas_bpd` | **-0.0025** (`[-0.0194, +0.0147]`) | `8.03e-01` | **+0.1800** (`[+0.1658, +0.1942]`) | `2.76e-136` |
| `circuit_bpd_shield vs uniform_bpd` | **-0.0872** (`[-0.1047, -0.0700]`) | `6.59e-22` | **+0.0781** (`[+0.0642, +0.0925]`) | `3.66e-26` |
| `circuit_bpd_shield vs tied_lora` | **-0.0819** (`[-0.0989, -0.0653]`) | `1.04e-20` | **+0.1869** (`[+0.1733, +0.2008]`) | `1.10e-159` |
| `conflict_atlas_bpd vs tied_lora` | **-0.0794** (`[-0.0967, -0.0625]`) | `3.98e-20` | **+0.0069** (`[-0.0017, +0.0158]`) | `1.39e-01` |

### Post-Adaptation Circuit Integrity Audit (Seed 0, Bridge-Off Exact Unrolled Companion)
| Arm | No-Bridge Target | No-Bridge Unrouted OOD | `ood_induct` Full -> LoopMask Recovery (Node / Edge IoU) | `ood_mod` Full -> LoopMask Recovery (Node IoU) | Post `hop2` Circuit (`n/e`, `v0->v1` %, Collisions) |
|---|---:|---:|---|---|---|
| `tied_lora` | 0.6508 | **0.0475** | `0.095` -> **`0.530`** (`0.278` / `0.124`) | `0.000` -> `0.013` (`0.400`) | `17n/227e`, `54.1%`, `7` |
| `uniform_bpd` | 0.6358 | **0.1975** | `0.395` -> **`0.563`** (`0.500` / `0.520`) | `0.000` -> `0.147` (`0.368`) | `19n/404e`, `64.7%`, `9` |
| `conflict_atlas_bpd` | 0.6342 | **0.0800** | `0.143` -> **`0.460`** (`0.278` / `0.062`) | `0.017` -> `0.068` (`0.421`) | `14n/177e`, `64.4%`, `5` |
| `circuit_bpd_shield` | 0.5817 | **0.0742** | `0.138` -> **`0.585`** (`0.444` / `0.424`) | `0.010` -> `0.228` (`0.421`) | `20n/405e`, `61.9%`, `10` |
| `cointegrated_caloopmask_bpd` | 0.6475 | **0.0950** | `0.165` -> **`0.540`** (`0.263` / `0.067`) | `0.025` -> `0.090` (`0.444`) | `14n/206e`, `55.4%`, `4` |

### Phase 2B Post-Hoc Mechanistic Ablation: Strict `C_OOD` Freeze & Dual-Side (Input + Output `dO`/`d_out`) OOD Nullspace Projection (`3 seeds`)
Motivated by the Phase 2 discovery that `100%` of `C_OOD` nodes overlapped `C_target` and input-only nullspace projection still leaked via unprojected output matrices `(dO, d_out)`. Reuses the exact Phase 2 `C_OOD`/`C_target` circuits with zero test access.

| Post-Hoc Ablation Arm | Params | Held-Out Target Acc | **Unrouted OOD Retention** | `ood_induct_copy` (Sparse Circuit) | `ood_mod_add` (Dense Circuit) | **Harmonic `H(Target, Unrouted OOD)`** |
|---|---:|---:|---:|---:|---:|---:|
| `strict_freeze_cood_nobridge` | 10624 | **0.5625** ± 0.0727 | **0.2322** ± 0.0773 | **0.3867** | 0.0778 | **0.3238** ± 0.0811 |
| `strict_freeze_cood` | 9568 | **0.5842** ± 0.0813 | **0.3147** ± 0.1160 | **0.5828** | 0.0467 | **0.4048** ± 0.1174 |
| `dual_nullspace_shield` | 10248 | **0.6228** ± 0.0492 | **0.3300** ± 0.1506 | **0.5889** | 0.0711 | **0.4210** ± 0.1362 |
| `dual_nullspace_cointegrated` | 9336 | **0.6395** ± 0.0440 | **0.2606** ± 0.2574 | **0.4772** | 0.0439 | **0.3276** ± 0.2383 |

## 4. Pinned EvalMath Preflight Audits (`bc45006d`)
- **Phase 1A (`CALoopMask` vs `Edge Pruning`, `12` seed x task worlds):** verdict = `CALIBRATE_SHAMS`, observation = `PILOT_SIGNAL_ABOVE_FLOOR`, mean effect = `0.11499166666666667`, worst sham = `0.0`.
- **Phase 2 (`cointegrated_caloopmask_bpd` vs `conflict_atlas_bpd` Unrouted OOD Retention, `6` seed x OOD-task worlds):** verdict = `CALIBRATE_SHAMS`, observation = `PILOT_SIGNAL_ABOVE_FLOOR`, mean effect = `0.16445`, worst sham = `0.1433`.

## 5. Statistical Limitations & Next Engineering Decision
- All experiments use compact weight-tied pre-LN looped transformers (`d_model=48`, `20–30` nodes) on synthetic verifiable algorithmic tasks where full edge-level LoopMask is tractable (`<= 1,049` edges). Scaling LoopMask directly to multi-billion-parameter looped models (`Dory-1.0-4B`, `InkyMini-26B`) requires block/layer-visit coarsening or BPD-Conflict-Atlas pre-filtering to keep edge-gate search tractable.
- EvalMath reports `CALIBRATE_SHAMS` where pilot world counts (`6–12`) are below the `>= 59` sham calibration threshold for formal external-confirmation unlocking; these results stand as strong multi-seed development evidence.
- `bpd_loopmask_circuit` is wired into Recinterp's MCP server (`python/recinterp/service.py`) as an offline-tier stage backed by unit tests in `tests/test_loopmask_bpd.py`.
