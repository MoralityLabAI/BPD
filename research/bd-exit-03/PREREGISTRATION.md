# BD-EXIT-03 Preregistration — Offline-JVP-Distilled Cheap Stopping Heads vs Margin-Only

Committed and pushed **BEFORE** executing a single forward pass on the fresh held-out `BD-EXIT-03` test cohort.

## 1. Pinned Upstream Lineage & Design
- **Upstream architectural positive banked in LSA:** [`LoopedTransformers` PR #519](https://github.com/MoralityLabAI/LoopedTransformers/pull/519) (`7dd71e22`) banking [BPD #492](https://github.com/MoralityLabAI/BPD/pull/492) (`087f6005`): typed `A->B->M->C` scheduling beats prefix truncation by `+23.75 pp` at `36v` on both Q1 and Q2; online JVP early exit is retired.
- **Frozen checkpoints (zero base-weight modification):** `AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bacec69efaff875b9889216bba679101d5b` (`30m_q1_ord`, `30m_q2_ord`), BF16 verbatim `#487` runner (`runner_487_orig.py`), `typed` schedule ONLY.
- **Zero online JVP:** No finite-difference JVP, no `forward_ad`, no prefix-cache capture, no stage recomputation at inference time. Offline JVP (`jvp6` features & frozen `#492` `jvp6_model`) is used strictly during `train`-split fitting.
- **Training / Calibration splits (disjoint from test):** `train` (`96` roots = `192` plays, 4-fold root-grouped CV for regularization), `cal` (`72` roots = `144` plays, 1-parameter scalar threshold `tau` calibration). `#492`'s entire exposed band (`2027900001..2027999999`) is blocked by `SealedReserveFirewall`.
- **Fresh disjoint held-out test cohort:** `120` fresh roots (`240` matched counterfactual plays, `20` roots/family across 6 balanced families), seed band `2028010001..2028060020`, `sealed_reads = 0`, cohort SHA-256 `e5c1ba5fb8bd1e45e5bafe5f73f90e95491bd2287e5e00fafa81211653f6707b`.

## 2. Frozen Stopping-Head Bundles (SHA-256 Locked)

| Arm | Bundle SHA-256 | Weights `.npz` SHA-256 | Weights Size | `cal` Full 44v Acc |
|---|---|---|---:|---:|
| `30m_q1_ord` | `db6f39b69a24409b73a342e94c75dd80fb64ecfa96d2afb490874f4ea91964fb` | `40c9b5df9577017e998e48a8aa882a4748eb9f2ce567d0954a153e06c45cf05b` | `3.49 MB` | `84.0%` |
| `30m_q2_ord` | `bffe62bab017b7f2c464558df1813402291ed3dedb0ea6adcf2490983b4609b0` | `c8205a55a5cdbfe50bedf82e869578721082fcfa14fd83157665d4cdc4feff3e` | `2.09 MB` | `85.4%` |

## 3. Controllers & Matched Wall-Time Operating Points
All 8 adaptive controllers run on GPU with pre-allocated weights, `torch.inference_mode()`, zero intermediate non-decision syncs, and rotating per-play order paired with `full_44v`:
1. `tuned_margin` — exact `#492` margin-only baseline (5 causal tuned-lens features, shared L2-logistic).
2. `tuned_margin_ps` — stronger per-step margin-only baseline (5 causal tuned-lens features, per-step CV L2-logistic).
3. `h0_prompt_ctrl` — static prompt-only shortcut control (step-0 `h_0` linear head).
4. `jvp_surr_only` — pure offline JVP surrogate (`[h_s, dh_s, traj]` -> centered CV Ridge `jvp6_hat` -> frozen `#492` teacher gate; 0% direct label in student).
5. `lin_jvp_distill` — cheap per-step linear stopping head (`2052 -> 1`) distilled from `0.5*y_match + 0.5*p_jvp_teacher`.
6. `lin_direct_match` — matched linear NO-JVP ablation (`2052 -> 1`, trained only on `y_match = 1[pred_s == pred_full]`).
7. `mlp_jvp_mt` — cheap 32-hidden multi-task MLP (`2052 -> 32 -> 1`, aux 6-dim `jvp6` regression head dropped at inference) distilled from `jvp6 + p_jvp + y_match`.
8. `mlp_direct_match` — matched 32-hidden MLP NO-JVP ablation (trained only on `y_match`).

### Frozen 1-Parameter Thresholds (`cal` metrics)

#### `30m_q1_ord` `typed` (`cal` full 44v = `84.0%`)
| Controller | `matched_25pct` `tau` | `cal` V | `cal` Acc (Δ) | `cal` BothCF | `ni_2pp` `tau` | `cal` V (Sav%) | `cal` Acc (Δ / WF) |
|---|---:|---:|---|---:|---:|---|---|
| `h0_prompt_ctrl` | `0.7448` | 33.06 | 77.1% (-6.9 pp) | 58.3% | `0.9566` | 39.50 (10.2%) | 84.0% (+0.0 / -4.2 pp) |
| `jvp_surr_only` | `0.5784` | 33.08 | 72.9% (-11.1 pp) | 45.8% | `0.7815` | 39.58 (10.0%) | 84.0% (+0.0 / -4.2 pp) |
| `lin_direct_match` | `0.7750` | 33.17 | 79.9% (-4.2 pp) | 62.5% | `0.9678` | 39.33 (10.6%) | 84.7% (+0.7 / -4.2 pp) |
| `lin_jvp_distill` | `0.6406` | 33.00 | 79.9% (-4.2 pp) | 61.1% | `0.8649` | 39.67 (9.8%) | 85.4% (+1.4 / -4.2 pp) |
| `mlp_direct_match` | `0.9206` | 33.14 | 82.6% (-1.4 pp) | 66.7% | `0.9294` | 33.50 (23.9%) | 84.0% (+0.0 / -4.2 pp) |
| `mlp_jvp_mt` | `0.6573` | 33.06 | 80.6% (-3.5 pp) | 63.9% | `0.8463` | 38.36 (12.8%) | 86.8% (+2.8 / -4.2 pp) |
| `tuned_margin` | `0.5816` | 32.92 | 66.0% (-18.1 pp) | 34.7% | `0.7157` | 39.31 (10.7%) | 84.0% (+0.0 / -4.2 pp) |
| `tuned_margin_ps` | `0.5864` | 32.92 | 72.2% (-11.8 pp) | 45.8% | `0.7130` | 38.72 (12.0%) | 84.7% (+0.7 / -4.2 pp) |

#### `30m_q2_ord` `typed` (`cal` full 44v = `85.4%`)
| Controller | `matched_25pct` `tau` | `cal` V | `cal` Acc (Δ) | `cal` BothCF | `ni_2pp` `tau` | `cal` V (Sav%) | `cal` Acc (Δ / WF) |
|---|---:|---:|---|---:|---:|---|---|
| `h0_prompt_ctrl` | `0.8103` | 32.97 | 81.2% (-4.2 pp) | 66.7% | `0.8859` | 36.28 (17.6%) | 84.7% (-0.7 / -4.2 pp) |
| `jvp_surr_only` | `0.6162` | 32.94 | 79.2% (-6.2 pp) | 59.7% | `0.7526` | 38.50 (12.5%) | 84.7% (-0.7 / -4.2 pp) |
| `lin_direct_match` | `0.8936` | 33.03 | 86.8% (+1.4 pp) | 73.6% | `0.8936` | 33.03 (24.9%) | 86.8% (+1.4 / -4.2 pp) |
| `lin_jvp_distill` | `0.7577` | 33.06 | 86.8% (+1.4 pp) | 75.0% | `0.7463` | 32.86 (25.3%) | 86.8% (+1.4 / -4.2 pp) |
| `mlp_direct_match` | `0.9975` | 33.08 | 86.1% (+0.7 pp) | 73.6% | `0.9894` | 32.31 (26.6%) | 86.1% (+0.7 / -4.2 pp) |
| `mlp_jvp_mt` | `0.7602` | 33.06 | 86.1% (+0.7 pp) | 73.6% | `0.8169` | 36.19 (17.7%) | 85.4% (+0.0 / -4.2 pp) |
| `tuned_margin` | `0.5698` | 32.92 | 78.5% (-6.9 pp) | 56.9% | `0.8446` | 40.92 (7.0%) | 85.4% (+0.0 / -4.2 pp) |
| `tuned_margin_ps` | `0.5259` | 33.00 | 75.7% (-9.7 pp) | 54.2% | `0.8577` | 41.17 (6.4%) | 86.1% (+0.7 / -4.2 pp) |

## 4. Primary Endpoints & Original Deployment Gate
- **Matched wall-time comparison (`matched_25pct`):** Direct paired `ΔAcc (learned_head - margin)` against both `tuned_margin` and `tuned_margin_ps` with 2,000-rep root-cluster bootstrap 95% CI, exact McNemar `p`, and realized warm wall-clock parity (`ms`).
- **JVP-teacher attribution ablation:** Direct paired `ΔAcc` of `lin_jvp_distill - lin_direct_match` and `mlp_jvp_mt - mlp_direct_match` at matched capacity and wall time, plus comparison against `h0_prompt_ctrl` (static prompt shortcut) and `BothCF%` (counterfactual pair preservation).
- **Deployment promotion gate (unchanged from `#492`):** A controller replaces `full_44v` ONLY IF on the fresh held-out test cohort it achieves ALL of:
  1. Warm wall-clock savings `>= 20.0%` vs paired `full_44v`,
  2. Exact accuracy loss `<= 2.0 pp` (`delta_acc >= -0.02`),
  3. Paired 2,000-rep root-cluster bootstrap 95% CI lower bound `>= -2.0 pp`,
  4. Worst-family accuracy regression `>= -5.0 pp` across all 6 families,
  5. Non-trivial early-exit rate in `[5%, 95%]`.
  Otherwise the deployment baseline remains **`KEEP_FULL_44V`**.
