# `CATERPILLAR-CACHE-01` — Candid Verdict

## Verdict: `PASS_CONDITIONAL` (Strong Positive for Boundary-Gated Per-Layer Caterpillar Reuse; Explicit Anti-Goodhart & Systems Caveats)

### 1. What Passed Strongly (Sealed Confirmation & Cross-Architecture Replication)

1. **Per-layer Caterpillar residual reuse (`h += alpha * cached_delta[phys]`) decisively outperforms zero-update depth skipping (`SKIP`):**
   - Statically across `4v–12v` saved on sealed `confirm` (`N = 120` independent roots / `240` plays): **`+17.9 to +21.3 pp`** exact agreement over `SKIP` on `100M_Q2_ord` and **`+12.5 to +27.5 pp`** on `30M_Q2_ord`.
   - Replicated on pure full-attention `Aleph-A-1B` (`-6v`: `+17.7 pp` `REUSE_1` / `+16.2 pp` `REUSE_a` over `SKIP`) and multi-token autoregressive `KV-JSON` decode (`B4_occ1`: **`+29.69 pp` value acc**, **`+37.50 pp` key acc** over `SKIP`).
2. **Online-causal BAE/BPD boundary gating decisively beats simple residual-norm and FoldRT-style input-drift thresholds under identical accuracy gates:**
   - **Gate A (Near-Lossless):** On `100M_Q2_ord`, `BAE_BPD_COMBINED_REUSE` passes saving **`14.10v` (`1.472×` nominal)** at **`89.17% == 89.17%` GT acc** (`98.33%` exact agr) while `RESID_NORM` and `INPUT_DRIFT` freeze at `0.53v` (`1.012×`). On `30M_Q2_ord` (`FULL = 98.33%`), `BAE`, `BPD`, and `BAE_BPD_COMBINED` all pass saving **`8.63–11.73v` (`1.24–1.36×`)** at **`98.33–99.17%` GT acc / `98.75–100.0%` exact agr**, while EVERY residual-norm, input-drift, and unsupervised-surprise baseline **FAILS** Gate A (`-16.7 pp` worst-family collapse).
   - **Gate B (Conformal Risk Control):** Under Clopper-Pearson root-level control (`CP05`, `UCB <= 0.05`), `RESID_NORM_SKIP` collapses to `0.00v` on both checkpoints (`RESID_NORM_REUSE` saves `0.00v` on `100M` and fails at `1.13v` on `30M`), whereas `BAE_BPD_COMBINED_REUSE` saves **`9.43v` (`99.58%` agr)** on `100M` and **`8.00v` (`100.0%` agr)** on `30M`. On `Aleph-A-1B` (`conformal_a05`), `BAE_BPD_COMBINED` + `REUSE_a` saves **`8.03v` (`1.503×`, `95.59%` agr)** vs `2.47v` (`RESID_NORM_REUSE`) and `0.00v` (`INPUT_DRIFT`).
   - **Gate C (Equal-Compute `8v` / `12v`, `N = 120` independent roots):** `BAE_BPD_COMBINED_REUSE` hits **`100.00%` exact agreement at `-8v`** and **`98.75–99.17%` at `-12v`** on BOTH Qwen Q2 checkpoints, beating `FIXED_DEPTH_SKIP` by **`+25.8 to +41.8 pp`** (`p < 1e-12`), `RESID_NORM_REUSE` by **`+10.8 to +15.8 pp`** (`p <= 1.7e-6`), and `RANDOM_REUSE_MATCHED` by **`+8.2 to +15.9 pp`** (`p <= 8.2e-6`), with **zero root losses (`0 / 120`)** on every single contrast!
   - **Gate E (Genuine Synchronized CUDA Wall-Clock):** On `100M_Q2_ord` (`N = 60` live plays, gate overhead billed inside total latency), `BPD_BOUNDARY_REUSE_GateA` delivers **`1.359×` real CUDA speedup** (`603.4 ms` vs `820.1 ms`, gate `14.7 ms = 2.43%`) and `BAE_BPD_COMBINED_GateA` delivers **`1.253×` real CUDA speedup** (`654.7 ms` vs `820.1 ms`), both at **`90.0% == 90.0%` GT accuracy and `100.0%` exact agreement**.

### 2. Explicit Caveats, Failed Sub-Hypotheses & Conditions for Production

1. **Gate D Anti-Goodhart Null on Temporal Visit Order (`BAE` vs `CTRL_SHUFFLED_BAE`):**
   - Although visit-ordered `BoundaryBAE` achieves `~15×` lower unsupervised reconstruction+transition MSE than matched-exposure `CTRL_SHUFFLED_BAE`, the supervised reliability head trained on `CTRL_SHUFFLED_BAE` **statistically ties** `BAE_BOUNDARY_REUSE` across BOTH Qwen Q2 checkpoints (`0.00 pp` at `8v`, `+0.83 / -0.42 pp` at `12v`, Holm `p = 1.0`) AND `Aleph-A-1B` (`94.12% == 94.12%` at `6v`).
   - Furthermore, pure unsupervised surprise (`BAE_UNSUP_SURPRISE_REUSE`) fails Gate A on `30M` and saves only `0.53v` on `100M`.
   - **Interpretation:** The mechanism that works is **calibrated boundary-state reliability gating** (separating resolved states from false-convergence overwrite/revocation traps via state projections, lens confidence, and sparse bottleneck codes), NOT temporal visit-order transition surprise alone.
2. **Unfused Python Multi-Boundary Gate Overhead (`BAE_BPD_COMBINED_12v`):**
   - While single-exit-dominated `GateA` runs achieved `1.253–1.359×` real CUDA speedup, evaluating 2–3 boundaries in unfused Python with per-boundary host syncs (`43.7 ms`) dragged `BAE_BPD_COMBINED_12v` to `835.5 ms` (`0.982×`). Realizing the full `~1.30–1.35×` speedup across tighter multi-boundary budgets requires moving the tiny `20d`/`32d` linear+MLP gate into a zero-sync GPU kernel.
3. **Multi-Token `KV-JSON` Unconditional Reuse Limit:**
   - Unconditional `A4_occ1` skipping is strictly lossless (`95.31%` val acc, `1.103×` real CUDA), and `REUSE_a` on `B4_occ1` beats `SKIP` by `+29.69 pp` (`75.00%` vs `45.31%`), but unconditional `B4_occ1` reuse still drops value accuracy by `-20.3 pp`. Multi-token autoregressive generation requires **per-token/per-stage selective gating** rather than static whole-sequence reuse.
4. **Aleph Zero-CoT Competence Boundary:**
   - On forced zero-CoT prefixing (`{"decision":"`), Aleph `FULL_24v` is competent on `nl_custody` (`77.8%` eval) but at chance (`50.0%`) on `nl_evidence` and `db_*`. Aleph therefore validates cross-architecture residual physics (including phase-inverted Pass-2 entry blocks `alpha = -0.71/-0.85/-0.60`), conformal exact-agreement preservation (`8.03v` at `95.6%`), and CUDA scaling (`1.38–1.42×`), while high-accuracy GT task gating is established on the two Qwen Q2 checkpoints.
5. **Strict Accounting Discipline:**
   - All `1.25–1.47×` speedups reported here belong strictly to **approximate recurrent reuse** (`CATERPILLAR-CACHE`), never conflated with strict fixed-work kernel optimization (`FULL_EXACT = 1.000×`) or reduced-work skipping (`SKIP`). Clean-room license boundary respected 100% (zero FoldRT code read or copied).
