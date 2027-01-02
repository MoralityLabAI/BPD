# BD-EXIT-01 Reconciliation (#487 vs #488): Non-JVP Reference-to-Beat, Targeted JVP Cascades & Separate Latency / Risk / Accuracy Gates

**Verdict:** **`FRONTIER_SPLIT`** — with **`ref_no_jvp_ucb05`** (`16.6%` visit savings -> **`+10.9%` real wall-clock speedup**, `1.7%` root risk, formal non-inferiority passed) as the **strongest practical default on current hardware**, while targeted JVP (`targeted_jvp_grayzone_ucb05`, `0.10` calls/play) rescues always-on JVP from a `-21.4%` wall-clock slowdown to **`+7.1%` real speedup** at **`0.0%` Astra stationary-trap failure**, and `#487`'s higher-upside `26.4%` savings point (`pr487_jvp_only_save12`) passes formal accuracy non-inferiority (`1s95 = -1.67 pp >= -2.5 pp`) but fails the real wall-clock latency gate (`+2.1%`, 95% CI spans zero).

---

## 1. Executive Summary & Reconciled Provenance

| Anchor | Reference / SHA-256 |
|---|---|
| **PR #487 (LSA-Typed Loop Depth)** | [`MoralityLabAI/BPD#487 @ 8641085c`](https://github.com/MoralityLabAI/BPD/pull/487) (`research/bd_exit_01/` — left 100% immutable) |
| **PR #488 (Native Gimme Stage-Skipping)** | [`MoralityLabAI/BPD#488 @ 185f80c2`](https://github.com/MoralityLabAI/BPD/pull/488) (`research/bd-exit-01-native/`) |
| **Astra 04–07 Theory Pin** | [`MoralityLabAI/RSITopology @ b2bc6bff`](https://github.com/MoralityLabAI/RSITopology/tree/b2bc6bfff489c2cb32d8029b6f3cef705a17e407/research/kdv-holonomy-01) |
| **Checkpoints (`base_weight_updates = 0`)** | [`AlephFunk/qwen-gimme-02-30m-checkpoints @ 051b3bac`](https://huggingface.co/AlephFunk/qwen-gimme-02-30m-checkpoints/tree/051b3bacec69efaff875b9889216bba679101d5b) (`30m_q2_ord` `947c2e5b...`, `30m_q1_ord` `00f03ac8...`) |
| **Reconciliation Preregistration Lock** | [`PREREGISTRATION.json`](PREREGISTRATION.json) (`sha256 = 1074dd3f...`, locked strictly prior to cascade fitting & live latency timing) |
| **Frozen Cascade Policies (`train`+`cal` ONLY)** | [`receipts/frozen_reconcile_policies_30m_q2_ord.json`](receipts/frozen_reconcile_policies_30m_q2_ord.json) (`86e7482d...`), [`receipts/frozen_reconcile_policies_30m_q1_ord.json`](receipts/frozen_reconcile_policies_30m_q1_ord.json) (`27117bdb...`) |
| **Live Latency & 3-Gate Evaluation Receipts** | [`receipts/reconcile_three_gate_evaluation.json`](receipts/reconcile_three_gate_evaluation.json), [`receipts/live_latency_summary_30m_q2_ord.json`](receipts/live_latency_summary_30m_q2_ord.json), [`receipts/live_latency_summary_30m_q1_ord.json`](receipts/live_latency_summary_30m_q1_ord.json) |

### Core Reconciliation Conclusions

1. **Direct `#487` vs `#488` Reconciliation:**
   - **Agreement 1 (Astra 04–07 confirmed):** Both PRs independently confirm that equating stationary state displacement (`||Delta h||/||h|| <= tau`) with correctness fails catastrophically (`37.5%–51.6%` stationary-trap failure in `#487`; `63.4%–73.3%` false-convergence rate on `disp_rel <= q25` in `#488`).
   - **Agreement 2 (Nested `Q2 >> Flat Q1`):** Both PRs find that nested `30m_q2_ord` (`P4 ((A4)^2 B4 M4)^2 C8`) is far better suited to adaptive loop depth than flat `30m_q1_ord` (`P4 A4^4 B4^2 M4^2 C8`). On live wall-clock measurements here, **zero policies achieve net wall-clock speedup on `30m_q1_ord` (`-1.9%` to `-38.8%` vs `44v`)**, whereas `ref_no_jvp_ucb05` achieves **`+10.9%`** real speedup on `30m_q2_ord`.
   - **Agreement 3 (Always-on JVP fails practical latency):** Both PRs find that always-on JVP does not beat a strong calibrated `no_jvp` baseline on overall accuracy or wall-clock latency (`#488`: eager `forward_ad` took `103–197 ms/stage`; `#487`-reconciled: `pr487_cal_jvp_ucb05` is **`-21.4%` slower than unmodified `44v`**).
   - **Root Cause of `#487` vs `#488` Accuracy Divergence:** `#488` used naive stage-skipping truncation (`A4/B4 -> C8`, breaking the `P4 -> A4 -> B4 -> M4 -> C8` LSA type contract and causing `Q1` `FAIL` with `-57.5%` worst-family collapse and non-monotone `Q2` cliffs). `#487` enforced **LSA-typed loop-depth reduction** (`P4 -> A4^r_A -> B4^r_B -> M4^r_M -> C8`), restoring monotonic depth curves and `99.2%–99.6%` preservation.

2. **Preserving Both `#487` Operating Points Under Three Separate Gates (`30m_q2_ord`, `120` Confirm Roots / `240` Plays):**
   - **Reference-to-Beat (`ref_no_jvp_ucb05`, `7.30v` / `16.6%` MAC savings, `0` JVP calls):** Passes **ALL THREE absolute gates** (`GATE L`: **`+10.9%` real wall-clock speedup**, `+62.9 ms` saved, 95% CI `[+34.4, +91.1] ms`, $p = 4.20 \times 10^{-7}$; `GATE R`: `1.7% <= 5.0%` root disagreement; `GATE A`: `88.8%` GT acc, one-sided 95% NI lower bound `-2.08 pp >= -2.5 pp`, worst-family `-2.1 pp`).
   - **Preserved Tier 1 Defensible Risk-Controlled Point (`pr487_cal_jvp_ucb05`, `5.79v` / `13.2%` MAC savings, always-on 3-dir JVP):** Achieves the tightest tail risk (`0.8%` root disagreement, `0.0%` stationary-trap failure, `89.2%` GT acc, `1s95 = -1.25 pp`), **PASSING `GATE R` and `GATE A`**, **but FAILING `GATE L`** (`701.7 ms` vs `577.8 ms` = **`-21.4%` slower than full `44v`**, `+186.8 ms` slower than `ref_no_jvp_ucb05`, Holm $p = 1.89 \times 10^{-16}$).
   - **Preserved Tier 2 Higher-Upside Candidate (`pr487_jvp_only_save12`, `11.61v` / `26.4%` MAC savings, always-on 3-dir JVP):** **PASSES `GATE A` formal non-inferiority** (`89.6% == 89.6%` GT acc, `1s95 = -1.67 pp >= -2.5 pp`, worst-family `-2.1 pp`) and **`GATE R`** (`5.0% <= 5.0%` root disagreement), **but FAILS `GATE L`** (`565.4 ms` vs `577.8 ms` = `+2.1%`, paired `+12.3 ms`, 95% CI `[-14.7, +39.7] ms` spans zero; `+50.6 ms` slower than `ref_no_jvp_ucb05`, Holm $p = 3.50 \times 10^{-5}$).

3. **Targeted JVP Cascades (`0.10–0.37` JVP calls/play — 7×–27× Fewer Calls than Always-On):**
   - **`targeted_jvp_grayzone_ucb05` (`0.10` JVP calls/play):** Recovers genuine real wall-clock speedup (**`+7.1%` vs full `44v`**, `+41.1 ms` saved, 95% CI `[+16.3, +65.9] ms` -> **PASSES `GATE L` vs full!**), eliminates stationary-trap failures (**`0.0%`** vs `3.1%` for `ref_no_jvp` -> **PASSES `GATE R <= ref`**), and passes **`GATE A`** (`88.8%`, `1s95 = -2.08 pp`, `wf = -4.2 pp`). However, it still trails `ref_no_jvp_ucb05` by `+21.8 ms` (`+4.2%`, 95% CI `[-2.1, +44.8] ms`, Holm $p = 1.96 \times 10^{-2}$) because prefix-cache preparation on decision stages costs **`9.74 ms` (`0.76v`) per decision stage** even when JVP is skipped.
   - **`targeted_jvp_1dir_veto_ucb05` (`0.37` 1-dir tangent calls/play):** Passes `GATE L` vs full (`+6.7%`, `+38.6 ms`), `GATE R` (`2.5% <= 5.0%`), and `GATE A` (`89.2%`, `1s95 = -1.67 pp`, `wf = -2.1 pp`), trailing `ref_no_jvp` by `+24.3 ms` (`+4.7%`).
   - **`targeted_jvp_upside_save12` (`0.13` calls/play):** Beats `ref_no_jvp_ucb05` on real wall-clock latency (**`485.7 ms`, `+15.9%` vs full, `-29.2 ms` faster than `ref_no_jvp`**, Holm $p = 1.35 \times 10^{-2}$), **but FAILS both `GATE R`** (`5.8%` root risk > `5.0%`, `12.5%` stationary traps) and **`GATE A`** (`87.5%` GT acc, `1s95 = -4.17 pp < -2.5 pp`, `wf = -8.3 pp`).

---

## 2. Three-Gate Reconciliation Results on `30m_q2_ord` (`120` Disjoint Confirm Roots / `240` Plays)

**Live-vs-Offline Parity Audit:** `1,919 / 1,920` (`99.95%`) exact step & JVP-call match and **`1,920 / 1,920` (`100.00%`)** exact prediction match (the single step boundary difference is `pr487_jvp_only_save12` on `F2_001/orig`, where offline score `0.809884` sat `7.4e-6` above `tau = 0.809877`, with identical prediction `0`). All timings use sync-free GPU tensor gating (at most 1 scalar decision sync per decision step, zero per-stage `.item()` stalls) with randomized paired interleaved policy ordering per play.

### 2.1 Hardware Latency Microbenchmark (`30m_q2_ord`, RTX 5080 via VRAMorama)

| Primitive | Median Latency (`ms`) | Equivalent Visits (Break-Even) |
|---|---:|---:|
| 4-layer stage (`return_prefix_cache=False`, used by `full_44v` & `ref_no_jvp`) | `51.23 ms` | `4.00v` |
| 4-layer stage (`return_prefix_cache=True`, required on JVP-eligible decision stages) | `60.96 ms` | `4.76v` |
| Prefix-cache preparation overhead (`chunk(S-1) + step(1)` split) | `+9.74 ms` | **`0.76v` / decision stage** |
| Cached 1-dir centered FD JVP (`[2, 1, H]`, 4 layers) | `28.90 ms` | **`2.26v` / call** |
| Cached 3-dir batched FD JVP (`[6, 1, H]`, 4 layers) | `15.13 ms` | **`1.18v` / call** |

> **Systems takeaway:** Because `[6, 1, H]` batched 3-dir JVP and `[2, 1, H]` 1-dir JVP are kernel-launch bound on RTX 5080, 3-dir batching costs no more wall-clock time than 1-dir. Crucially, the dominant latency tax on targeted JVP (`0.10–0.14` calls/play) is **not** the triggered JVP call itself (`~1.5–2.1 ms/play`), but the **`~9.74 ms/stage` (`~20 ms/play`) eager prefix-cache split** paid on decision stages where JVP is skipped. Eliminating that split via a fused single-pass GatedDeltaNet kernel that emits the `S-1` prefix state at zero extra launch cost is the exact engineering prerequisite for targeted JVP to match or beat `ref_no_jvp_ucb05` on all three gates simultaneously.

### 2.2 Gate L (Measured Wall-Clock Latency) — `30m_q2_ord`

| Policy | `GATE L` vs Full (`>=5%`) | `GATE L` vs Ref (`<=Ref`) | Mean Wall (`ms`) | Median Wall (`ms`) | Speedup vs Full (`95% CI ms saved`) | $\Delta$ vs `ref_no_jvp` (`95% CI ms`, Holm $p$) | JVP Calls/Play | MAC Net Saved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `full_44v` | — | `FAIL` | `577.8` | `550.8` | `0.0%` (`[0.0, 0.0]`) | `+62.9 ms` (`[+34.4, +91.1]`, `4.20e-07`) | `0.00` | `0.0%` (`0.00v`) |
| **`ref_no_jvp_ucb05`** (**REF**) | **`PASS`** | **REF** | **`514.9`** | **`495.1`** | **`+10.9%`** (`[+34.4, +91.1]`) | **`0.0 ms`** (`—`) | **`0.00`** | `16.6%` (`7.30v`) |
| `pr487_cal_jvp_ucb05` (Tier 1) | **`FAIL`** | **`FAIL`** | `701.7` | `671.1` | **`-21.4%`** (`[-158.9, -91.3]`) | `+186.8 ms` (`[+154.3, +220.1]`, `1.89e-16`) | `2.70` | `13.2%` (`5.79v`) |
| `pr487_jvp_only_save12` (Tier 2) | **`FAIL`** | **`FAIL`** | `565.4` | `528.0` | `+2.1%` (`[-14.7, +39.7]`) | `+50.6 ms` (`[+23.7, +75.2]`, `3.50e-05`) | `2.27` | `26.4%` (`11.61v`) |
| **`targeted_jvp_grayzone_ucb05`** | **`PASS`** | `FAIL` (`+4.2%`) | `536.7` | `517.5` | **`+7.1%`** (`[+16.3, +65.9]`) | `+21.8 ms` (`[-2.1, +44.8]`, `1.96e-02`) | **`0.10`** | `15.7%` (`6.89v`) |
| **`targeted_jvp_veto_ucb05`** | **`PASS`** | `FAIL` (`+5.5%`) | `542.9` | `526.9` | **`+6.0%`** (`[+11.5, +58.8]`) | `+28.0 ms` (`[+4.7, +50.2]`, `6.64e-03`) | **`0.14`** | `16.6%` (`7.28v`) |
| **`targeted_jvp_1dir_veto_ucb05`** | **`PASS`** | `FAIL` (`+4.7%`) | `539.2` | `506.6` | **`+6.7%`** (`[+11.7, +66.1]`) | `+24.3 ms` (`[-0.7, +47.8]`, `1.96e-02`) | **`0.37`** | `18.4%` (`8.12v`) |
| **`targeted_jvp_upside_save12`** | **`PASS`** | **`PASS`** (`-5.7%`) | **`485.7`** | **`449.6`** | **`+15.9%`** (`[+66.2, +118.0]`) | **`-29.2 ms`** (`[-53.6, -4.6]`, `1.35e-02`) | **`0.13`** | `25.4%` (`11.17v`) |

### 2.3 Gate R (Risk & Calibration) & Gate A (Accuracy & Formal Non-Inferiority) — `30m_q2_ord`

| Policy | `GATE R` (`<=5%` / `<=Ref`) | Root Dis. (`n/120`) | Exact Pres. | FC Rate | **Stat-Trap Fail** | `GATE A` (`NI` / `>=Ref`) | GT Acc | $\Delta$ vs Full (`1-sided 95% NI`) | Worst-Fam Reg. | $\Delta$ vs Ref (`95% CI`, Holm $p$) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `full_44v` | — | `0.0%` (`0`) | `100.0%` | `0.0%` | `0.0%` | CEILING | `89.6%` | `+0.00 pp` (`+0.00 pp`) | `+0.0 pp` | `+0.83 pp` (`[+0.00, +2.08]`, `0.157`) |
| **`ref_no_jvp_ucb05`** (**REF**) | **`PASS` / REF** | **`1.7%`** (`2`) | `99.2%` | `0.9%` | `3.1%` | **`PASS_NI` / REF** | `88.8%` | `-0.83 pp` (`-2.08 pp`) | `-2.1 pp` | `0.00 pp` (`—`) |
| **`pr487_cal_jvp_ucb05`** (Tier 1) | **`PASS` / `<Ref`** | **`0.8%`** (`1`) | **`99.6%`** | **`0.5%`** | **`0.0%`** | **`PASS_NI` / `>=Ref`** | **`89.2%`** | `-0.42 pp` (`-1.25 pp`) | `-2.1 pp` | `+0.42 pp` (`[+0.00, +1.25]`, `1.00`) |
| **`pr487_jvp_only_save12`** (Tier 2) | **`PASS` / `>Ref`** | `5.0%` (`6`) | `97.5%` | `1.4%` | `3.1%` | **`PASS_NI` / `>=Ref`** | **`89.6%`** | `+0.00 pp` (`-1.67 pp`) | `-2.1 pp` | `+0.83 pp` (`[-0.83, +2.50]`, `1.00`) |
| **`targeted_jvp_grayzone_ucb05`** | **`PASS` / `<=Ref`** | `1.7%` (`2`) | `99.2%` | `0.9%` | **`0.0%`** | **`PASS_NI` / `>=Ref`** | `88.8%` | `-0.83 pp` (`-2.08 pp`) | `-4.2 pp` | `+0.00 pp` (`[-1.25, +1.25]`, `1.00`) |
| `targeted_jvp_veto_ucb05` | **`PASS` / `<=Ref`** | `1.7%` (`2`) | `99.2%` | `0.9%` | `3.1%` | **`PASS_NI` / `>=Ref`** | `88.8%` | `-0.83 pp` (`-2.08 pp`) | `-2.1 pp` | `+0.00 pp` (`[+0.00, +0.00]`, `1.00`) |
| `targeted_jvp_1dir_veto_ucb05` | **`PASS` / `>Ref`** | `2.5%` (`3`) | `98.8%` | `0.9%` | `3.1%` | **`PASS_NI` / `>=Ref`** | **`89.2%`** | `-0.42 pp` (`-1.67 pp`) | `-2.1 pp` | `+0.42 pp` (`[+0.00, +1.25]`, `1.00`) |
| `targeted_jvp_upside_save12` | **`FAIL`** | `5.8%` (`7`) | `96.7%` | `3.3%` | `12.5%` | **`FAIL`** | `87.5%` | `-2.08 pp` (`-4.17 pp`) | `-8.3 pp` | `-1.25 pp` (`[-3.33, +0.42]`, `1.00`) |

---

## 3. Secondary Arm Verification: `30m_q1_ord` (`60` Timed Roots / `120` Confirm Roots Full Risk & Accuracy)

**Live-vs-Offline Parity:** **`960 / 960` (`100.00%`, `0` mismatches)**.

| Policy (`30m_q1_ord`) | `GATE L` (Wall `ms`, vs Full) | `GATE R` (Root Dis., Stat-Trap) | `GATE A` (GT Acc, `1s95 NI`, Worst-Fam) | JVP Calls/Play |
|---|---:|---:|---:|---:|
| `full_44v` | `558.1 ms` (`0.0%`) | `0.0%`, `0.0%` | `91.2%`, `+0.00 pp`, `+0.0 pp` | `0.00` |
| `ref_no_jvp_ucb05` | **`FAIL`** (`582.6 ms`, `-4.4%`) | **`PASS`** (`0.8%`, `3.2%`) | **`PASS_NI`** (`90.8%`, `-1.25 pp`, `-2.1 pp`) | `0.00` |
| `pr487_cal_jvp_ucb05` | **`FAIL`** (`774.5 ms`, `-38.8%`) | **`PASS`** (`0.0%`, `0.0%`) | **`PASS_NI`** (`91.2%`, `+0.00 pp`, `+0.0 pp`) | `4.77` |
| `targeted_jvp_grayzone_ucb05` | **`FAIL`** (`589.7 ms`, `-5.7%`) | **`PASS`** (`0.8%`, `3.2%`) | **`PASS_NI`** (`90.8%`, `-1.25 pp`, `-2.1 pp`) | `0.19` |
| `targeted_jvp_1dir_veto_ucb05` | **`FAIL`** (`579.3 ms`, `-3.8%`) | **`PASS`** (`1.7%`, `6.5%`) | **`PASS_NI`** (`90.4%`, `-1.67 pp`, `-4.2 pp`) | `0.20` |
| `pr487_jvp_only_save12` | **`FAIL`** (`545.0 ms`, `+2.4%`) | **`FAIL`** (`21.7%`, `41.9%`) | **`FAIL`** (`86.2%`, `-8.33 pp`, `-18.8 pp`) | `2.72` |
| `targeted_jvp_upside_save12` | **`FAIL`** (`569.0 ms`, `-1.9%`) | **`FAIL`** (`5.8%`, `12.9%`) | **`FAIL`** (`89.2%`, `-3.75 pp`, `-4.2 pp`) | `0.43` |

**`Q1` Conclusion:** Flat `30m_q1_ord` achieves `0` real wall-clock speedups under risk control because its 5 sequential decision boundaries (`A4_1..M4_1`) save only `4.82v` (`11.0%`) under `UCB <= 0.05`—insufficient to amortize 5-stage gating overhead. This fully reconciles `#487` and `#488`: **only nested `30m_q2_ord` delivers verified wall-clock adaptive-depth speedup.**

---

## 4. Practical Operating Guidance & Reproducibility

- **Default production baseline (current eager hardware):** Use **`ref_no_jvp_ucb05` on `30m_q2_ord`** (`+10.9%` real wall-clock speedup, `1.7%` root risk, formal non-inferiority passed, zero JVP complexity).
- **Zero-stationary-trap safety tier:** Use **`targeted_jvp_grayzone_ucb05` on `30m_q2_ord`** (`0.10` JVP calls/play, **`+7.1%` real wall-clock speedup** vs `full_44v`, **`0.0%` stationary-trap failure**); upgrading to a fused single-pass prefix-state kernel removes its `+21.8 ms` (`+4.2%`) gap behind `ref_no_jvp_ucb05`.
- **Higher-upside research candidate (`26.4%` MAC savings):** **`pr487_jvp_only_save12`** passes formal accuracy non-inferiority (`1s95 = -1.67 pp`) and `<= 5.0%` root risk, but remains MAC-only (`+2.1%` wall-clock, CI spans zero) until fused sparse-JVP kernels reduce per-call latency from `1.18v` toward theoretical `~0.12v`.

```bash
python research/bd_exit_01_reconcile/test_reconcile.py
python research/bd_exit_01_reconcile/verify_reconcile.py
```

All tracked files are LF-normalized and checksummed in [`SHA256SUMS.txt`](SHA256SUMS.txt).
