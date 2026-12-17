# JESTA-12-3050 Execution Report (`dev01` Qualification, Contention Deferral & Stage B Calibration)

- **Branch:** `research/jesta-12-3050-dev01` (branched from pinned commit `fa1cddf8b14622e30c798e81668e957d0e87d225`; target PR base: `research/jesta-12-3050`)
- **Date:** `2026-12-14`
- **Overall Status:**
  - **Stage A Pinned Source & CPU Qualification:** **PASS** (compile, 2-root CPU smoke + exact bit-identical 18/18 NPZ replay, all 9 named checks, shared-only residual preservation, shuffled sufficient-statistic pooled-sum conservation, zero-direction fail-closed gate, step-level & full 384-step non-orthogonal gauge transport).
  - **Stage A RTX 3050 CUDA Qualification & 64-Root Development:** **DEFERRED_ON_3050_CONTENTION_AND_THERMAL_LIMIT** (5 documented deferrals over 23 minutes caused by concurrent external `LoopedTransformers-ink-coda-01` GPU jobs holding `2225–3947 MiB` of `4096 MiB` VRAM and driving the RTX 3050 Laptop GPU to `85–89 C >= 82 C` hard thermal stop). **Stage A development scores (`26272000..26274063`) remain 100% UNOPENED**; CPU was NOT substituted for the blocked RTX 3050 CUDA campaign per `PROTOCOL.md`.
  - **Stage B Independent INTACT/SADL Controllability Instrument:** **COMPLETE (Instrument Engineering + Exact Official SADL Port + 64-Root Oracle Headroom Calibration; NO broad neural training executed).**

---

## 1. Pinned Source, Dependency, & Seed-Disjointness Audit

All pinned source files were checked out with `core.autocrlf=false` (canonical LF) and remain **completely unmodified** relative to `fa1cddf8b14622e30c798e81668e957d0e87d225`:

| Artifact | Verified SHA-256 | Status |
| --- | --- | --- |
| `research/jesta-12-3050/gym.py` | `895abc9a547465d652bf7a85b94894d6fff516fdd9abb7ae96b8d93eb8e39f7a` | Unmodified, `py_compile` PASS |
| `research/jesta-12-3050/PROTOCOL.md` | `908f89e7886e3fadf2a5b43d72bee73f64cf1d28648a76ffea44c8b62186bfc0` | Unmodified |
| `research/jesta-09/run.py` | `7edd3629a17a935e59c8162ed7f18e7b5ef807246db25d0c8b0abbc959d0b74b` | Matches `gym.py` `DEP` pin |
| EvalMath `preflight.py` (`814bc8f4...`) | `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602` | Matches `gym.py` `PREFLIGHT` pin |

- **Seed collision audit across `research/jesta-*` and `research/workstreams/`:** **Zero collisions** for Stage A smoke (`26282000..26284001`, template `+71000`), Stage A development (`26272000..26274063`, template `+70000`), and Stage B calibration (`26310000..26319999`).
- **Sealed / confirmation data access:** None.

---

## 2. Stage A CPU Qualification & Mathematical Invariants (ALL PASSED)

Executed on WSL2 (`Linux-6.18.58.1-microsoft-standard-WSL2-x86_64`, Python `3.10.12`, `torch 2.5.1+cu121`, `numpy 2.2.6`) with `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`. Full structured evidence is in `dev01/cpu_qualification_receipt.json`, and all 18 compressed per-arm CPU smoke NPZ arrays are preserved verbatim in `dev01/smoke_cpu/`.

### 2.1 Integrated CPU Smoke + Independent Exact Replay

- **Commands:**
  - `python -m py_compile gym.py` (PASS)
  - `python gym.py --phase smoke --device cpu --out runs/smoke-cpu` (`81.36s` wall, `46.37s` gym internal, exit `0`)
  - `python gym.py --phase smoke --device cpu --out runs/smoke-cpu-replay` (`46.00s` wall, exit `0`)
- **All 9 named checks passed:** `control_energy_gauge`, `minimum_energy_witness`, `replicated_dose_parity`, `seed_disjoint`, `all_arm_delivered_dose`, `blackout_writes_and_statistics`, `finite_psd_posteriors`, `same_device_replay`, `causal_suffix`.
- **Exact independent CPU replay:** **18/18 per-arm NPZ files bit-identical** (`max_abs_pred = 0.0`, `max_abs_dose = 0.0`, `max_abs_posterior = 0.0`, identical input hashes across `train`/`nominal`/`shift`).
- **Per-arm CPU smoke diagnostics (`shift` condition):**

| Arm | `dose_error` | `blackout_write` | `blackout_statistics` | `zero_direction` | `min_visible_direction` | `max_radius` | `min_cov` | `posterior_error` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen` | `0.0` | `0.0` | `0.0` | `0` | `null` | `0.0000` | `0.002862` | `4.44e-16` |
| `pooled` | `9.37e-17` | `0.0` | `0.0` | `0` | `0.017180` | `0.7540` | `0.002856` | `0.0` |
| `shared` | `7.98e-17` | `0.0` | `0.0` | `0` | `0.016697` | `0.7711` | `0.002856` | `4.44e-16` |
| `shrink_only` | `2.43e-17` | `0.0` | `0.0` | `0` | `0.017305` | `0.8094` | `0.002856` | `3.33e-16` |
| `hybrid` | `2.78e-17` | `0.0` | `0.0` | `0` | `0.018018` | `0.8229` | `0.002856` | `2.22e-16` |
| `sham0` | `2.43e-17` | `0.0` | `0.0` | `0` | `0.018022` | `0.8244` | `0.002856` | `4.44e-16` |
| `sham1` | `3.12e-17` | `0.0` | `0.0` | `0` | `0.018023` | `0.8243` | `0.002856` | `4.44e-16` |
| `legacy_rls` | *(unconstrained)* | *(n/a)* | *(n/a)* | *(n/a)* | *(n/a)* | *(n/a)* | `0.002858` | *(n/a)* |
| `oracle_mode` | *(privileged)* | *(n/a)* | *(n/a)* | *(n/a)* | *(n/a)* | *(n/a)* | `0.003062` | *(n/a)* |

### 2.2 Independent CPU Invariant & 384-Step Gauge-Transport Qualification (`dev01/qualify_invariants.py --device cpu`)

All mathematical invariants required by `PROTOCOL.md` before full scoring passed on CPU to FP64 machine precision:

- **Initialization mean identity (`mean_j W_init == W`):** `1.11e-16`.
- **Shared-only residual preservation across all 384 steps:** `max_drift = 5.55e-16`.
- **Shuffled sufficient-statistic pooled-sum conservation across all 384 steps (`sham0`, `sham1`):**
  - `max_pooled_F_sum_err = 1.78e-15`, `max_pooled_Y_sum_err = 1.78e-15`, `max_pooled_mass_sum_err = 3.33e-16`.
- **Zero-direction fail-closed gate:** `2/2` detected.
- **Step-level non-orthogonal gauge transport (`Q` 4×4, `P` 7×7):** `candidate_err <= 1.72e-14`, `delta_err <= 5.16e-17`, `norm_err <= 9.77e-15` across `pooled`, `shared`, `shrink_only`, `hybrid`.
- **Full 384-step live trajectory gauge transport (`orth Q`, non-orthogonal `U` $\kappa=6$, all 7 arms via `gym.run_arm`):** `max_pred_equiv_err <= 5.94e-15`, `max_dose_inv_err <= 1.60e-16`, `max_posterior_inv_err <= 5.22e-15`.
- **Full 384-step live trajectory non-orthogonal `Q` ($\kappa=5$) + non-orthogonal `U` ($\kappa=6$) on `hybrid` (transforming $P_0 \to Q I_4 Q^T$):** `max_pred_equiv_err = 3.55e-15`, `max_dose_inv_err = 7.98e-17`, `max_posterior_inv_err = 2.71e-15`.

---

## 3. RTX 3050 Hardware Blocker: Contention & Thermal Limit Deferral

Per `PROTOCOL.md` ("Check `nvidia-smi` and process ownership; defer on contention, do not kill unrelated processes... free >=2300 MiB, physical cap <=4 GiB... stop at 82 C or unsafe resource usage... Use CPU when checking exact references, not as an unreported replacement for a failed CUDA campaign"):

- **Target device verified:** `GPU 0: NVIDIA GeForce RTX 3050 Laptop GPU` (`GPU-113d2889-9c86-faac-ad21-8db35f945b89`, `4096 MiB`, driver `610.62`; no RTX 5080 attached/touched).
- **Five consecutive preflight deferrals (`14:56–15:19`, details in `dev01/cuda_contention_thermal_log.json`):**
  1. `14:56:30`: External `LoopedTransformers-ink-coda-01` `train_mini.py` (PID `4932`) held `2425 MiB` (`1538 MiB` free `< 2300 MiB`), GPU at **`85–87 C >= 82 C`**.
  2. `15:07:05`: Follow-up `train_mini.py` (PID `21272`) held `3947 MiB` (`12 MiB` free `< 2300 MiB`, `100%` util), GPU at **`86–87 C >= 82 C`**.
  3. `15:10:56`: Third `train_mini.py` (PID `22880`) held `2237 MiB` (`1726 MiB` free `< 2300 MiB`), GPU at **`86–88 C >= 82 C`**.
  4. `15:16:58`: After PID `22880` exited (`0 MiB`), GPU remained `84–86 C > 80 C` during cooldown wait until `diag_train.py` (PID `9944`, started `15:15:27`) claimed `2225 MiB` (`1738 MiB` free `< 2300 MiB`) at **`87 C`**.
  5. `15:19:14`: After PID `9944` exited (`0 MiB`, `83 C`), GPU climbed back to `86–87 C` during cooldown wait until `diag_fp32.py` (PID `17952`, started `15:17:51`) claimed `3035 MiB` (`928 MiB` free `< 2300 MiB`) at **`88–89 C`**.
- **Compliance actions taken:** Zero external processes were killed or modified; zero CUDA smoke or development runs were forced past the `82 C` / `2300 MiB` guards; Stage A development (`26272000..26274063`) was **NOT** opened on CPU so the fresh split remains uncontaminated for clean RTX 3050 execution once contention clears and the GPU cools below `80 C`.

---

## 4. Stage B Independent INTACT/SADL Controllability Instrument (Completed, Non-Neural)

Per `PROTOCOL.md` ("Worker can prepare B source/CPU analytical tests under this budget"):

- **Official SADL verbatim port (`stage_b/sadl_official.py`, `stage_b/THIRD_PARTY_NOTICES.md`, `stage_b/sadl_unit_tests.json`):**
  - Pinned to `https://github.com/zju3dv/SADL` commit `45dc31a0c7019231932fe28dce28d49037a8cdda` (MIT license, `LICENSE` SHA-256 `18050da872...`).
  - Exact **`0.0`** absolute parity against verbatim upstream `regularizers.py` across `d0`, `k_exc`, `k_tr`, `q`, `supply_loss`, and `total_loss`.
  - Verified gradient routing strictly to encoder `h` (zero to projector `z`) on mean-dominated collapse, exact `0.0` when `k >= q` or `q = 0`, and global scale + orthogonal rotation invariance.
- **Independent controllability instrument (`stage_b/control_instrument.py`, `stage_b/PROTOCOL_STAGE_B.md`, `stage_b/calibration_64/`):**
  - 4D physical state, 4D predictable nuisance ($\rho=0.94$ vs physical $\rho=0.62$), rank-2 action, $H \in \{1,4,8\}$, non-orthogonal gauge $S \in GL(8)$ ($\kappa=6.0$), 4 switching modes, 25% sensor dropouts, 64 independent roots (`26310000..26310063`, `144` paired queries/root), verified **bit-identical** on independent replay.
  - Exact constrained-optimization gauge invariance `<= 4.00e-15` across $H \in \{1,4,8\}$; explicit rank-deficient $H=1$ Gram pseudoinverse non-equivariance witness (`6.4784`); $H=1$ unreachable separation (`residual = 1.1402`, `energy = inf`); $H=4/8$ action-ambiguity nullspace checks (`dim 4 / 12`, `goal_diff <= 1e-15`).
  - **Calibration results (`geom_success = sqrt(ctrl_success * nuis_rejection)`):**
    - `oracle_least_energy` *(privileged)*: **`1.0000`**
    - `causal_oblique_ctrl` *(strong causal Sylvester decoupling baseline)*: **`0.4747`** (`+0.4204` over `causal_orth_subspace = 0.0543`, `108x` lower spurious nuisance energy, `64/64` wins, `p = 1.084e-19`, `H=1` reachability AUROC `0.9884`)
    - `causal_obs_ls`: `0.0475`; `sham_metric0/1`: `0.0125 / 0.0133`; `zero_action`: `0.0000`.
    - **Privileged oracle headroom above strong non-neural causal baseline:** **`+0.5253`** (`64/64` wins, 95% CI `[+0.4946, +0.5555]`, exact two-sided sign `p = 1.084e-19`).
    - **Strict pinned EvalMath preflight:** 95/95 sham variation floor `0.079786 < 0.0800` (registered floor preserved at `0.0800`); `approx_resolvable_effect = 0.1171` (at 128 confirmation worlds, 6 planned comparisons); verdict `SEAL_FRESH_CONFIRMATION` (exit `2`, only reason `heldout_unsealed`, `confirmation_authorized = false`).
  - **Neural training status:** **NOT RUN** (requires separate explicit authorization).

---

## 5. Separated Verification Ledger

| Category | Check / Run | Outcome | Evidence |
| --- | --- | --- | --- |
| Local CPU | `python -m py_compile gym.py` & Stage B / `dev01` scripts | **PASS** | `dev01/MANIFEST.json` |
| Local CPU | `gym.py --phase smoke --device cpu` + independent replay (18/18 NPZ bit-identical) | **PASS** | `dev01/cpu_qualification_receipt.json`, `dev01/smoke_cpu/` |
| Local CPU | `dev01/qualify_invariants.py --device cpu` (residuals, sham sums, 384-step non-orth gauge) | **PASS** | `dev01/cpu_qualification_receipt.json` |
| Local CPU | `stage_b/sadl_official.py` verbatim parity (`0.0` diff vs `zju3dv/SADL@45dc31a0`) | **PASS** | `stage_b/sadl_unit_tests.json` |
| Local CPU | `stage_b/control_instrument.py` (64 roots, unit checks, EvalMath, bit-identical replay) | **PASS** | `stage_b/calibration_64/` |
| Local CUDA | `gym.py --phase smoke --device cuda` + CUDA replay + CPU/CUDA NPZ parity | **BLOCKED / DEFERRED** | `dev01/cuda_contention_thermal_log.json` (`85–89 C >= 82 C`, `12–1740 MiB < 2300 MiB`) |
| Local CUDA | `dev01/qualify_invariants.py --device cuda` | **BLOCKED / DEFERRED** | Same RTX 3050 contention/thermal blocker |
| Local CUDA | `gym.py --phase development --device cuda` (64 roots) + replay + CPU replay + `dev01/analyze_j12_dev01.py` | **UNRUN (Gated on CUDA qualification)** | Fresh dev seeds `26272000..26274063` remain unopened |
| Local CUDA | Stage B neural training (`jepa_sigreg`, `jepa_sadl`, `jepa_sadl_ctrl`, loops) | **UNRUN (Out of scope without authorization)** | `stage_b/PROTOCOL_STAGE_B.md` |
| Hosted CI | GitHub Actions checks on pushed branch / PR | **Check post-push** | Recorded in PR / handoff |

---

## 6. Exact Resume Commands (Once RTX 3050 Is Free & `< 80 C`)

1. Pause/finish concurrent `LoopedTransformers-ink-coda-01` GPU jobs and verify `nvidia-smi` shows `free >= 2300 MiB` and `temp <= 80 C` on `GPU-113d2889-9c86-faac-ad21-8db35f945b89`.
2. In `research/jesta-12-3050` with `CUDA_VISIBLE_DEVICES=GPU-113d2889-9c86-faac-ad21-8db35f945b89 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`:
   - `python gym.py --phase smoke --device cuda --out runs/smoke-3050`
   - `python gym.py --phase smoke --device cuda --out runs/smoke-3050-replay`
   - Compare all 18 NPZ files against `dev01/smoke_cpu/` (`pred <= 1e-8`, `dose <= 1e-9`, `posterior <= 1e-8`) and exact CUDA replay (`0.0`), and run `python dev01/qualify_invariants.py --device cuda`.
3. If and only if CUDA qualification passes while staying `< 82 C`:
   - `python gym.py --phase development --device cuda --out runs/dev01-3050 --preflight /path/to/pinned/preflight.py`
   - `python gym.py --phase development --device cuda --out runs/dev01-3050-replay --preflight /path/to/pinned/preflight.py`
   - `python gym.py --phase development --device cpu --out runs/dev01-cpu-replay --preflight /path/to/pinned/preflight.py` (within budget)
   - `python dev01/analyze_j12_dev01.py --run-dir runs/dev01-3050 --replay-dir runs/dev01-3050-replay --cpu-replay-dir runs/dev01-cpu-replay --out-dir dev01`
