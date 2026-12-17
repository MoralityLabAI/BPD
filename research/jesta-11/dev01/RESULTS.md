# JESTA-11-DEV01: Parameter-Information Allocation Development Campaign Results

**Scope and evidence class:** Development-only empirical pilot (`64` independent dynamics/sensor template roots, `405,504` scored post-warmup state estimates) with separate exact engineering verification (`13/13` checks, `2/2` smoke processes, `2/2` full development processes with zero numerical discrepancies), an explicitly exploratory post-hoc mechanistic audit of pooled RLS, and a separate engineering CPU-parallel / RTX 3050 GPU FP64 parity benchmark. No confirmation run, no sealed cohort access, no external model weights, no GPU compute during the registered CPU campaign, and no scaling authorization.

- **Authorized repository and branch:** `MoralityLabAI/BPD`, branch `research/jesta-11-dev01`
- **Pinned gym commit:** `5b5afc86fb2b3cfadd924db818a3625ae144c928` ([research/jesta-11](https://github.com/MoralityLabAI/BPD/tree/5b5afc86fb2b3cfadd924db818a3625ae144c928/research/jesta-11); gym source freeze `7bab712e596ea98bbe4380790ffa3948945fc525`)
- **Parent result:** JESTA-10 `d7aa35ebc504750b3dbd81f2a5e9baea9817f483`
- **Pinned generator dependency:** `research/jesta-09/run.py` (`d506b1b4aac5854ab4785a32722840bcffac5c75`, SHA-256 `7edd3629a17a935e59c8162ed7f18e7b5ef807246db25d0c8b0abbc959d0b74b`)
- **Pinned EvalMath planner:** `skills/evalmath-mechinterp-power/scripts/preflight.py` (`814bc8f4bdac895f13c2811a204ba711503b8516`, SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`)

---

## 1. Executive Summary and Strict EvalMath Verdict

Prospective parameter-information allocation (`argmax_j(pr_j * I_j)`) **failed to improve** recurrent transition learning over posterior-only allocation (`argmax_j(pi_j)`) at identical realized metric-norm update dose (`0.02` per visible step, `0.0` in blackout):

| Field | Measured Value |
|---|---|
| **Independent unit (`n_units`)** | Independent template with disjoint fit (4 worlds) and dev (nominal + shifted) worlds (`64` roots) |
| **Scored state estimates (`n_cases`)** | `405,504` (`64 * 2 * 11 * 288` post-warmup steps; repeated measures, **not** additional units) |
| **Primary contrast** | Shifted early-return bounded state MSE (`MSE / (MSE + 0.05)`): `posterior - parameter` |
| **Primary mean (95% descriptive root bootstrap)** | **`-0.00006530`** (`28` wins / `36` losses / `0` ties; 95% bootstrap `[-0.00026303, +0.00013636]`; SD `0.00081900`) |
| **Physical dose** | Exact realized metric norm `||Delta M||_(G,Q) = 0.02` on 1 slot per visible step, `0.0` in blackout (`max |err| < 1e-10`) |
| **Scientific variation floor / target / resolution** | `0.02` / `0.08` (hypothetical) / `1e-6` |
| **Matched-sham floor (95/95 tolerance)** | `0.0040891382` (order-statistic rank `64/64` of `|random0 - random1|`; schedule-variation sham, not exact primary null) |
| **Planned and reported comparisons** | `10` planned contrasts (all `10` reported) across all `11` preserved arms |
| **Estimated planning resolution / power** | `minimum_exact_sign_test_roots = 8`, `approx_worlds_for_80pct_power = 8` (for hypothetical `0.08` target), `approx_resolvable_effect = 0.02026413` at `128` planned roots — **superseded by nonpositive pilot signal** |
| **Readout selection exposure** | Development-only (`pilot_from_development_only = true`, `heldout_sealed = false`); zero confirmation roots opened |
| **EvalMath v2 `verdict` / `pilot_observation`** | **`NO_POSITIVE_PILOT_SIGNAL`** / **`NO_POSITIVE_PILOT_SIGNAL`** |
| **EvalMath `statistical_gate` / strict exit status** | **`BLOCKED`** / exit code **`2`** (`confirmation_authorized: false`) |
| **EvalMath `reasons`** | `["heldout_unsealed", "pilot_effect_not_above_mechanistic_variation_floor"]` |
| **EvalMath `next_action`** | *"Preserve the directional pilot; stop scaling this contrast unless a new mechanism or instrument motivates a new test."* |

**Conditional protocol decisions:**
1. **Stop expanding parameter-vs-posterior allocation:** Primary mean (`-0.00006530`) is nonpositive and far below the `0.02` scientific floor. No confirmation run, scale-up, or matched-budget temporal plasticity experiment is triggered or authorized. (This is a development-only negative pilot, not a population refutation or equivalence proof.)
2. **Pooled RLS remains strongly superior** (`rls - parameter = -0.01940909`, `parameter` wins only `7/64`, 95% bootstrap `[-0.02373761, -0.01524887]`), and single-slot `pooled_dose` (`-0.01434360`, `6/64`) and static `global` KF (`-0.00462466`, `22/64`) also beat every 9-slot adaptive arm on shift. Section 6 provides a quantitative exploratory mechanistic dissection of this entire advantage before any neural-scale proposal.

---

## 2. Environment, Source Verification, Smoke Test, and Independent Replay

### Environment and BLAS Configuration (Registered CPU Campaign)
- **Host CPU / RAM:** Intel Core i5-11400H @ 2.70 GHz (6 physical cores / 12 threads, AVX-512), 23.77 GiB RAM
- **OS / Python / NumPy:** `Windows-11-10.0.26300-SP0`, Python `3.13.5 (main, Jul 23 2025, 00:30:06) [MSC v.1944 64 bit (AMD64)]`, NumPy `2.3.5`
- **BLAS / LAPACK:** `scipy-openblas 0.3.30` (`OpenBLAS 0.3.30 USE64BITINT DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=24`)
- **Thread and GPU pins:** `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""` (RTX 3050 GPU untouched during registered CPU runs and replays)
- **Windows checkout line-ending note:** System Git `core.autocrlf=true` initially expanded LF files to CRLF on worktree creation, altering file SHA-256 digests. Re-checking out `research/jesta-09/run.py` and `research/jesta-11/*` with `git -c core.autocrlf=false checkout -- ...` restored exact canonical-LF hashes matching `MANIFEST.json` to the last bit. On Windows, `Path.write_text` in unmodified `gym.py` writes CRLF newlines; both raw and canonical-LF SHA-256 digests are recorded in `replay_diff.json` and `MANIFEST.json`.

### Source Hash Verification
Every pinned input matched `research/jesta-11/MANIFEST.json` exactly prior to execution:
- `research/jesta-11/gym.py`: `aa483e10fcf4f9208797d01afcc90c8db8e9e8cf357b29fd5d8e9d1e42ea3d9f`
- `research/jesta-11/PROTOCOL.md`: `6134e9f13845bdc722d6f9975ac06cf915963b04ae402b51f2afa6fd4b03debd`
- `research/jesta-11/README.md`: `76f923e75497290214f729e5c9271b813f9a0f6d2bebf5966c1eaf3e5e94ada4`
- `research/jesta-11/SMOKE.json`: `ea15ec371396f05c112ac264731f36e821eda910368ff8983dca3e726e5be414`
- `research/jesta-09/run.py`: `7edd3629a17a935e59c8162ed7f18e7b5ef807246db25d0c8b0abbc959d0b74b`
- EvalMath `preflight.py`: `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`

### Execution Log and Independent-Process Replay Parity

| Run | Command (cwd: `research/jesta-11`, 1 BLAS/OMP thread) | Exit | Elapsed | Peak RSS | Peak Pagefile | Output LF SHA-256 |
|---|---|---:|---:|---:|---:|---|
| Smoke 1 | `python gym.py --phase smoke --out runs/dev01-smoke` | `0` | `6.031 s` | *(uv shim)* | *(uv shim)* | `ea15ec37...e5be414` (`== SMOKE.json`) |
| Smoke 2 | `python gym.py --phase smoke --out runs/dev01-smoke-replay` | `0` | `5.803 s` | `43.28 MiB` | `60.48 MiB` | `ea15ec37...e5be414` (`== SMOKE.json`) |
| **Dev01 (Run 1)** | `python gym.py --phase development --out runs/dev01 --preflight .../preflight.py` | `0` (`preflight: 2`) | **`67.572 s`** | **`125.07 MiB`** | `141.53 MiB` | `receipt.json`: `9e16cc48...6ed69340` |
| **Dev01 Replay (Run 2)** | `python gym.py --phase development --out runs/dev01-replay --preflight .../preflight.py` | `0` (`preflight: 2`) | **`75.206 s`** | **`123.65 MiB`** | `140.13 MiB` | `receipt.json`: `9e16cc48...6ed69340` |

- **All 13 named checks passed** in both smoke runs and both 64-root development runs (`scalar_information_and_blackout`, `known_parameter_zero_information`, `metric_dose_gauge`, `parameter_information_gauge`, `no_write_without_information`, `zero_direction_fails_closed`, `seed_disjoint`, `reference_frozen_parity`, `posterior_covariance_and_normalization`, `all_arm_exact_metric_dose`, `blackout_fixed_point`, `same_path_replay`, `prospective_gate_suffix_causality`).
- **Independent-process replay discrepancies:** **0 numerical discrepancies** across all `8,547,457` bytes of `receipt.json`, `pilot.json` (`247f4b3a...`), `preflight.json` (`16717980...`), and `status.json` (`3b28af7f...`). Both raw and canonical-LF hashes are 100% byte-identical between Run 1 and Run 2 (full report in `replay_diff.json`).
- **Verification scope:** Local CPU smoke (`2/2` pass), local CPU 64-root development (`2/2` byte-identical pass), EvalMath strict preflight (`exit 2`, `BLOCKED`), local engineering acceleration & RTX 3050 GPU parity suite (pass, Section 7). **Not run:** hosted CI, confirmation cohort, neural/SSM training, GPU scaling campaign.

---

## 3. Complete 11-Arm Outcomes (64 Independent Roots)

Metrics averaged across all `64` independent roots (`288` post-warmup steps per root/condition/arm; full per-root rows in `root_metrics.csv` and lossless `receipt.json.xz`). Lower is better for all five metrics.

### Shifted Development Worlds (`26184000..26184063`, 28.54% visible, sensor noise SD `0.16`)

| Arm | Shifted Early Bounded | Shifted All Bounded | Shifted Early Raw MSE | Shifted All Raw MSE | Shifted Blackout Raw MSE |
|---|---:|---:|---:|---:|---:|
| `oracle_mode` *(privileged)* | `0.101801` | `0.104349` | `0.006028` | `0.006187` | `0.006356` |
| **`rls` (pooled posterior RLS)** | **`0.762582`** | **`0.765227`** | **`0.363032`** | **`0.363414`** | **`0.414603`** |
| `pooled_dose` (1-slot, dose `0.02`) | `0.767647` | `0.772452` | `0.378111` | `0.386438` | `0.441471` |
| `global` (static 1-slot KF) | `0.777366` | `0.782233` | `0.397970` | `0.408514` | `0.467541` |
| `state_kl` (9-slot, dose `0.02`) | `0.781891` | `0.784602` | `0.415832` | `0.418572` | `0.478117` |
| `posterior` (9-slot, dose `0.02`) | `0.781925` | `0.784635` | `0.415970` | `0.418696` | `0.478257` |
| **`parameter` (9-slot, dose `0.02`)** | **`0.781991`** | **`0.784934`** | **`0.416199`** | **`0.419135`** | **`0.478677`** |
| `random0` (9-slot, dose `0.02`) | `0.784096` | `0.787173` | `0.420905` | `0.424298` | `0.484635` |
| `roundrobin` (9-slot, dose `0.02`) | `0.784186` | `0.787214` | `0.421010` | `0.424064` | `0.484392` |
| `random1` (9-slot, dose `0.02`) | `0.784206` | `0.787203` | `0.420985` | `0.424155` | `0.484449` |
| `frozen_bank` (static 9-slot IMM) | `0.785613` | `0.788643` | `0.424612` | `0.428245` | `0.489294` |

### Nominal Development Worlds (`26183000..26183063`, 54.87% visible, sensor noise SD `0.08`)

| Arm | Nominal Early Bounded | Nominal All Bounded | Nominal Early Raw MSE | Nominal All Raw MSE | Nominal Blackout Raw MSE |
|---|---:|---:|---:|---:|---:|
| `oracle_mode` *(privileged)* | `0.088575` | `0.088112` | `0.005118` | `0.005093` | `0.005844` |
| **`rls` (pooled posterior RLS)** | **`0.700045`** | **`0.695891`** | **`0.277494`** | **`0.275482`** | **`0.375586`** |
| `pooled_dose` (1-slot, dose `0.02`) | `0.709100` | `0.709511` | `0.300067` | `0.308340` | `0.420933` |
| **`parameter` (9-slot, dose `0.02`)** | **`0.721650`** | **`0.718308`** | **`0.328290`** | **`0.328413`** | **`0.445765`** |
| `state_kl` (9-slot, dose `0.02`) | `0.721956` | `0.718336` | `0.329295` | `0.328783` | `0.446148` |
| `posterior` (9-slot, dose `0.02`) | `0.722087` | `0.718395` | `0.329654` | `0.329000` | `0.446463` |
| `global` (static 1-slot KF) | `0.722592` | `0.725407` | `0.327107` | `0.335950` | `0.459301` |
| `random0` (9-slot, dose `0.02`) | `0.726837` | `0.724455` | `0.338393` | `0.338355` | `0.459329` |
| `roundrobin` (9-slot, dose `0.02`) | `0.727044` | `0.724693` | `0.338737` | `0.338710` | `0.459907` |
| `random1` (9-slot, dose `0.02`) | `0.727120` | `0.724638` | `0.338798` | `0.338621` | `0.459813` |
| `frozen_bank` (static 9-slot IMM) | `0.729349` | `0.727361` | `0.344184` | `0.344418` | `0.467731` |

---

## 4. All Ten Registered Contrasts

Every contrast is `comparator - parameter` on shifted early-return bounded state MSE (except `nominal_posterior`, which is nominal early-return bounded state MSE). Positive means `parameter` has lower loss. Root bootstrap CIs (`2,000` resamples, seed `26185000`) and exact two-sided / Holm-adjusted root sign-test p-values are **descriptive development diagnostics only**; the binding gate is the strict EvalMath preflight (`BLOCKED`, exit `2`).

| Registered Contrast | Mean (`comp - param`) | Wins / Losses | 95% Root Bootstrap (Descriptive) | Exact 2-Sided Sign p (Desc.) | Holm-Adj Sign p (Desc.) |
|---|---:|---:|---|---:|---:|
| **`posterior` (PRIMARY)** | **`-0.00006530`** | `28 / 36` | `[-0.00026303, +0.00013636]` | `0.3817` | `0.5209` |
| `state_kl` | `-0.00009999` | `27 / 37` | `[-0.00030601, +0.00010154]` | `0.2604` | `0.5209` |
| `roundrobin` | `+0.00219489` | `53 / 11` | `[+0.00141182, +0.00304501]` | `1.01e-07` | `5.03e-07` |
| `random_mean` | `+0.00216042` | `54 / 10` | `[+0.00132554, +0.00295145]` | `2.00e-08` | `1.20e-07` |
| `frozen_bank` | `+0.00362188` | `62 / 2` | `[+0.00264283, +0.00457109]` | `2.26e-16` | `2.03e-15` |
| `global` | `-0.00462466` | `22 / 42` | `[-0.00773609, -0.00163501]` | `0.0169` | `0.0506` |
| `pooled_dose` | `-0.01434360` | `6 / 58` | `[-0.01787843, -0.01099813]` | `9.03e-12` | `7.22e-11` |
| **`rls`** | **`-0.01940909`** | `7 / 57` | `[-0.02373761, -0.01524887]` | `7.64e-11` | `5.35e-10` |
| `oracle_mode` *(privileged)* | `-0.68018924` | `0 / 64` | `[-0.68902842, -0.67113697]` | `1.08e-19` | `1.08e-18` |
| `nominal_posterior` | `+0.00043668` | `45 / 19` | `[+0.00006541, +0.00076959]` | `0.00156` | `0.00625` |

---

## 5. Comprehensive Telemetry Audits (`audit_telemetry.json`)

### 5.1 Parameter Covariance Audit (`Lambda`, `28 x 28` x 9 slots x 64 roots x 384 steps)
- **Strict PSD maintained everywhere:** Initial `min_eig = 0.01693467` (`max_eig = 0.20958068`, mean initial trace `2.153548`). Over all `384` steps, global `min_eig = 0.00178141` (shift) and `0.00099077` (nominal) — attained at `t = 383`, confirming Loewner-monotone covariance contraction (`Lambda_{t+1} <= Lambda_t`).
- **Exact blackout invariance:** `max |Lambda_{t+1} - Lambda_t|` on blackout steps is identically **`0.0`** across all `17,561` shift and `11,091` nominal blackout root-steps.
- **Uniform proxy contraction across slots:** By `t = 383`, covariance trace contracts to median `23.81%` of initial trace on shift (mean half-logdet reduction `22.77` nats) and `12.20%` on nominal (`31.94` nats). Because the frozen reference assimilates every visible observation into **all 9 component covariances unweighted by responsibility or write history**, cross-slot covariance differentiation remains very small: within-root final trace CV has mean `0.0685` (median max/min ratio `1.213x`; `slot0 / bank` final trace ratio `1.074` shift, `1.055` nominal).
- **Proxy approximations & resource cost:** The score uses plug-in belief means `f = [mu_j; u_t]` (neglecting feature covariance), a frozen unadapted bank, and unweighted all-slot covariance assimilation (not the exact switching-model parameter posterior). All 9-slot adaptive arms pay 18 total branches/step (`9` frozen reference + `9` adaptive) plus `28 x 28` covariance updates, versus `1` branch/step for `global`, `rls`, and `pooled_dose` (no equal-FLOP claim).

### 5.2 Prospective Parameter Information Scores (`I_{r,t,j}`)
- **Visibility separation:** On shift (`7,015` visible / `17,561` blackout root-steps; `28.54%` visible; `5,260` post-warmup visible; `1,743` early-return visible) and nominal (`13,485` visible / `11,091` blackout; `54.87%` visible), blackout scores are identically **`0.0`**.
- **Quantiles on visible shift steps (`63,135` root-step-slot entries):** `min = 0.00408`, `p05 = 0.04335`, `p25 = 0.09551`, `median = 0.15986`, `mean = 0.20775`, `p75 = 0.27175`, `p95 = 0.53693`, `max = 1.75025` nats. (Nominal visible: `median = 0.10149`, `mean = 0.15160` nats.)
- **Monotonic temporal decay (shift quartiles):** Mean `I` falls steadily as `Lambda` contracts: `t=0..95`: `0.3552`, `t=96..191`: `0.2097`, `t=192..287`: `0.1497`, `t=288..383`: `0.1160`. Early-return vs steady post-warmup means are nearly identical (`0.1562` vs `0.1597`).
- **Why `I` barely overrides the prior `pr`:** Within-step cross-slot dispersion of `I` is modest (shift `max/min` median **`1.54x`**, CV median `0.142`), whereas within-step prior probability dispersion `pr` is an order of magnitude larger (`max/min` median **`16.13x`**, mean `24.98x`, CV median `1.013`).
- **Sensor conditioning & relationship to subsequent error (shift, post-warmup visible):**
  - Correlation of step-mean `I` with sensor noise trace (`r = -0.0094`) and sensor matrix condition number (`r = -0.0392`) is negligible.
  - Chosen-slot `I` correlates **positively** with current MSE (`Pearson +0.2548`, `Spearman +0.2814`), next-1-step MSE (`+0.1819` / `+0.1777`), and next-8-step MSE (`+0.1087` / `+0.1092`), because large predicted feature norm `||f||` elevates both `H Lambda H^T` and prediction error.
  - Higher chosen `I` correlates **negatively** with next-8-step gain over `frozen_bank` (`Pearson -0.0798`, `Spearman -0.0917`): across chosen-`I` quartiles Q1..Q4, next-8-step MSE rises from `0.3880 -> 0.4543` while gain over `frozen_bank` falls from `+0.01028 -> +0.00741` (confounded with monotonic time decay of `Lambda` while adapted operators improve over time).

### 5.3 Component Selection Entropy, Concentration, and Schedule Agreement (Shift)

| Schedule | Overall Entropy `H` (max `3.170` bits) | Effective Slots (`2^H`) | Slot-0 (`W`) Share | Consec. Switch Rate | Per-Root Median `H` |
|---|---:|---:|---:|---:|---:|
| `parameter` (`argmax pr*I`) | `2.5641` | `5.91 / 9` | `46.96%` | `28.95%` | `2.0524` |
| `posterior` (`argmax pi`) | `2.4937` | `5.63 / 9` | `49.44%` | `24.28%` | `1.9666` |
| `state_kl` (`argmax pi*KL`) | `2.4607` | `5.50 / 9` | `50.56%` | `20.63%` | `1.8979` |
| `prior_only` *(exploratory `argmax pr`)* | `2.4558` | `5.49 / 9` | `50.69%` | `23.88%` | `1.9076` |
| `info_only` *(exploratory `argmax I`)* | `3.1153` | `8.67 / 9` | **`4.72%`** | `82.98%` | `2.9071` |
| `roundrobin` | `3.1696` | `9.00 / 9` | `11.48%` | `100.00%` | `3.1692` |
| `random0` / `random1` | `3.1697` / `3.1686` | `9.00` / `8.99` | `10.88%` / `11.00%` | `88.74%` / `89.04%` | `3.1177` / `3.1100` |

- **Pairwise visible-step slot agreement (shift / nominal):** `parameter` agrees with `prior_only` on **`89.61%`** (`93.95%` nominal), with `posterior` on **`72.02%`** (`80.92%` nominal), with `state_kl` on `75.65%`, and with pure `info_only` on only `14.71%`. Meanwhile `prior_only` agrees with `posterior` on `75.92%`, and `posterior` agrees with `state_kl` on `94.88%`.
- Crucially, pure `info_only` selects slot 0 (`global W`) only **`4.72%`** of the time — multiplying `pr` by `I` systematically shifts writes *away* from the best-initialized global operator `W` (`50.69% -> 46.96%`) onto noisier bank slots and increases switching (`23.88% -> 28.95%`).

### 5.4 Actual Update Displacement, Amplification Audit, Blackout Fixed Points, and Stability
- **Zero small-direction amplification; universal ~10x shrinkage instead:** Contrary to the protocol risk that fixed-norm normalization (`0.02 * D / ||D||_(G,Q)`) might amplify weak noisy directions, **`0.000%`** of all visible writes across EVERY matched arm in BOTH shift and nominal had `||D||_(G,Q) < 0.02`. On shift, raw unnormalized `||D||_(G,Q)` for `parameter` had median **`0.20642`** (`p95 = 0.50884`), so normalization **shrunk** every update by a median factor of **`0.10x`** (`max = 0.6x`).
- **Delivered dose & cumulative displacement (shift):** Every matched arm delivered exact `0.02` per visible step (`max |err| < 1e-10`), `0.0` in blackout, for mean cumulative metric norm **`2.192`** per root (mean cumulative Frobenius displacement `1.360`–`1.371`; nominal cumulative metric norm `4.214`).
- **Contrast with `rls` displacement:** On shift, `rls` took visible metric steps with **median `0.04187`**, **mean `0.05691`**, `p95 = 0.15314`, `max = 0.5254`, PLUS blackout steps of mean `0.00152` (from `0.98` forgetting + blackout moment updates), yielding mean cumulative metric norm **`6.655`** (`6.238` visible + `0.417` blackout; **`3.04x`** larger than matched-dose arms!) and cumulative Frobenius displacement **`4.129`** (`3.0x` larger). On nominal, `rls` cumulative metric norm was `12.062` vs `4.214` (`2.86x`).
- **Blackout fixed points & recurrent stability:** All 11 arms remained strictly stable across all `64 * 384` root-steps in both conditions:
  - `max |Y - M F|` on blackout steps: `<= 7.11e-15` across every learner arm.
  - `max |sum(pi) - 1| < 1e-12`, `min_state_eigenvalue >= 2.755e-3`.
  - `max_model_metric_norm <= 4.414` (ceiling `50.0`).
  - Transition spectral radius `max rho(A) <= 0.9292` (all 9-slot arms), `0.8109` (`rls`), `0.7572` (`global`, `pooled_dose`), `0.9368` (`oracle_mode`); **`0.000%`** of slot-steps reached `rho(A) >= 1.0`.

---

## 6. Exploratory Post-Hoc Mechanistic Dissection: Why Pooled RLS Dominates (`audit_rls_mechanism.json`)

> **Evidence boundary:** All ablations below are **post-hoc exploratory diagnostics** executed on the already-scored 64 development roots to answer the protocol directive (*"If pooled RLS remains superior, investigate the mechanism responsible for its advantage before proposing neural scaling"*). They do not alter the registered JESTA-11 verdict and authorize no new compute or confirmation.

### 6.1 Decomposing the Primary Contrast (`posterior - parameter = -0.000065` shift, `+0.000437` nominal)
Adding three exploratory 9-slot matched-dose schedules (`prior_only = argmax pr`, `post_info = argmax pi*I`, `info_only = argmax I`) isolates the exact effect of `I` vs prior/posterior timing:

| 9-Slot Schedule (dose `0.02`) | Shift Early Bounded | Shift Gain vs `parameter` | Nominal Early Bounded | Nominal Gain vs `parameter` |
|---|---:|---:|---:|---:|
| **`prior_only` (`argmax pr`)** | **`0.781796`** | **`+0.000195`** (`36/64`) | **`0.721626`** | **`+0.000024`** (`29/64`) |
| `state_kl` (`argmax pi*KL`) | `0.781891` | `+0.000100` (`37/64`) | `0.721956` | `-0.000306` (`25/64`) |
| `posterior` (`argmax pi`) | `0.781925` | `+0.000065` (`36/64`) | `0.722087` | `-0.000437` (`19/64`) |
| `parameter` (`argmax pr*I`) | `0.781991` | `0.000000` | `0.721650` | `0.000000` |
| `post_info` (`argmax pi*I`) | `0.782079` | `-0.000088` (`30/64`) | `0.722118` | `-0.000468` (`23/64`) |
| `info_only` (`argmax I`) | `0.784505` | `-0.002514` (`13/64`) | `0.727608` | `-0.005957` (`7/64`) |

**Finding 1:** Multiplying by prospective parameter information `I` **slightly hurts in both conditions** (`prior_only` beats `parameter` and `posterior` beats `post_info` in both shift and nominal; pure `info_only` is worse than uniform random slot selection in both conditions). The tiny `+0.000437` nominal edge of `parameter` over `posterior` came entirely from using the pre-observation prior `pr` rather than `I`.

### 6.2 Why Every 9-Slot Bank Arm Loses to Single-Slot (`pooled_dose` beats `parameter` by `+0.014344`, `73.9%` of the RLS gap)
Auditing initial operators against ground-truth dev-world modes (`256` modes = `64 * 4`) reveals a structural initialization handicap in the JESTA-09/11 generator:
- Each development world samples 4 **fresh independent modes** around the root template `(a, b)`. Global `W` (fit across all 4 fit worlds, 1,536 steps) estimates the Bayes-optimal prior mean, whereas the 8 bank operators are short-episode regressions (`12..36` steps) from fit world 0 (`mean ||bank - W||_F = 0.931` of orthogonal mismatch noise).
- **`W` is closer to the true dev mode than the mean bank slot on `100.0%` (`256/256`) of dev modes** (`||W - W_true||_F = 1.404` vs bank mean `1.686`), and closer than **the best of all 8 bank slots** on **`64.5%` (shift) / `66.8%` (nominal)** of dev modes (`1.404` vs best-of-8 `1.447`).
- **Controlled 9-slot ablations (shift early bounded):**
  - `bank9_initW_parameter_002` (initialize all 9 slots at `W`): `0.775385` (**`+0.006606`** over `parameter`) — eliminates fit-world-0 mismatch.
  - `bank9_haz0_parameter_002` (disable `HAZ = 1/24` IMM prior mixing back onto the 85%-weighted bank): `0.775207` (**`+0.006784`**).
  - Remaining `+0.0077` gap (`0.775385 -> 0.767647` for `pooled_dose`) comes from **write fragmentation and IMM mixture dilution**: `pooled_dose` directs 100% of every `0.02` write into the sole predictor, whereas the 9-slot bank spreads writes across ~5.9 effective slots whose updates are diluted by `pi_j < 1` and `HAZ = 1/24`.
  - Even giving all 9 slots full per-slot responsibility-weighted RLS (`bank9_per_slot_rls_full`: `0.779076`; `bank9_initW_per_slot_rls_full`: `0.773167`) still trails 1-slot `pooled_dose` (`0.767647`) and 1-slot `rls` (`0.762582`).

### 6.3 Single-Slot RLS Mechanism Ladder (`pooled_dose 0.767647 -> rls 0.762582`)

| Exploratory 1-Slot Variant | Shift Early Bounded | Shift All Raw MSE | Nominal Early Bounded | Shift Op Err `||M - W_true||_F` | Shift Vis Step Metric | Shift Cum Metric |
|---|---:|---:|---:|---:|---:|---:|
| `M0_global` (static `W`) | `0.777366` | `0.408514` | `0.722592` | `1.3979` | `0.0000` | `0.00` |
| `M1_pooled_dose_002` (registered) | `0.767647` | `0.386438` | `0.709100` | `1.3596` | `0.0200` | `2.19` |
| `M1b_pooled_dose_005` (dose `0.05`) | `0.762313` | `0.373201` | `0.705410` | `1.3445` | `0.0500` | `5.48` |
| `M2_pooled_unnorm_vis` (raw 1-step `D`) | `0.776432` | `0.382580` | `0.722367` | `1.4178` | `0.2348` | `25.74` |
| **`M3_rls_dir_norm_002_vis` (RLS dir, exact `0.02` vis-only)** | **`0.760535`** | **`0.366676`** | **`0.699267`** | **`1.3263`** | **`0.0200`** | **`2.19`** |
| **`M4_rls_vis_only` (RLS on visible steps only)** | **`0.759608`** | **`0.356525`** | **`0.697424`** | **`1.3151`** | `0.0814` | `8.92` |
| `M5_rls_vis_plus_blackout_decay` | `0.763562` | `0.355812` | `0.700765` | `1.3092` | `0.1207` | `14.60` |
| `M6_rls_full_no_prior_anchor` (`0.1 G` instead of `6 G`) | `0.771282` | `0.392894` | `0.702607` | `1.4087` | `0.0904` | `9.95` |
| `M7_rls_full` (registered `rls`) | `0.762582` | `0.363414` | `0.700045` | `1.3214` | `0.0569` | `6.66` |

**Exact mechanistic diagnosis of RLS's `-0.019409` advantage over `parameter`:**
1. **Single-slot concentration + unbiased prior `W` (`+0.014344`, `73.9%`):** Eliminates the mismatched fit-world-0 bank (`+0.0066`) and 9-slot write fragmentation/IMM dilution (`+0.0077`).
2. **Anchored cumulative sufficient-statistic direction vs memoryless unanchored single-step ridge direction (`+0.007112` shift / `+0.009833` nominal at IDENTICAL `0.02` dose!):** **`M3_rls_dir_norm_002_vis`** keeps the **exact `0.02` visible-only metric norm (`cum_metric = 2.19`)**, zero blackout writes, and simply replaces memoryless single-step `D` with the exponentially-weighted cumulative RLS direction anchored at `6 W G`. It **beats full `rls` in both shift (`0.760535` vs `0.762582`) and nominal (`0.699267` vs `0.700045`) at one-third the cumulative metric displacement**. Removing the prior anchor (`M6`) costs `-0.008701` on shift (`all_raw +0.0295`).
3. **Adaptive step magnitude vs blackout decay penalty:** Single-step `0.02` is under-dosed (`0.05` improves `pooled_dose` to `0.7623`), while unnormalized single-step `D` (`0.235`) overshoots catastrophically (`0.7764`). Full `rls` achieves adaptive step sizing (`mean 0.0569`), though its blackout moment updates (`ff = 0.98*ff + a` on blackouts) actually **degrade** `rls_full` by `-0.002973` shift / `-0.002621` nominal relative to visible-only RLS (`M4: 0.759608`).

**Scientific recommendation before any future neural-scale or multi-slot proposal:** Multi-slot banks cannot outperform a single anchored cumulative-statistic learner when (a) bank slots are initialized from out-of-world episodes worse than `W`, (b) modes do not carry shared cross-world structure or persistent slot consolidation, and (c) updates discard cumulative sufficient statistics and prior anchoring. Any future multi-slot or neural-memory gym should first establish a regime with genuinely recurring cross-episode/multi-modal dynamics where a multi-slot **anchored cumulative-statistic** baseline actually beats single-slot visible-only RLS (`M4`), before testing allocation policies on top.

---

## 7. Engineering Acceleration, Parallelization, and RTX 3050 GPU FP64 Parity Study (`accel_benchmark_summary.json`)

> **Evidence boundary:** Separate engineering study requested to explore CPU parallelization and RTX 3050 GPU utilization while verifying strict CPU/GPU parity (`WORKER_PROMPT.md`). Does **not** modify pinned `gym.py` or replace the registered single-process CPU receipt (`dev01`).

### Bottleneck Profile of Unmodified `gym.py` (`67.57s` single-process CPU)
- **`reference()` (3 calls: nominal, shift, suffix-causality):** `~43.5s` (`64%` of total) — dominated by `parameter_step` (`50.7%`: two full `28 x 28 x 28` Joseph GEMMs run even on blackout roots) and per-step `np.linalg.eigvalsh(lam)` (`40.1%`).
- **9-slot `learner()` (16 trajectories total):** `~25.5s` (`33%`), 100% embarrassingly parallel across arms.
- **Dataset (`384` worlds):** `2.84s` (`4%`).

### Key Algorithmic and GPU Findings
1. **Active-root blackout masking + rank-2 symmetric Joseph identity:** Skipping blackout roots in `parameter_step` (71.5% of shift, 45.1% of nominal) and rewriting `(I - K H) Lam (I - H^T K^T) + K N K^T` as `Lam - K(H Lam) - (H Lam)^T K^T + (K S) K^T` reduces `28 x 28` GEMMs by ~9x while maintaining Joseph quadratic stability.
2. **Loewner-monotone PSD certification:** Because Joseph covariance updates satisfy `Lam_{t+1} <= Lam_t` in Loewner order, verifying `lambda_min(Lam_T) > 0` at `t = T` proves strict PSD for all `t = 0..T` and avoids the **cuSOLVER `eigvalsh` GPU trap** (per-step batched `28 x 28` `eigvalsh` on RTX 3050 took `61.15s` alone, making naive GPU slower than 1 CPU core!).
3. **Pure-tensor unrolled Cholesky for CUDA Graphs:** PyTorch's batched `torch.cholesky_solve` calls MAGMA (`magma_dpotrs_batched`), which fails CUDA Graph capture (`CUDA error 900`). Replacing `4 x 4` and `7 x 7` solves with unrolled pure-tensor Cholesky achieved `3.33e-16` accuracy vs `torch.linalg.solve`, `100%` CUDA-Graph capturability, and **`0.330s`** for 384 graph replays of `(9, 64, 9, 7, 7)` FP64 solves!
4. **Hardware balance (Intel i5-11400H AVX-512 vs RTX 3050 Laptop CC 8.6):** Because RTX 3050 Laptop has 1:64 throttled FP64 throughput (~140 GFLOP/s FP64), 6 AVX-512 CPU cores outperform the GPU on sparse blackout-masked `28 x 28` references (`2.92s–3.66s` vs `4.76s–7.59s`). Splitting Phase 2 arms concurrently across 6 CPU cores + CUDA-Graphed RTX 3050 GPU beats **both** pure CPU and pure GPU on back-to-back runs (`12.47s` vs `15.98s` CPU-only and `17.77s` GPU-only).

### Full Benchmark and CPU/GPU Parity Matrix (64 Roots, All 11 Arms + Replay & Causality Checks)

| Configuration | Elapsed | Speedup | Peak VRAM | Slot Mismatches (`/7,015`) | `pilot` / `preflight` Exact | Max `|Score|` Diff | Max `|7,040 Metrics|` Diff | Max `|Contrast|` Diff |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Baseline CPU 1-thread (`gym.py`, registered) | `67.57 s` | `1.00x` | `0 MiB` | `0` (ref) | `True` / `True` | `0.0` | `0.0` | `0.0` |
| `cpu_mp6_exact` (6 cores, unmodified math) | `38.59 s` | `1.75x` | `0 MiB` | **`0`** | `True` / `True` | **`0.0`** *(exact SHA-256)* | **`0.0`** | **`0.0`** |
| `cpu_mp6_fast_rank2` (6 cores, Win Py3.13) | `23.15 s` | `2.92x` | `0 MiB` | **`0`** | `True` / `True` | `8.88e-15` | `0.0` | `0.0` |
| `cpu6_sharded_fast` (6 cores, WSL Linux) | `12.44–15.98 s` | `4.23–5.43x` | `0 MiB` | **`0`** | `True` / `True` | `9.99e-15` | `1.55e-15` | `1.11e-16` |
| `gpu_fp64_exact_eigvalsh` (RTX 3050, naive) | `74.20 s` | `0.91x` | `113.4 MiB` | **`0`** | `True` / `True` | `1.60e-14` | `1.55e-15` | `3.47e-17` |
| `gpu_fp64_final_eigvalsh` (RTX 3050, eager) | `17.77 s` | `3.80x` | `114.0 MiB` | **`0`** | `True` / `True` | `1.60e-14` | `1.55e-15` | `3.47e-17` |
| `gpu_fp64_cholesky_hybrid` (RTX 3050, per-step Chol) | `19.08 s` | `3.54x` | `104.0 MiB` | **`0`** | `True` / `True` | `1.60e-14` | `1.55e-15` | `3.47e-17` |
| `gpu_cudagraph_fp64_plus_cpu6` (CUDA Graph) | `18.15 s` | `3.72x` | `138.1 MiB` | **`0`** | `True` / `True` | `1.20e-14` | `1.55e-15` | `2.26e-17` |
| `heterogeneous_cpu6_plus_gpu` (eager split) | `14.93 s` | `4.53x` | `56.7 MiB` | **`0`** | `True` / `True` | `7.99e-15` | `1.55e-15` | `3.47e-17` |
| **`optimal_cpu6_ref_plus_hetero_cudagraph_arms`** | **`12.40–12.47 s`** | **`5.42–5.45x`** | **`51.4–65.8 MiB`** | **`0`** | **`True` / `True`** | **`9.99e-15`** | **`1.55e-15`** | **`2.08e-17`** |

- **Synthetic GPU batch scaling probe (random tensors only, zero JESTA seeds touched):** `N = 64 -> 512` roots scaled linearly at `8.72 -> 9.40 ms/root` for the 3-condition `28 x 28` reference kernel (`62.2 MiB -> 454.6 MiB` peak VRAM at `N = 512`).

---

## 8. Replay Commands and Bundle Inventory

To reproduce the registered CPU campaign and verify every committed hash from `research/jesta-11/`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python gym.py --phase smoke --out runs/verify-smoke
python gym.py --phase development --out runs/verify-dev01 --preflight /path/to/pinned/preflight.py
python -c "import hashlib, lzma; print(hashlib.sha256(lzma.decompress(open('dev01/receipt.json.xz','rb').read())).hexdigest())"
python dev01/audit_telemetry.py
python dev01/audit_rls_mechanism.py
```

All file SHA-256 digests are locked in `dev01/MANIFEST.json`. Remaining blockers before any further compute or confirmation: (1) observed primary effect is nonpositive (`NO_POSITIVE_PILOT_SIGNAL`), (2) no sealed confirmation cohort exists (`heldout_unsealed`), and (3) any future architecture or neural-scale proposal requires first closing the structural multi-slot vs single-slot visible-only RLS gap identified in Section 6 and obtaining separate explicit authorization.
