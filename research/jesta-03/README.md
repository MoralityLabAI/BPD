# JESTA-03: learned marginal utility gate and native architecture smoke

2026-12-14. Authorized destination MoralityLabAI/BPD branch research/jesta-03, stacked on research/jesta-02. CPU only, no spend, no pretrained checkpoints, no protected cohorts, no GPU. Protocol frozen at 578c2ccf6df3c52a2a554f7f068e2772c5605ab7. Shadow receipt at 74ce4ffa588190df3d89cb74a1f64a228bf1ecce; native source at 54d3d6d93916893904243eaaff0e8a2daec6ecc1. Results are development-exposed, conditional on one fitted utility controller and fixed synthetic family. No held-out confirmation registered.

## 1. Marginal utility routing

A full-head correction d, base error e and gain g yield exact squared-error reduction (2g e^T d - g^2 ||d||^2)/latent_dimension. Use the realized bounded loss difference as a post-observation supervisory label. Before the target arrives, a ridge utility predictor consumes current input/latent norms, past error, time since cue and optional 8-entry cache sketch. Calibrate thresholds using independent fit and calibration roots. For remaining quota k at block position t, approximate the value-to-go by a DP assuming independent score draws from empirical offset-conditioned distributions:

    V(t,k) = E_s max(V(t+1,k), s + V(t+1,k-1))
    route iff s >= V(t+1,k)-V(t+1,k-1)

Boundary cases force exactly k remaining calls when k equals remaining steps; stop when k=0. Under independent scores and the assumed distributions this is an exact finite-budget decision recursion. Here it is only an approximation to the serially correlated environment. No lookahead at actual future scores; oracle explicitly separate. Fit 32 independent roots, threshold calibration 16 independent roots, fresh development 64 independent roots, all disjoint seeds. Independent unit is environment plus nominal fit conditional on frozen shared controller. 384 predictions per root per arm, 24,576 per arm, 294,912 total across 12 arms. 43,008 shadow utility identity checks across all 112 roots. All outcomes retained.

| Arm | Bounded loss | Latent MSE | Full attention calls/root |
|---|---:|---:|---:|
| ttt | 0.210845 | 0.020636 | 0 |
| always | 0.191114 | 0.017525 | 384 |
| random0 | 0.205887 | 0.019873 | 96 |
| random1 | 0.205858 | 0.019849 | 96 |
| periodic | 0.205850 | 0.019827 | 96 |
| periodic1 | 0.206035 | 0.019911 | 96 |
| surprise | 0.206790 | 0.020073 | 96 |
| cheap | 0.205235 | 0.019804 | 96 |
| sketch | 0.204899 | 0.019734 | 96 |
| magnitude | 0.206123 | 0.020007 | 96 |
| shuffled | 0.205696 | 0.019740 | 96 |
| oracle | 0.196221 | 0.018672 | 96 |

| Contrast (first minus second loss) | Mean | Wins/losses | Descriptive root bootstrap 95% |
|---|---:|---:|---:|
| primary_periodic_vs_sketch | 0.000951 | 49/15 | [0.000672, 0.001223] |
| random_vs_sketch | 0.000973 | 52/12 | [0.000720, 0.001233] |
| surprise_vs_sketch | 0.001891 | 62/2 | [0.001648, 0.002143] |
| cheap_vs_sketch | 0.000335 | 46/18 | [0.000154, 0.000517] |
| magnitude_vs_sketch | 0.001224 | 58/6 | [0.000987, 0.001468] |
| shuffled_vs_sketch | 0.000797 | 49/15 | [0.000521, 0.001057] |
| ttt_vs_sketch | 0.005945 | 64/0 | [0.005637, 0.006274] |
| sketch_vs_oracle | 0.008679 | 64/0 | [0.008282, 0.009074] |
| always_vs_sketch | -0.013785 | 0/64 | [-0.014530, -0.012974] |

Primary periodic-vs-sketch gain +0.00095113, 49/64 positive roots; mean is below both calibrated sham .0038170167 and scientific .02 floor. Nine comparisons (one primary, eight exploratory secondary), descriptive unadjusted root bootstrap, all exposed. Sketch wins over prior-surprise in 62/64 and over random average in 52/64. Cheap controller's bounded-loss gain vs periodic is 0.00061570. The label-shuffled control is competitive, an additional reason to withhold strong learning claims. Sketch adds 3,072 cache key visits/root to the 6,144 full-head visits in the quota arm, +50%; ridge and DP computations further increase cost. Strong baselines can skip that work. Exact full-head call quotas are matched; actual FLOPs and latency are not. All outputs arise from the same state trajectory, independent of routing; full attention computed offline in shadow to score all outcomes. No observed compute-speed claim. Fit seed variation unmeasured. A cheap controller does not execute full retrieval for a gate, although this harness computes all corrections for evaluation.

## 2. A structural headroom diagnostic

For the fixed base trajectory and full-head correction at every step, a clairvoyant oracle selects the eight greatest realized bounded-loss gains per 32-step block. Since fast-state and future cache do not depend on route, its result is the exact finite-stream upper bound for *every* policy with this head, gain and quota. The oracle uses unknown targets and future steps; never deploy it. Mean periodic-minus-oracle loss is 0.00962988, below the registered .02 minimum even with perfect foresight. Mean TTT-only minus oracle is 0.01462424. This is an exposed finite-stream ceiling, not a bound on new generators or heads. We should stop scaling routing on this task family/contract at the current effect target. Even a better policy cannot pass on the measured streams. Meaningful new contrast requires task/sidecar redesign, changed budget, or a separately justified scientific objective before seeing new data; do not lower the present floor after observing this result.

## 3. Native PyTorch engineering witness

`native.py` has a trainable online encoder, frozen EMA target encoder, input-selective diagonal SSM recurrence, rank-limited mutable linear adapter with normalized/clipped update, bounded per-stream cache, learned shared Q/K multihead cross-attention with current residual factorization and a nonlinear correction FFN. The same latent space serves forecasts, historical values, and a multihorizon head. Utility predicts detached post-observation bounded gain from cheap causal context (no cache sketch in native prototype). The utility is evaluated before calling the attention correction. Cached historical features, keys, nominal residuals and mutable fast state are detached; slow/EMA weights are frozen within each rollout, reset runtime state between outer optimizer steps. This is first-order TTT rather than differentiating through update dynamics. Multi-horizon heads consume current action only (future action plans not yet modeled). Runtime quota demonstration uses a single nonempty-cache stream; empty-cache calls are skipped. Large model shape test uses one cached observation, not a sustained 64-entry deployment. No complete language transformer or latent planning/search is implemented, and no optimized SSM scan kernel. Cache versioning across model updates, persistent-state serialization, vectorized routing, actual cost accounting, and trainable latent sufficiency remain unresolved.

CPU PyTorch 2.10.0+cpu, Python 3.13.5 on Linux x86_64, one thread, deterministic algorithms. Small configuration 17,577 trainable / 21,145 total parameters; large random-init shape smoke 8,729,153 trainable / 10,739,009 total including EMA target. Eight AdamW steps on random IID synthetic sequences, no model-performance evaluation; combined training loss 1.21737468 -> 0.53973877. Online latent std .056228 -> .075335, far below chosen .5 regularizer target; collapse avoidance unverified. These optimization numbers do not establish useful world-model learning. Five named runtime checks pass, finite gradient for each trainable parameter, target gradients absent, every update bound and audited attention identity pass. Small smoke repeated in a new Python process, stdout bytes identical. Actual source Git blob af2eaede356a5d88e2606938614942368b9457ce (local file verified same blob; SHA256 d9b59bd0cd33b8611447b84fcef52dac01f6bdf997f8581ae5c670d9fc284512). Large configuration forward/observe/forward only; no large training, GPU or performance benchmark.

## 4. EvalMath and replay

Pinned original preflight script at https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py ; Git blob bc45006d675378ab963aae42dd3270939e25e150, SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602. Container DNS to raw.githubusercontent.com failed; fetched via connector and reconstructed exact local bytes, independently verified Git blob. Pilot JSON reconstructed from receipt numeric strings, exact compact Git blob f602e43dd535eb2fdea05a27405be2318f45aff9, SHA256 21eebeacaa62d37a78acb168223d3ef888b22a034f21f0ff9bbb96307906be36. Ran original `python preflight.py --pilot pilot.json --strict --report --out preflight.json`, exit 2. PILOT_EFFECT_BELOW_FLOOR, BLOCKED, no confirmation. Sham rank 64/64 (95/95 upper tolerance using random and periodic schedule variations), observed floor .0038170167; not an exact primary-null distribution. Effective floor .02. Hypothetical 128-root resolution .02036197, minimum 8 independent roots for hypothetical .05 effect, not a justification to scale weak signal. Full planner JSON retained.

Replay:
- Node 20+ `node run.mjs > replay.json`; exact full receipt equality from second independent V8 invocation of committed source (Git blob e4d5ed27cd79ef755a12281b522581552dcc1882, protocol d191f700e69e79adbe6107eb0a8be0cd87287e77, receipt 0729b7494dfcc647c9a7ccd6234fee17d37b17c9). 13 explicit checks plus all budget and update invariants. 43008 algebra checks; worst abs 1.6653345369377348e-16. Per-stream FNV-1a32 checksums for deterministic synthetic replay, not authentication. Native Node CLI/cross-engine execution not run; use numerical tolerance if needed.
- `python native.py > native_smoke.json`; repeated local CPU process, byte-identical stdout. Git blob 1242830dfb84eb745b6954fa39c743c82407bca5, SHA256 7eaf9210228c3e64ddf636bc7591f7698ed48868d74376d8d8315f0726cf7a3f.
- `node -e 'process.stdout.write(JSON.stringify(JSON.parse(require("fs").readFileSync("receipt.json")).pilot))' > pilot.json`; run pinned Python planner, strict exit 2 expected. Preflight JSON Git blob e8c86db0d96a03939f0ec982b494b797216ea50f, SHA256 4b6ce5a97b195b575aab1872bc7bf901e0a59107f05319354d1446b309f8076e.
- Hosted CI and GPU never run. No data downloads, external checkpoints or protected roots. No confirmation authorization.

## 5. JESTA-04 proposed development contract

Use recurring regime/episodic tasks in which compact fast weights interfere across modes and a bounded associative cache can restore a previously learned transition map after a delay. Generate independent worlds with variable cue visibility, distractors, recurrence lag, novel modes and mode frequency; retain oracle ceiling and include an explicit keyed-regime cache as structural baseline, equal-parameter static SSM and TTT, full attention and periodic/random gates. Start with CPU oracle headroom study on new roots before fitting gates. Predeclare a minimum meaningful contrast and physical compute cost (all key visits, projection operations, writes and update FLOPs) rather than full-query count alone. Compare sketch routing at equal total cache work, so extra sketch calls trade off with full calls. Estimate achievable oracle gain at that budget; stop if below the scientific floor.

Native engineering: train small model on causal structured sequences (not IID); measure per-coordinate variance, effective rank, inverse-dynamics/readout sufficiency, multi-step action-conditioned rollouts, retention on regime switches, and use paired same-state interventions. Build separate explicit speculative state for planning; never update persistent W from imagined transitions without real-observation supervision. Audit state resets, feature-version consistency, causality, anti-collapse and CPU replay. Only after a new headroom/effect gate and stable representations consider 8.73M model training; no compute authorization implied.
