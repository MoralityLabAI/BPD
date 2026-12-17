# JESTA-08: associative switching belief and posterior-moment memory

Development only, 2026-12-14. MoralityLabAI/BPD research/jesta-08; parent d9f19e5b027c079d7cb6cbcfcb39a453026eaa1c. Protocol and source lock e5ddcb83d492292225d521140abfc26aafc9cacd were committed before the first execution. CPU only, no protected data, external checkpoints, GPU or spend.

## Experimental contract

64 independent root-specific dynamics templates and sensor matrices, 256 disjoint training worlds, 64 nominal and 64 shifted development worlds. Four recurrent modes per world, 16 episodes of 24 steps in development; first four episodes warm the cache, then 288 scored state estimates/root/condition/arm, of which 96 early-return estimates. 405,504 scored state estimates across 11 arms and 2 conditions. First eight shifted steps have no observation. True state labels fit global transition, sensor and noise parameters and generic training bank; learned pair scorer gets training same-mode labels. All nonprivileged development filtering and writes are observation-only given these fitted priors. Mode and sensor template shift within a root is limited: mode perturbations and cue fingerprints change across worlds, but the root template and observation matrix stay fixed. Known tanh inverse preprocessing, known episode boundaries, two available channels on observed steps, shift in noise/cue/blackout. No full JEPA or neural SSM training. The learned pair scorer is regularized supervised logistic regression (18 features, 80 deterministic steps), not a deep attention model.

The bank contains a global model plus at most eight FIFO episode operators. At each episode boundary moment-match the previous mixture, reset candidate priors with .15 global mass and .85 cue-weighted mass, then keep separate Gaussian posterior mean/covariance per candidate. Within episode, only likelihood weights change. Generic bank prior is .15 global plus uniform .85/8 (clarification to protocol shorthand “uniform”); the generic bank uses 8 fitted training episode operators, even in warmup. No within-episode mode switching; this is a boundary-switch IMM specialization with moment matching at boundaries, not a general unrestricted IMM. Hard-key chooses the highest prior including global fallback; all present branches are still executed in this harness. Cue-only freezes weights. The primary correct/shuffle arms read the identical fixed writer cache from the frozen KF; shuffles permute association of keys to values, preserving matrix sets, candidate count, priors as a multiset, available observations and time schedule. Their recurrent reader trajectories can diverge, but they cannot change the shared writer. Mean-only uses the same fixed writer conditional means and drops covariance from its episode regression. Self-writing feedback updates its own memory from its posterior moments; this is a different secondary mechanism with cache/trajectory feedback. No active model parameter update inside an episode; sufficient statistics are accumulated and ridge fitted at the boundary.

## Results

All metrics below are mean across roots. Lower is better. Bounded loss = MSE/(MSE+.05) computed per state estimate, not a percentage accuracy. Primary shifted early bounded loss contrasts correct fixed moment writer against the average of two key-permutation shams.

| Observer | Nominal early MSE | Nominal all MSE | Shifted early MSE | Shifted all MSE | Shifted blackout MSE | Shifted early bounded |
|---|---:|---:|---:|---:|---:|---:|
| global | 0.327371 | 0.281406 | 0.514696 | 0.396892 | 0.506005 | 0.825395 |
| generic | 0.340621 | 0.286829 | 0.538565 | 0.409524 | 0.519172 | 0.832328 |
| moment | 0.234559 | 0.197423 | 0.448254 | 0.341180 | 0.433128 | 0.807634 |
| means | 0.235798 | 0.198358 | 0.448495 | 0.341158 | 0.433247 | 0.808886 |
| hard | 0.227566 | 0.197301 | 0.439810 | 0.341606 | 0.432305 | 0.804433 |
| cue | 0.238947 | 0.207036 | 0.448739 | 0.348202 | 0.441081 | 0.807771 |
| learned | 0.247926 | 0.202387 | 0.464995 | 0.348697 | 0.444155 | 0.812580 |
| shuffle0 | 0.307839 | 0.246784 | 0.499852 | 0.378261 | 0.482568 | 0.821408 |
| shuffle1 | 0.305643 | 0.245281 | 0.500192 | 0.378350 | 0.482418 | 0.820393 |
| feedback | 0.206434 | 0.172598 | 0.425259 | 0.322042 | 0.408352 | 0.800186 |
| oracle | 0.004958 | 0.004667 | 0.006329 | 0.006068 | 0.006442 | 0.106522 |

Fixed moment-bank association effect +.01326632 (64/64 positive), below both scientific .02 and sham .0282092443 floor; descriptive 95% root bootstrap [.011673,.014990]. Fixed-bank recall improves shifted all-state MSE by 14.04% over global KF; self-writing feedback improves by 18.86% (nominal 38.67%). Feedback is better than fixed moment on shifted early bounded loss in 63/64 roots; feedback vs global +.025209 early bounded loss is a derived descriptive contrast, not the registered primary. Feedback shams at equal recursive write budget were not run; its benefit cannot yet be attributed specifically to association or posterior-moment writing. Hard-key beats the soft likelihood bank on shifted early bounded loss in 56/64, although soft likelihood slightly improves all-state loss over cue-only. Posterior-moment writer vs mean-only is small and metric-dependent. The learned pair scorer underperforms cosine. Oracle mode-aware filter remains far ahead. All non-oracle filters share fitted global noise model; no mode-specific covariance estimation. The bank is a classical statistical mechanism, not evidence that the intended neural JEPA architecture is trained.

| Registered comparator minus moment, shifted early bounded loss | Mean | Positive roots | Descriptive 95% root bootstrap |
|---|---:|---:|---|
| primary | +0.01326632 | 64/64 | [+0.01167303, +0.01498955] |
| global | +0.01776068 | 64/64 | [+0.01610570, +0.01947017] |
| generic | +0.02469396 | 61/64 | [+0.02140591, +0.02807519] |
| means | +0.00125205 | 42/64 | [+0.00069787, +0.00181891] |
| hard | -0.00320137 | 8/64 | [-0.00393775, -0.00248364] |
| cue | +0.00013689 | 42/64 | [+0.00002366, +0.00024328] |
| learned | +0.00494563 | 63/64 | [+0.00425622, +0.00571757] |
| feedback | -0.00744835 | 1/64 | [-0.00841288, -0.00655213] |
| oracle | -0.70111211 | 0/64 | [-0.70984926, -0.69212899] |

| Cost/diagnostic (shifted, per root across full 384 steps) | Branch steps | Measurement updates | Mean posterior entropy on scored steps |
|---|---:|---:|---:|
| global | 384 | 160 | 0.000000 |
| generic | 3456 | 1440 | 1.625278 |
| moment | 2592 | 1080 | 0.692358 |
| hard | 2592 | 1080 | 0.000000 |
| cue | 2592 | 1080 | 0.856715 |
| learned | 2592 | 1080 | 1.309909 |
| shuffle0 | 2592 | 1080 | 0.793820 |
| shuffle1 | 2592 | 1080 | 0.800949 |
| feedback | 2592 | 1080 | 0.672082 |
| oracle | 384 | 160 | 0.000000 |

Branch-step count excludes prior fitting, cache writes, and the fixed global writer required by fixed-memory readers (384 additional model steps, 160 measurement updates in shift, plus separate mean-only writer if requested). Generic executes 3,456 vs 2,592 steps including warmup because its training bank is prefilled; after warmup, bank capacity and candidate count match for corresponding episode positions once full. The primary pair has identical actual branch counts at every step. The harness computes branch smoothing and own episode fits even for fixed readers whose own writes are discarded. Hard-key could be optimized to one active branch; no FLOP/latency or optimized equal-cost claim.

## Math: causal uncertainty-aware sufficient statistics

Column state convention. For a single candidate transition M=[A B], f=[x;u], predicted next-state mean p=A m+B u and covariance V=A P A^T+Q. Innovation e=y-Cp, S=C V C^T+R. Candidate log posterior increments are -0.5(log det S + e^T S^-1 e); the common observation dimension constant cancels. Use Joseph covariance update. At boundary moment-match Gaussian mixture covariance as sum_j pi_j(P_j+(m_j-m)(m_j-m)^T). Each within-episode branch is a linear Gaussian model; the filter is exact within the assumed fixed bank and Gaussian episode-start prior, while boundary moment matching and episodic model updates are approximations to the global posterior. During blackout likelihood increments are zero.

One-step conditional smoother J=P A^T V^-1 gives m_prev|new=m+J(m_new-p), P_prev|new=P+J(P_new-V)J^T and Cov(x_new,x_prev|new)=P_new J^T. Expected feature Gram Sff is sum_j pi_j(E[f f^T|j,obs]); cross-stat Syf is sum_j pi_j(E[x_new f^T|j,obs]), including the state lag-one covariance. At episode close, M_new=(Syf+lambda M0 G)(Sff+lambda G)^-1. It is a causal, one-step-smoothed expected-statistics ridge update; it does not revisit past mode weights or compute full-episode EM. A positive ridge metric ensures invertible normal equations; no per-update LMS clipping claim. Filtered covariance positivity and sufficient-stat PSD are checked.

### No-information fixed point

For a single fixed generating M and no new measurement, x_new=M f+epsilon with E[epsilon f^T]=0. Consequently E[x_new f^T]=M E[f f^T]. Adding these expected statistics and regularizing toward the same M returns exactly M in exact arithmetic. The identity does not imply that a mixture of distinct operators remains unchanged under consolidation or under a different prior. Point-mean regression also preserves the fixed point when innovations are identically zero; posterior covariance matters for uncertainty and conditioning rather than creating information. An independent post hoc numerical audit of 64 Gaussian joint-conditioning problems matches closed-form conditioning; 1,536 unobserved transitions verify the ridge fixed point. Maximum joint mean/cov/cross error 9.77e-15; max moment residual 1.71e-13; max ridge discrepancy 1.33e-15. This is an exact algebraic identity with finite numerical checks, not a new learning-performance claim.

### Gauge transport inside the full feedback filter

At boundary j, x'=Q_j x, f'=P_j f with P_j=diag(Q_j,I). Transform means and covariances as m'=Q_j m, COV'=Q_j COV Q_j^T; sensor C'=C Q_j^-1; process noise Q_proc'=Q_j Q_proc Q_j^T. Model M'=Q_j M P_j^-1, feature metric G'=P_j G P_j^T. Expected sufficient statistics Sff'=P_j Sff P_j^T, Syf'=Q_j Syf P_j^T. The ridge formula yields M_new'=Q_j M_new P_j^-1. Under relative rebasing, every cached model and the boundary posterior mean/covariance transport together. Innovations and their covariance in sensor space stay invariant, hence likelihood weights also commute with transport. Cues remain in the fixed external key space. The audit exercises the full self-writing feedback path, unlike JESTA-07's downstream-only test.

1,024 supplied episode gauges, 24,576 physical state-estimate vectors, all cached operator writes and feature sufficient-stat traces compared. Max aggregate absolute error over states/operators/feature stats 3.524e-12; max posterior-weight error 1.982e-13; tolerance 1e-8. Maps singular values .25,.63,1.6,4. Covariances transformed and checked for PSD; direct covariance parity not separately logged. No learned gauges, arbitrary nonlinear coordinate transport, or ill-conditioned >16 condition ratio tested. Gauge invariance is an engineering witness under this fixed mathematical contract.

## EvalMath / allocation decision

Pinned strict CLI exit 2: PILOT_EFFECT_BELOW_FLOOR, gate BLOCKED. Independent unit template+fit+disjoint worlds, 64 units. Scientific minimum .02, 95/95 sham envelope 0.0282092443, rank 64/64 (shuffle0 vs shuffle1 rootwise), effective floor 0.0282092443, prospective target .10, resolution 1e-6. The observed .013266 mean falls below both floors; hypothetical 128-root planning resolution 0.030422 and minimum 8 roots for hypothetical target do not rescue the weak effect. Nine registered contrasts, all retained, unadjusted descriptive intervals only. The derived feedback-vs-global result is additionally exposed and needs separately registered matched shams. No confirmation seal or authorization.

## Reproducibility

Python 3.13.5, NumPy 2.3.5, single-thread OpenBLAS/OMP, Linux x86_64. Two complete CPU executions generated byte-identical raw receipt.json. Independent Gaussian audit passed; exact feedback replay, observation suffix mutation, finite covariance PSD, normalized posterior weights and sufficient-stat PSD checks passed. Strict preflight used the exact pinned Python script copied from prior replay archive (Git blob bc45006d675378ab963aae42dd3270939e25e150). No hosted CI, cross-host test or GPU. Full unrounded receipt compressed with gzip -n -9 is committed, along with exact pilot/preflight, source, audit and SHA-256 manifest.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py > receipt.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python audit.py > audit.json
gzip -dc receipt.json.gz | cmp - receipt.json
python -c 'import json;print(json.dumps(json.load(open("receipt.json"))["pilot"],sort_keys=True,separators=(",",":")),end="")' > pilot_replay.json
cmp pilot.json pilot_replay.json
python /path/to/pinned/preflight.py --pilot pilot.json --strict --report --out preflight_replay.json
```

Expected strict exit 2. Raw byte hashes depend on numerical environment; preserve any mismatch. Pinned planner: https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py.

## JESTA-09 candidate

Test self-writing posterior memory with an independently registered matched association intervention: compare self-writing soft and hard keys, two self-writing shuffled-key controls, non-associative adaptive pooled RLS, fixed writer, and mixture/IMM with posterior covariance-aware adaptation. Use fresh roots, repeated partial observability regimes and unknown boundaries (change-point model), and evaluate separately early no-observation estimation, innovation likelihood, mode posterior calibration and budget. A proper held-out test of neural contribution will need a stronger learned key/innovation objective and a matched analytical baseline. Use a low-rank learned transition prior and observation-only objective only after the matched causal contrast is resolvable. No larger training or sealed cohort authorized by the present pilot.
