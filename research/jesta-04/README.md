# JESTA-04 results: episodic recall succeeds structurally; native transfer remains weak

2026-12-14. Development-only. Branch research/jesta-04 stacked on JESTA-03. Protocol and headroom source frozen at e894853ae52d70eb472b5da859db5d6028506aa3 before the headroom run; native source frozen at 09041f57de8152b77a312d47fa0ed035170610d2 before native training. CPU only; no protected data, checkpoint downloads, GPU or external compute spend.

## 1. Recurring regimes and episodic adapters

In each new independent world, eight dynamics recur in four permuted cycles of 24-step episodes. Eight episodes warm the shared fast adapter and 24-entry FIFO. The remaining 24 are scored (576 transitions/root; 96 early-return transitions/root). 64 roots, 11 arms, 405,504 scored forecasts. The key is a noisy observable cue at episode onset; true regime IDs never enter ordinary routing/retrieval.

Each episode summary stores a ridge-fitted transition matrix M_j=(F_j^T F_j+0.1I)^(-1)F_j^T Y_j. Retrieve R=sum_j alpha_j M_j, using either cosine softmax (temperature 12) or a one-hot nearest-key vector. A gated prediction is fW+0.85 f(R-W). The persistent normalized LMS W is shared by all arms and updated on observed targets only. The intervention changes the forecast without overwriting W. The per-episode retrieval is amortized: the query and cache are fixed within an episode, so the budgeted operation is the correction projection, four per 24 transitions for quota arms. The dense pool computes 440 key visits and 12,320 value terms/root; each key dot has 8 multiplies; each correction projection 28 multiplies, plus subtraction/blend. The cache holds at most 864 key/value floats, excluding metadata. Cache writes and ridge solves cost additional work. A nearest-key implementation can read one matrix instead of the dense reduction, so the matched harness does not imply equal optimized cost. Always-on applies 576 corrections, quota arms 96.

| Arm | Early bounded loss | All bounded loss | Early raw MSE | All raw MSE |
|---|---:|---:|---:|---:|
| TTT | .839811 | .683527 | .720166 | .372499 |
| Soft, cue-first4 | .422103 | .613909 | .147870 | .277117 |
| Nearest, cue-first4 | .341101 | .600408 | .171717 | .281091 |
| Shuffle0 | .806264 | .677935 | .634222 | .358175 |
| Shuffle1 | .801203 | .677092 | .621010 | .355973 |
| Privileged true-mode | .228758 | .581684 | .019053 | .255647 |
| Periodic | .735566 | .624148 | .559535 | .317484 |
| Random0 | .769765 | .628918 | .624311 | .332152 |
| Random1 | .773308 | .629385 | .624633 | .332146 |
| Always soft | .422103 | .354623 | .147870 | .124510 |
| Offline quota oracle | .692710 | .593431 | .630968 | .326254 |

| Registered contrast, first minus second bounded loss | Mean | Wins/64 | Descriptive bootstrap 95% |
|---|---:|---:|---|
| Primary: mean shuffled minus soft, early | +.381630 | 64 | [.346157,.417402] |
| TTT minus soft, early | +.417708 | 64 | [.383022,.452487] |
| Nearest minus soft, early | -.081002 | 0 | [-.091615,-.070800] |
| Privileged minus soft, early | -.193346 | 0 | [-.228171,-.159001] |
| Periodic minus cue, all | +.010239 | 64 | [.009247,.011282] |
| Periodic minus oracle, all | +.030716 | 64 | [.029561,.031829] |
| Random mean minus cue, all | +.015243 | 63 | [.013893,.016545] |
| TTT minus always, all | +.328904 | 63 | [.288821,.368790] |

The primary matched association intervention is large. Nearest-key is stronger on the primary bounded-loss metric in every world; soft attention has lower mean raw MSE than nearest in aggregate. This metric dependence matters: wrong hard associations can have large raw errors, and the bounded-loss oracle actually has higher all-step raw MSE than periodic. The oracle selects four highest realized bounded-loss gains per episode and is exact on these finite streams because the W trajectory and cache are independent of projection decisions. Its .030716 headroom against periodic exceeds the .02 routing-design threshold; the realized cue-first improvement .010239 does not. No learned controller was fitted on this lane. The mode-aware oracle is privileged and not a deployable comparator.

### EvalMath

Exact primary/sham pilot and original planner JSON committed. Pinned CLI strict exit 2. Mean .381630, 95/95 sham tolerance bound .101575985, planned scientific floor .02, effective floor .101575985. The observed signal exceeds both floors, but the prespecified target .05 is below the calibrated floor. Verdict TARGET_BELOW_EFFECT_FLOOR, statistical gate BLOCKED; no held-out seal or confirmation. This is not a null empirical outcome. Retain the unfavorable preregistered planning result; do not retroactively change its target. The independent unit is world, not transition; eight named comparisons, all exposed, descriptive intervals only. Shuffle0 vs shuffle1 calibrates variation for the association perturbation and is not an exact distribution of the treatment null. A new prospectively specified scientific target, stronger sham calibration and fresh sealed readout would be needed for confirmation. Routing is a separate claim requiring its own matched sham and planner.

## 2. Native structured training

JESTA-03 core plus physical-state readout and action-plan head: 19,261 trainable / 23,021 total parameters. Eight worlds per batch, 64 AdamW steps, 512 disjoint training worlds (32,768 training transitions). Thirty-two fresh development worlds, four regimes, eight-step episodes, 96 transitions per stream; first 32 warm state, then 64 scored (2,048 scores across 32 roots per arm). One learned fit only. The native cache is a 32-entry FIFO of individual transitions, not the fitted episodic adapter cache from lane A. EMA target receives continuous state and zeroed cue; online input includes onset cue. Known future actions enter a separate multihorizon head; horizons limited to within episode. Each training seed is used once, in a batch of eight distinct worlds per optimizer step.

| Native diagnostic, physical MSE | All returns | First two steps |
|---|---:|---:|
| Trained full | .501353 | .512663 |
| Same-state attention bypass | .501564 | .512665 |
| Same-state cross-world shuffled features/values | .501617 | .513045 |
| Untrained full | .533222 | .547498 |
| Persistence | 1.018101 | .995481 |
| Zero state, post hoc | .508017 | .516412 |

Training objective step 0 2.456525, step 63 1.663782; fresh batches, not same-batch learning curve. Full improves over untrained, but only 1.31% versus the trivial zero predictor (post hoc, no fitting). Attention changes all-return raw physical MSE by .000211 versus bypass (~.042% relative); early-return difference .00000293. No meaningful native episodic retention effect established. The post hoc zero baseline was added because the persistence comparator alone is too weak for independent random regime dynamics. No inferential claim over model fits; all development results reported.

| Latent covariance diagnostic | Untrained online | Trained online | Trained EMA target |
|---|---:|---:|---:|
| Mean coordinate std | .020159 | .805086 | .366267 |
| Min coordinate std | .007085 | .692848 | .245519 |
| Coordinates below .5 | 16 | 0 | 16 |
| Effective rank (entropy of covariance spectrum) | 3.876856 | 2.016592 | 1.925569 |

Coordinate variance rises while effective rank falls. The source state has four continuous dimensions; 16 latent axes are not intrinsically required, but two dominant covariance modes and near-zero residual directions leave representation sufficiency unproven. The variance/covariance objective does not prevent dimensional collapse in this run. No larger native training justified on this evidence.

### Isolated speculative rollout

For a known action sequence, clone State; advance only local h with forecast and decoded imagined observations (no cue on imagined later observations). W, cache and persistent state stay unchanged. The same-state shadow rollout and second-action perturbation assertions pass for trained and untrained fits; W/cache equality checked for each rollout. This is an engineering isolation witness, not validated planning/search. The future-action sensitivity assertion establishes a changed prediction, not correctness of its response.

| Three-step physical MSE, trained | H1 | H2 | H3 |
|---|---:|---:|---:|
| Direct action-plan head | .523636 | .514463 | .508719 |
| Speculative recurrent rollout | .510139 | .504003 | .500352 |
| Persistence | 1.006242 | 1.033173 | .982312 |
| Zero state, post hoc | .516101 | .509899 | .505218 |

1,536 eligible starts across 32 worlds. Very small benefit versus zero; no useful closed-loop planning conclusion.

## 3. Replay and evidence

Python 3.13.5, NumPy 2.3.5, PyTorch 2.10.0+cpu, Linux x86_64, OMP/BLAS threads one. Both full raw JSON receipts reproduced byte-for-byte in second local processes. Headroom causal target-prefix mutation and exact root replay passed; all quota and update-bound assertions passed (worst delivered update .2500000000000001). Native checks finite gradients, no target gradient, bounded update/cache, audited attention factorization, speculative isolation and action sensitivity. All completed runs retained. Hosted CI and GPU were not run locally. No checkpoints saved; deterministic seeds and source regenerate the fits. Network DNS to raw.githubusercontent.com is unavailable from local container; exact source files were transferred from/compared to connector Git blobs. Repository contains rounded (1e-6) root metrics for all headroom and native arms and all native training history, exact pilot/preflight and verifier. Full-precision raw JSON, stream hashes and diagnostics regenerate from committed source and are SHA-256 locked in MANIFEST.json; exact local copies are supplied separately in the downloadable archive. Rounded archives decode as little-endian int32 /1e6, zlib then base64; verify_compact.py checks all fields against regenerated raw receipts. No external artifact upload asserted.

From this directory, copy or set PYTHONPATH to ../jesta-03 (native.py Git blob af2eaede356a5d88e2606938614942368b9457ce). From a matching environment:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python headroom.py > headroom.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../jesta-03 python structured.py > structured.json
    python verify_compact.py
    python zero_audit.py
    sha256sum headroom.json structured.json

Check pinned EvalMath preflight source SHA in MANIFEST before running:

    python preflight.py --pilot pilot.json --strict --report --out preflight_replay.json

Expected strict status 2. Different numerical environments can change raw byte hashes; preserve and diagnose any mismatch.

## 4. Proposed JESTA-05

Build a native adapter-memory bridge before scaling model size. Cache a fixed-version low-rank sufficient-statistic summary per episode, or update a keyed RLS matrix; compare hard nearest, soft mixtures and explicit per-key regression at matched storage/write/query budgets. Freeze all slow/EMA weights during a rollout; isolate speculative W/cache. Test random cue corruption and recurrence lag, episodic retention against zero and online regression, and use observation reconstruction plus a whitened latent covariance objective to probe rank/sufficiency. First calibrate a strong native causal contrast on fresh worlds with multiple independent fit roots and shams; do not mistake the structural ridge ceiling for a learned mechanism. For routing, measure benefit labels with a fixed head, total cost (including cache write, lookup and projection), and independent calibration before a learned budget controller. No GPU scale-up or confirmation authorized.
