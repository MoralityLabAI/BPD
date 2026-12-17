# JESTA-01: a recurrent predictive plasticity architecture

2026-12-12. Development pilot, not confirmation. Protocol/source frozen at ffb7139dd15a6edab25538c895ca6ff70cbcf065 before the first run. Receipt commit ea7bc8a2ddc422a248b03ce1471f2621de4c18a4. No compute spend or protected data. The user did not specify a destination; BPD was chosen for its related latent-state training research.

## Architecture

For an observation x and action u, keep h as a diagonal selective SSM, with two decay timescales reset by a sparse cue. A fixed isometric map E produces an 8-dimensional target z from the 4-dimensional next observation. Use a pretrained ridge predictor B and an online residual predictor W acting on the recurrent feature vector f:

    h_t = A(c_t) h_(t-1) + B(c_t)c_t
    zhat_t+1 = B [1,x_t,u_t] + W_t f(x_t,u_t,h_t)
    e_t = E(x_(t+1)) - zhat_(t+1)
    W_(t+1) = project_ball(W_t + clip_F(eta f e_t^T / (epsilon + ||f||^2), 0.1))
    surprise_(t+1) = .75 surprise_t + .25 mean(e_t^2)

A conditional attention head over the last 64 observed transitions retrieves a nominal-model residual in the same latent space. The current implementation interpolates the fast prediction and memory prediction. At t only the previous surprise, current causal inputs and remaining quota may route the head. The observation x_(t+1) is consumed only after the forecast. All adaptive arms have 384 online updates; exact attention quota 96 per root, 64 entries per call. Frozen model and always-on arms have different compute; only random routing shams are quota-matched. The latent target is fixed, not a learned representation. This is a single attention head, not a trained Transformer block.

## Outcome

64 independent synthetic dynamics and source-fit roots, 384 predictions each (24,576 per arm, 196,608 total across 8 arms). Each root's regime can change every 32 steps; the mode cue is observable on its first step. Same streams and nominal predictor for paired arms.

| Arm | Bounded loss | Latent MSE | Attention calls/root | Online updates/root |
|---|---:|---:|---:|---:|
| frozen | 0.526377 | 0.077271 | 0 | 0 |
| ttt | 0.205917 | 0.019677 | 0 | 384 |
| adaptive | 0.203921 | 0.019153 | 96 | 384 |
| random0 | 0.212684 | 0.019943 | 96 | 384 |
| random1 | 0.213402 | 0.020027 | 96 | 384 |
| always | 0.233238 | 0.020804 | 384 | 384 |
| attention_only | 0.433317 | 0.051567 | 384 | 0 |
| no_ssm | 0.377932 | 0.065013 | 96 | 384 |

Adaptive full hybrid reduces MSE by 75.21% versus frozen; the majority of that reduction is already delivered by TTT (74.53%). Relative to TTT alone the adaptive head yields a 2.65% lower raw MSE. Compared with the average of the two exact-quota random arms it lowers raw MSE by 4.16%. Always-on attention has a higher error despite four times the calls. The no-SSM arm loses access to decayed cue features as well as the interaction terms, so the large gap is specific to this task and not an isolated estimate of a general SSM mechanism.

The registered primary contrast (mean bounded loss of random arms minus adaptive) is +0.00912237, 62/64 positive roots, descriptive root bootstrap 95% interval [0.00791146, 0.01040530]. The 95/95 independent-root sham tolerance bound is 0.0115986537 (rank 64/64), scientific floor 0.02. EvalMath verdict **PILOT_EFFECT_BELOW_FLOOR**, statistical gate BLOCKED, strict exit 2. The effect is below both the calibrated sham floor and the declared meaningful floor. All six comparison families are exposed and there is no sealed held-out readout. No confirmation is authorized. The model's operation and causal ordering are engineering witnesses; general neural mechanism claims remain unconfirmed. Hypothetical 128-root planning resolution is 0.02159; the planner estimates 7 roots for the hypothetical 0.05 effect, which cannot rescue the observed inadequate pilot.

## Replay

- Source blob f8f7bdf66ce04e5495832fce3dc2e32c2d0e6fe3; protocol blob ecb64b9010ca9f42b57c8dc0b9f17d288c763ccd; receipt blob 63091c4e745d258d44d0228685923a794aabd6b1.
- First execution and an independent invocation of the exact fetched source in V8: all 64 roots and 8 arms replayed with exact JSON equality. 17 explicit smoke assertions: isometric encoder, 8 deterministic replay checks, 8 causal suffix mutation checks; all quota and clipped update invariant checks passed. Source and development stream FNV-1a32 replay checksums in receipt, seeded synthetic inputs, no external data. Git blob hashes protect the committed text.
- Node CLI: `node run.mjs > replay.json`; cross-engine bitwise equality is untested. Compare floats with tolerance if different engine.
- Pinned EvalMath preflight: https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py (git blob bc45006d675378ab963aae42dd3270939e25e150). Python 3.13.5, local script Git hash verified against that blob. Extract pilot object with `node -e 'console.log(JSON.stringify(JSON.parse(require("fs").readFileSync("receipt.json")).pilot))' > pilot.json`; then `python preflight.py --pilot pilot.json --strict --report --out preflight.json`. Strict status 2 is the expected science gate block. Rounded pilot mean and sham maximum cross-checked against the remote receipt. Hosted CI, cross-platform Node execution, model training and multi-step planning not run. No GPU.

## JESTA-02: redesign before scaling

The memory head currently retrieves a stale nominal residual, so when W already explains a transition, memory can overwrite part of a correct forecast. Replace the values with a residual relative to the current predictor, recomputed from stored features and observed target at query time: V_i(t) = z_(i+1) - F_(theta,W_t)(h_i,u_i). Then add a learned bounded correction to the current fast forecast. Compare against stale residual, quota-random gates, no-memory and matched always-on budget schedules on new development roots. Use state-conditioned uncertainty or a calibrated predictive error model to anticipate routing at t; the realized error only arrives at t+1.

Native 5–20M model: train E and an EMA target encoder with multihorizon action-conditioned JEPA loss and explicit variance/covariance collapse checks. Use a selective SSM backbone with input-dependent decay, a rank-limited TTT adapter trained on past observed latent prediction errors, and a narrow causal Transformer sidecar over a bounded event cache. The sidecar produces a correction in the shared latent space. Separate persistent online state from ephemeral reasoning-loop state. For latent planning, roll predicted transitions forward; a loop halts from prospective residual stability/uncertainty rather than unobserved ground-truth error. Trace all W updates, cache reads, gate causes, latent norms and step costs. Freeze replay and update norms. Compare matched parameter, observed-token, attention FLOP, and update budgets, and evaluate long delays, abrupt/recurring shifts, novel regimes, adversarial distractors and retention across resets. Test one-step, multi-step rollout, decision quality, calibration, collapse and compute before any language-sidecar claim. No larger confirmation run follows from this pilot; redesign delivery first.

References: Sun et al. arXiv:2407.04620; Zhang et al. arXiv:2610.00722. The experiment is an independently designed synthetic construction and not a reproduction of either paper.
