# KCCL-09: fixed-capacity functional consolidation

2026-12-14. CPU development only. Registered source and protocol at 31a5f328521081731f6bf7d768f7ba86850320bb. **PILOT_EFFECT_BELOW_FLOOR; retention gate FAILED.** Feasible-family acquisition gate passed. Follow KCCL-08 156c447bc238d88bfa77963f3d340876397529de. All earlier seals unchanged.

## Design

64 independent seeded worlds, six persistent learned rank-one bilinear factors and two scratch factors. Hidden rotated 12-dimensional left/right inputs. Five four-rule episodes with active teacher feature counts 4,6,4,9,4; the nine-feature episode includes a nonlinear tanh term. A support guard triggers growth without a regime cue. Compare exhaustive functional projection scoring of 28 keep-six masks, magnitude-based deletion, random deletion, frozen factors, joint updating, raw bilinear ridge and a privileged oracle. Old heads remap to the retained bank without replaying old labels. All arms maintain their own states. Fixed capacity applies to factors only; heads accumulate. The multiplicative model bias is supplied; no TRM or BPD fit.

## Results

| Arm | Initial | Expansion | Return | Overflow | Final return |
|---|---:|---:|---:|---:|---:|
| Functional | 99.878% | 94.318% | 97.400% | 85.437% | 96.967% |
| Magnitude | 99.878% | 93.710% | 97.876% | 85.315% | 96.899% |
| Random | 99.878% | 84.897% | 89.624% | 77.142% | 84.048% |
| Frozen | 99.878% | 81.702% | 99.863% | 74.496% | 99.875% |
| Joint | 99.878% | 86.838% | 97.049% | 78.070% | 99.133% |
| Raw bilinear | 86.588% | 87.936% | 87.112% | 82.806% | 86.469% |
| Privileged oracle | 100% | 100% | 100% | 100% | 100% |

32,768 repeated new queries per arm/episode. 1,280 new tasks across 64 roots. Functional new accuracy on the first three episodes 97.1985%, passing the >=90% aggregate gate; 724/768 individual tasks reach >=116/128. First expansion triggers in 62/64 roots. All roots trigger during overflow; overflow mixes rank pressure and model-class mismatch.

At first expansion, old accuracy starts at 98,198/98,304 = 99.892%. Functional retains 95,594 correct (97.243%, 2,662 corruptions, 58 recoveries), losing 2.6489 pp and failing the <=1 pp retention gate. Magnitude retains 96,154 (97.813%, 2,093 corruptions, 49 recoveries), random 86,942, joint 85,543. Frozen retains all old predictions with 81.702% new accuracy. Final-return old accuracy: functional 93.522%, magnitude 93.286%, random 74.090%, frozen 92.623%, joint 84.809%.

## Registered contrast

Common expanded bank at episode 1. Functional vs four random masks, equal binary deletion dose: two components removed, squared gate displacement 2. This does not match parameter or functional displacement. Two non-triggered roots tie at dose zero. Old/new accuracy balanced by (old correct + 3*new correct)/3072 per root; 1,536 old and 512 new queries/root. One planned contrast, alpha .05, scientific minimum .08, target .20, resolution 1/3072, 95/95 sham tolerance. Magnitude scored as secondary on identical bank.

Functional 95.7804%, sham0 86.6694%, magnitude 95.7616%. Paired advantage +9.1110 pp, 61 positive/2 tied/1 negative, root SD 4.9727 pp, descriptive 10,000-resample root bootstrap [7.9219,10.3256] pp (seed 29009). The 95/95 upper tolerance bound on matched sham variation is 17.4805 pp (order statistic 64), above the observed effect. Strict EvalMath exit 2, PILOT_EFFECT_BELOW_FLOOR, BLOCKED, with heldout_unsealed and pilot_effect_not_above_mechanistic_variation_floor. Approximate resolvable effect with 64 future roots 19.2219 pp. No confirmation authorized. Functional minus magnitude +0.01882 pp, bootstrap [-0.10935,+0.13631] pp, 7 positive/50 tied/7 negative. Descriptive, no equivalence claim.

## Exact deletion identity

Let B contain vectorized factors, C normalized and group-weighted old and provisional new heads, G=B^T B. For retained indices S and deleted indices T, least-squares remapping gives

    E(S) = tr(C_T^T [G_TT - G_TS G_SS^+ G_ST] C_T).

Because (I-P_S)BC=(I-P_S)B_T C_T. If G is positive definite, the bracket equals ((G^-1)_TT)^-1. Cache the Gram/precision and evaluate two-index deletions using 2x2 solves. Independent standard normal a,b give E[(a^T M b)^2]=||M||_F^2, motivating this loss. Use stable factorization in ill-conditioned cases. Separate synthetic tests: 64 full-rank and 64 dependent matrices, 28 masks each, 5,376 comparisons; maximum Gram error 1.7764e-15, precision error 2.7756e-16. This exact identity is not an empirical speed or selector-superiority result.

Any rank-k feature span has squared projection error at least the sum of squared singular values beyond k of the target-function matrix. A nonlinear tanh teacher component cannot be represented exactly by a purely bilinear bank. The observed overflow does not isolate these two effects.

## Cost and next decision

4,608 unique scalar labels/root, 196,608 prior presentations, 40,960 repeated presentations/triggered update. Functional triggers 134 times, magnitude 133, random 222, joint 230. Factor storage 576 B, final head storage 1,344 B, transient scratch factors 192 B; workspace excluded. No measured all-in economic advantage. Exhaustive selection nearly ties the cheaper magnitude rule. Do not scale this failed contrast. Next: isolate pure bilinear rank pressure, register function-space preservation and abstention gates, compare against magnitude, count total memory, and test nonlinear model-class pressure separately.

## Verification and reproduction

Local Python 3.13.5 / PyTorch 2.10.0+cpu. Initial 120-second invocation saved roots 0–36 before timeout; roots 37–63 resumed unchanged. All 64 roots independently replayed in four 16-root shards with exact row-level JSON equality; smoke and separate 62–63 replays match. Local full ledger audit passed 10,919 checks; pinned planner strict exit 2. Local Schur tests passed. Hosted CI, repository-wide suite, native TRM/BPD training, confirmation and cross-host portability unrun.

The source, all primary root count outcomes, phase aggregates, planner and exact code scripts are in this directory. Full 32-file local archive includes all raw and replay shards, logs, detailed report, full per-arm root integer ledger and audit. Its SHA-256 and publication boundary are in ARCHIVE.json. Container GitHub DNS failed; binary payload has no surfaced connector-readable file reference, so full raw archive is supplied separately as a downloadable artifact. Remote publication is partial, with exact Git blob matches for the core outcomes and scripts.

Regenerate using:

    python gym.py --start 0 --end 32 --out part_0_32.json
    python gym.py --start 32 --end 37 --out part_32_64.json
    python gym.py --start 37 --end 64 --out part_37_64.json
    python gym.py --start 0 --end 1 --out smoke.json
    python summarize.py
    python pack_counts.py
    python preflight.py --pilot pilot.json --strict --report --out preflight.json
    python schur.py
    python audit_core.py

Use OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1. Strict planner exit 2 is expected. No confirmation runner.
