# SW-ROTATE-22 results

Development-only synthetic inference benchmark. Parent 3718d455283f2e7c6d6748542319b93f478627e5. Protocol committed before generation (89758e2a244d0eff9fe9aa2b8a7a541035a80006), source committed bf4657d12ee1e457b05113a055ec5b50bfbf2ced. All 48 registered procedural families completed: 8 each G=1,2; 16 each four-group dev/cal. Each family has 40 episodes, burn-in 12; 8 queries of 16 fresh-row parity-count equivalents per episode. Counts sampled directly from the registered binomial channel; no physical row replay. Three tapes share a latent path; all main arms share the pooled-controller transcript. No neural or GPU work, no confirmation. Six primary/secondary comparisons registered. The generator is a cyclic local-shift family with public group hop, stay and uniform redraw; this favors structured algorithms. Exact conditional filtering is not Bayes-optimal acquisition; evaluator conditional expected reward can rank approximations above B.

## Four-group results

| Arm | Dev reward % | Cal reward % | Dev predictive TV % | Cal predictive TV % | Retained weights |
|---|---:|---:|---:|---:|---:|---:|
| B | 65.2708 | 62.6258 | 0 | 0 | 131072 |
| C | 65.2708 | 62.6258 | .2028 | .2483 | 1024 |
| P | 65.1519 | 63.0269 | 7.8145 | 8.9637 | 1024 |
| R128 | 65.2799 | 62.8278 | 6.3450 | 5.7879 | 4096 |
| R512 | 65.2707 | 62.7046 | 3.3153 | 3.1621 | 16384 |
| A | 65.1540 | 62.8501 | 19.1939 | 13.7147 | 32 |
| O | 65.5696 | 63.0525 | 14.2017 | 20.1436 | 32 |

B-C exactly zero on all 32 four-group families; actions agree 448/448 dev, 446/448 cal. No equivalence claim. Conditional product stores p(r_g,c) with context marginal repeated implicitly. It exactly propagates first moments of its assumed product; subsequent projection discards higher-order rule dependencies. G=1 is exact across all episodes; G=2 predictive TV 1.2643%, global product 8.7408%. Dense and first-moment checks passed for G=1,2; maximum coordinate difference 1.39e-17. Full four-group posterior is approximated, not proven exact. Final true-rule marginal mass B/C: 44.8141/44.4167% dev, 29.5571/29.7665% cal. R128/R512 retain only 52.875/195.4375 distinct tuples on average at dev endpoint, 59.6875/236.875 cal. Static tuple resampling lacks rejuvenation, and even full initial support in small instances can collapse. No claim against rejuvenated or optimized particle methods.

Storage is retained posterior weights only, 128x ratio B:C (1 MiB vs 8 KiB). B has a second scratch buffer, C allocates a new buffer per prediction, all arms currently share the full-bank transition lookup configuration; P is stored expanded. No measured end-to-end memory or latency win. Logged work is implementation-specific loop/coordinate counts (B 10354688, C 440320 per 40-episode family), not matched FLOPs, and omits marginal aggregation, resampling, allocations and acquisition. Do not extrapolate timings. Eight-group bank was not run.

## Gate

B-C root effect 0, root variance 0, science .08, target .15, resolution .000001. Dev observed worst tape-resampling sham 10.1629776 pp, cal 11.3866703 pp; neither 16-root cohort provides the required 95/95 tolerance bound. Hypothetical 64 confirmation units, none created or sealed. Source-pinned EvalMath preflight executed in local Python 3.13.5, strict exit 2; report AUDIT_PROVENANCE, pilot observation NO_POSITIVE_PILOT_SIGNAL, statistical gate BLOCKED, no resolution estimate. Source Git blob bc45006d675378ab963aae42dd3270939e25e150; source, pilot and output SHA-256 matched local bytes. Distinct root IDs, latent paths and stream initial states checked, but root independence, RNG adequacy and prior SW21 provenance remain unaudited. No training allocation.

## Verification

See verification.json for independent likelihood/action reward reconstruction and root checks, audit.json for small-bank dense and conditional-moment fixtures, and SHA256SUMS for all data/source receipts. Generator executed in a V8 isolate, not standalone Node. Same-engine deterministic replay: first G1 and G2 shards plus first four-group root; other complete shard regeneration and cross-host parity unverified. Local Python gate passed its expected blocked exit. Hosted CI not run. All raw traces and negative arms retained. First attempted small-shard publication failed because the normalized commit response lacked a tree field; retry via Git data endpoint succeeded without overwriting.

## Next decision: SW-ROTATE-23

Audit the generator/split provenance. For a new development question, make cross-group transitions depend on both source and destination rules (e.g. shift by r_g+r_(g+1) modulo 8 at group hop) so likelihood couples local rules. Compare conditional product, pairwise/tree or tensor-train posterior, and exact small bank. Register pre-episode proper predictive log score and true-rule posterior mass plus fixed-budget reward (lower query dose can make memory matter). Test analytical compression on larger instances using a standalone implementation without full-bank lookup; only fit a recurrent adapter if it reduces measured inference cost at a fixed predictive/regret budget or there is meaningful task headroom. Use fresh roots, no confirmation release. Preserve the zero primary effect as a useful negative result.
