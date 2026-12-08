# SW-ROTATE-23: Coupled local-rule transitions

Development-only synthetic filtering pilot; stacked parent f949094e3e316f0308b3492bdab688674f95a7a4 (PR #310). Registration bc33246dd9676ba15e1c071db5ab6ab663a6aca4 preceded source d8c042086596fd11143406cbe96deef1af2a4416 and generation. All 36 registered families completed: 8 G2 dev, 12 G4 dev, 12 G4 cal, 4 G8 dev. 48 episodes per root, burn-in 12; four counts of 16 fresh-row equivalents per episode; three tapes share latent paths; main arms share pooled acquisition. Exact G2/G4; G8 compressed only. No training or confirmation. Seven registered contrasts.

## Results

Context NLL (nats; lower better). See summary.json for observed transcript NLL per count, rewards, rule mass, TV, and all arms.

| Arm | G2 dev | G4 dev | G4 cal | G8 dev |
|---|---:|---:|---:|---:|
| Exact B | 2.628299 | 3.252054 | 3.250645 | not run |
| Singleton C | 2.740836 | 3.237916 | 3.255831 | 3.852961 |
| Adjacent pair D | 2.628299 | 3.240287 | 3.254961 | 3.852961 |
| Rotated pair E | 2.628299 | 3.239077 | 3.252822 | 3.852961 |
| Pooled A | 2.740584 | 3.241451 | 3.265866 | 3.852674 |
| Known-rule O | 2.436380 | 3.138254 | 3.048911 | 3.879292 |

Primary C-D context NLL improvement -0.002370840 dev, +0.000869602 cal, vs 0.05 nats scientific floor. D-C observed NLL gain -0.000433521/-0.000017670 nats/count. B/C/D/E/A mean reward identical in G4 dev and cal (51.7771%, 53.5324%). B final true rule marginal mass 13.2284%, 15.8495%, against 12.5% prior. G2 D/E reproduce exact filter; D-C +0.112537 nats, 4/8 wins; descriptive only. G8 rule mass near 12.5%; common reward 50.1957%.

Block product q(r,c)=p(c)*product_b p(r_block_b|c). Propagation computes exact block marginals under the assumed product then reprojects. D/E are disjoint pair forests (restricted nonnegative tensor trains, boundary rank 1, within-pair rank <=8 after variable ordering); no generic TT fitting or overlapping-edge tree. G4 exact/singleton/pair weights 131072/1024/4096. G8 theoretical exact/singleton/pair 1073741824/4096/16384. Compressed G8 path allocates no exponential lookup; ratios count retained weights, excluding scratch, metadata, runtime overhead. Latency and peak RSS unmeasured. Six nonuniform moment fixtures passed, maximum coordinate error <4e-17.

## Acquisition

Main-tape local-cell query counts: G2 568/1536, G4 dev 283/2304, G4 cal 558/2304, G8 20/768. Summing transitions over local indices produces group kernel independent of r: .50 same group, .45 next group, .05 uniform redraw. Group-only emissions depend on group and random signs, not local index. Under an adaptive group-only policy, group-only transcript likelihood is identical for every tuple, with uniform initial group. Thus rule posterior remains the prior. Mixed transcripts may carry rule information. The observed imbalance is descriptive; changing acquisition has not yet been tested.

## Verification and gate

36 unique root IDs and paths, 144 distinct initial stream states within current cohorts; parent seed namespace differs. Statistical independence and prior-cohort provenance unaudited. Independently reconstructed 20736 adaptive choices, 13632 action scores, 1136 root score means and pooled NLL. 1728 episodes, 16472 group/4264 cell queries across three tapes; max reward error 6.89e-15, pooled NLL error 1.78e-15. First four G2 roots regenerated in same V8 engine; remaining 32 full regenerations, standalone Node, cross-host replay and hosted CI outstanding.

EvalMath source blob bc45006d675378ab963aae42dd3270939e25e150 executed locally in Python 3.13.5 with --strict --report, exit 2. Normalize by log(640) for planner contract. Science floor .05 nats, target .15, measurement resolution 1e-6; worst dev/cal shams .448253/.341495 nats; neither cohort provides 95/95 tolerance bound. AUDIT_PROVENANCE, NO_POSITIVE_PILOT_SIGNAL, BLOCKED. No confirmation or training authorization.

## SW-ROTATE-24 proposal

Repair acquisition before adding posterior capacity. Freeze fresh development roots and matched four-count budgets. Compare variance baseline, fixed local quota, group-to-local hierarchy, and one-step information gain about context/rules. Use known-rule and context-revealed diagnostics to quantify headroom, same-acquisition exact versus compressed filters, predictive log scores and per-query cost. Require meaningful exact-bank rule learning before screening richer TT/graph models or adapters. Preserve negative SW23 outcomes.
