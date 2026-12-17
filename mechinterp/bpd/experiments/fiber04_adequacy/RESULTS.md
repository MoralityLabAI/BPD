# BPD-FIBER-04 results (2026-12-14)

**Conditional certificates are exact within the surviving hypothesis set. Independent root risk calibration blocks release. The equal-dose primary contrast is negative.** Keep direct spectral OMP as the reference; retire the broad qualified vote as an accuracy-improvement candidate under this protocol.

Registration committed before scoring at 71701cf23b993986b51e0ccb0e576bd0b0ef439c. Base FIBER-03 218b36ce21197cd8da62b7825799079b90b612cc. Repo MoralityLabAI/BPD, branch research/bpd-fiber-04-adequacy. 64 independent calibration roots (IID-mixture pseudorandom design) and 80 disjoint development roots (balanced five family x four severity strata, four roots per cell). 2,048 calibration target cases and 2,560 development target cases, 22 arms. All 144 worlds completed. Root seeds distinct; independence is a generator assumption. Each world splits four fully labeled source contexts, two fully labeled qualification contexts, two unseen evaluation contexts. Qualification contexts are within-world, not additional independent roots. Qualification and evaluation labels disjoint. All forced actions flip one latent bit with actual Euclidean displacement 2 and preserved state radius; abstention is a different-dose diagnostic. No native BPD, no checkpoint, no protected data, no confirmation, no GPU. Synthetic oriented actuator metadata and orthogonal embedding simplify the factor extraction problem.

## Exact lane

Enumerated 8,416 distinct narrow gated-parity functions and 19,616 distinct broad functions after adding signed context-modulated three-parity majority. All 156,928 context rows have even Hamming weight: each is parity/constant, or a majority of three linear parity forms. If three forms are independent, the majority is balanced; if dependent, the output repeats on cosets of a nontrivial kernel and has even weight. Tested all 64 single-endpoint corruption constructions. For a signed parity f, choose unobserved (c,x), define g identical everywhere except g(c,x)=1-f(c,x). Both yield identical source and qualification observations. g lies outside this dictionary on the correct coordinates. The observed labels alone cannot guarantee which mechanism is true on the unobserved endpoint. More generally if the open-world admissible set allows arbitrary changes on unobserved evaluation endpoints, no absolute success certificate at such an endpoint is possible from these observations alone. This is finite identifiability logic, not a statement about every structurally restricted function class or a new number-theoretic result.

Version space uses physical held-output patterns, deduplicated over dictionary and up to nine noisy coordinate maps. Qualification refines the set without increasing it. Unanimity over a nonempty surviving set is sound conditional on truth membership. Union of candidate factor maps need not include the true mapping; even a qualified class can omit the truth. Empty sets use OMP for forced comparisons or no-op for selective policy. Source-only arms intentionally use fewer labels. The qualification and union heuristics make no universal membership guarantee.

## Development results

Root-mean post-edit accuracy, recovery conditional on an incorrect pre-state, corruption conditional on a correct pre-state. Coverage is fraction of target cases with a unanimous-success action selected by the corresponding version policy; zero coverage for arms without a certificate.

| Policy | Accuracy | Recovery | Corruption | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Direct OMP, six labeled contexts | 68.008% | 72.422% | 36.406% | n/a |
| Raw 5-NN, same labels | 65.859% | 69.531% | 37.813% | n/a |
| Narrow point, source only | 68.008% | 71.797% | 35.781% | 6.875% |
| Broad point, source only | 68.320% | 72.109% | 35.469% | 20.469% |
| Broad point, qualified | 65.352% | 67.266% | 36.563% | 24.531% |
| Broad union, source only | 68.945% | 72.422% | 34.531% | 22.031% |
| Broad union, qualified (primary) | 65.977% | 66.953% | 35.000% | 26.406% |
| Broad union, qualified selective | 63.438% | 26.875% | 0.000% | 26.406% |
| Privileged legal-edit oracle | 91.992% | 94.063% | 10.078% | n/a |

All 22 arms, including eight random edits, are retained in receipt.json. Primary -2.03125 pp, 9 positive, 11 negative, 60 tied independent development roots. Descriptive post hoc unstratified root bootstrap 95% interval -5.781 to 1.719 pp (20,000 resamples, xorshift seed 0x67140499). Bootstrap ignores strata and is descriptive, not the registered inferential gate. Source-only comparisons and family splits are descriptive. The union qualified selective policy abstains on 73.59% of cases; its lower corruption cannot be interpreted as equal-dose benefit.

| Family (16 development roots each) | OMP | Qualified union forced | Qualified union coverage |
| --- | ---: | ---: | ---: |
| Affine switch | 76.758% | 87.695% | 64.063% |
| Composed majority | 88.086% | 89.648% | 67.969% |
| Hidden pair switch | 43.359% | 46.484% | 0% |
| Source-consistent outlier | 81.250% | 55.469% | 0% |
| Random lookup | 50.586% | 50.586% | 0% |

The outlier stress family drives the large forced-policy failure despite exact observed fits on 12/16 worlds. It also shows the selective policy refusing to assert unanimity under this specific ambiguity. This is useful rejection behavior but does not establish open-world safety. Source-only broadening and factor-map union raise coverage; qualification improves unanimity coverage while reducing observed forced accuracy. 67 of 144 roots have a smaller union pattern set after qualification; union restored audit-only membership in 3 of 144 roots compared with qualified point map. On development roots the broad qualified point version contains truth on 32/80; union 34/80. Only 49/80 union qualified sets are nonempty, 15 of those omit truth. Coordinate errors: 363/5,120 point code mismatches vs 258/5,120 best whole-map mismatches (audit-only hindsight). True coordinates are not guaranteed in the uncertainty set.

## Independent risk gate (frozen)

Calibrate the probability that an issuing world contains at least one false certificate, using the prespecified IID mixture and one-sided exact 95% Clopper-Pearson bound. Coverage is a separate empirical mean threshold; not a confidence interval.

| Measure | Calibration | Development (descriptive) |
| --- | ---: | ---: |
| Roots | 64 | 80 |
| Certificate-issuing roots | 14 | 24 |
| Roots with >=1 false certificate | 2 | 0 |
| Certificate entries | 391 | 676 |
| False entries | 3 | 0 |
| Mean unconditional coverage | 19.092% | 26.406% |
| Conditional issuing-root risk upper 95% | 38.539% | not used for release |
| Unconditional all-root risk upper 95% | 9.512% | not used for release |

Risk limit 5% and minimum mean coverage 20%. **BLOCKED on both gates.** No release flag even if development has no false entries. Calibration false roots: fiber04-cal-13 (affine teacher, severity 1.2, 2/22 false); fiber04-cal-14 (majority teacher, severity .9, 1/23 false). Both actual physical truth patterns excluded despite in-class teacher before measurement error. Across all repeated policy arms 7,666 membership-conditional certificate entries were correct; zero false. They are not independent root trials. Even with zero failures, at least 59 IID issuing roots are needed for a one-sided 95% upper bound <=5%. At observed issuing fraction 14/64, naive planning expects approximately 270 total calibration roots to obtain 59 issuers, without guaranteeing that many or any pass. Actual two failed roots rule out treating mere sample expansion as a remedy. The nominal risk bound applies only to the specified generator mixture, not arbitrary deployment distributions. Calibration and development streams are disjoint; development is balanced stress strata rather than an IID risk cohort. No threshold was tuned after the calibration.

## EvalMath

Registered one primary accuracy comparison, alpha .05, scientific min 8 pp, target 15 pp, measurement 1 pp. Four random legal-edit sham pairs per development root, root max abs difference then 95/95 sample-max tolerance floor 31.25 pp. Balanced strata equal weights; independence assumption and AM-GM give the mixture sample-max coverage, not independent tokens. Random-choice shams are not fit-seed variability. At 80 planned independent confirmation roots approximate resolution 36.661 pp, no finite power estimate for target below floor. No future confirmation roots generated or sealed. Exact source-pinned preflight returned NO_POSITIVE_PILOT_SIGNAL, BLOCKED, strict exit 2. Stop scaling this contrast.

## Reproducibility and next decision

Source executed in CPU V8 isolate. Independent audit reconstructs the dictionary via separate truth-table enumeration, 12,260,000 root/map/dictionary fits, 46,080 certificate checks, and recounts 101,376 entries (77,760 matched one-bit edits, 23,616 unmatched no-ops) across 144 roots; source/qual labels and all held patterns checked, OMP ranking from stored coefficients checked. Fit coefficients, raw 5-NN, and floating-point physical geometry checked by source replay rather than independent implementation. Independent Python 3.13.5 checked both binomial upper bounds and ran pinned EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516, blob bc45006d675378ab963aae42dd3270939e25e150, SHA256 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602; local pilot and report checked SHA256 against remote bytes. No Lean, standalone Node cross-host replay, hosted CI or native full-head parity. Seeded pseudorandom simulations do not establish general population guarantees.

```sh
node experiment.cjs --test
node experiment.cjs --run > replay.json
cmp receipt.json replay.json
node audit.cjs receipt.json > replay-audit.json
cmp AUDIT.json replay-audit.json
sha256sum -c SHA256SUMS
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out replay-preflight.json
# expected strict exit 2
cmp PREFLIGHT.json replay-preflight.json
```

FIBER-05 proposal: shift from finite dictionary consensus to **local causal verification with a reachable-state uncertainty envelope**. Distinguish model-free verified edges from prediction of unqueried edges, measure how much coverage a bounded native forward-probe budget can purchase, and test a strong OMP-selected-query baseline at identical budget. Use continuous donor edits under norm/radius and full-head constraints on fresh CPU-trained recurrent roots. Register fit-seed, root and query budgets separately. Include calibration roots and stress out-of-class mechanisms; no deployment claim from class membership tests alone. Preserve OMP as full-coverage baseline. No GPU allocation or confirmation under current gate.
