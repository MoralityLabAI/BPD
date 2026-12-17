# TRN-04: structured belief/planning transport results

[Implementation CI](https://github.com/MoralityLabAI/BPD/actions/runs/47525600856), source `7f5a0497f9877a598a1c8e21a80d8c5777ea7765`, artifact 15934879092. All four implementation workflows succeeded. The [machine-readable record](PLANNING_RESULTS.json) contains the original summary, all dose-calibration root effects, and the independent offline audit summary. One 24-dimensional tied-attention teacher, 5,555 parameters after wrapping; 1,400 AdamW updates on 5,120 structured cases from 128 public contexts. The query weight uses 12 SVD-initialized TiedComponentLinear components. No trained behavioral factor fit or language-model claims.

## Competence

Broad action accuracy 256/256. Mean posterior TV 0.009831814. All represented action classes and all four stages pass. Discovery 64/64 and calibration 32/32 correct. Clean SAE probe calibration action accuracy 31/32 versus raw probe 28/32; belief RMSE .03670878 versus .05902246. SAE normalized reconstruction MSE .002240598, 25% inactive features. Finite decoded/native action sign agreement .734375 for component edits and .6171875 for matched random edits. These are observation/selection diagnostics.

## Dose selection

Rank two fixed. Source intervention L2 .05. Five registered relative residual radii evaluated on the same 8 calibration roots (32 directed donor panels each). Every active arm shares the minimum attainable L2, with no amplification; minimum retained requested fraction .5.

| Requested radius | Eligible panels | Coverage | Full donor probability gain (pp) |
|---:|---:|---:|---:|
| 0.05 | 32/32 | 100.000% | 0.00777 |
| 0.10 | 31/32 | 96.875% | 0.01930 |
| 0.20 | 26/32 | 81.250% | 0.05270 |
| 0.35 | 18/32 | 56.250% | 0.08010 |
| 0.50 | 8/32 | 25.000% | 0.07304 |

No radius reaches the registered full-donor reference +5 pp. The predeclared fallback picks the largest radius with >=80% coverage: .20. This is explicitly an unresolved diagnostic, not a qualified native mechanism. The basis fit and radius selection use separate root populations. Preserve the entire calibration ladder, including failed support panels.

## Fresh evaluation

16 fresh generator roots; 64 directed action-changing pairs (32 E2 and 32 E3). All clean recipient and donor action answers correct. E2 coverage 32/32, E3 coverage 18/32, combined 50/64 = 78.125%, below the calibration's 80% criterion. Separately all 32 same-action absent-permit panels fail common-dose support. Those zero-valued ITT rows do not establish collateral safety or belief transfer. Failed panels stay in the planned denominator and have no measured edit outcome.

| Arm | Donor action gain (pp) | Donor posterior TV improvement (pp) | Flips |
|---|---:|---:|---:|
| component_energy | 0.172838 | -0.011383 | 0/64 |
| joint_component | 0.166906 | -0.004946 | 0/64 |
| random_source_energy | 0.155623 | -0.003654 | 0/64 |
| joint_random_source | 0.117893 | -0.000975 | 0/64 |
| native_component | 0.111646 | -0.000872 | 0/64 |
| sae_probe | 0.080832 | -0.000187 | 0/64 |
| full_donor_reference | 0.053061 | 0.064970 | 0/64 |
| raw_probe | 0.037114 | -0.002850 | 0/64 |
| random_residual_1 | 0.008881 | 0.011919 | 0/64 |
| sham | 0.000000 | 0.000000 | 0/64 |
| random_residual_0 | -0.003379 | 0.046792 | 0/64 |

The joint component minus joint random-source primary difference is +0.0490134 pp, 15 positive and one negative root. E2 primary difference -0.0038761 pp; E3 +0.1019029 pp, with only 18/32 E3 eligible. The measured gains concern the counterfactual donor's action probability, not clean accuracy improvements. Component-energy selection descriptively leads the joint selector. Joint component posterior TV gain is slightly negative. No answer flips or observed corruptions occur in eligible panels. No inference about the absent-permit control is supported.

EvalMath returns REDESIGN_OR_PILOT_ONLY: no sealed confirmation, no 95/95 sham floor, and primary effect below .05 probability (5 pp). The observed worst exploratory sham is .0005377216 probability. The 16 root contrasts are within one checkpoint and one structured task grammar, not independent model fits. No confirmation population authorized.

## Archived logit and support audit

The two joint rank-two subspaces have principal cosines .993058 and .941768. On the 50 eligible main panels, the initial recipient-vs-donor logit margin averages 8.05485; donor margin increases by 1.34891 with the joint component span and 1.26044 with the equal-supervision random-source span. Component energy increases it by 1.51211, SAE-only by 1.04082 and the common-dose full donor reference by .67202. This is a substantial logit perturbation relative to TRN-03, with softmax saturation and remaining opposing margin; it does not transfer the exact belief. The eligible mean physical dose is 17.7011% of clean residual norm. Delivered active dose range .319357–.933563 L2; max vector error 2.40997e-7.

The weakest projection on 46 unsupported evaluation panels is raw probe in 40, SAE probe in five, and random residual 1 in one. This is a common-support bottleneck imposed by the all-arm matching contract. Do not select a subset of successful arms or silently amplify weak projections on these exposed cases.

## Independent replay

Archive SHA256 dece43000dfeabe74483ad59e5176fc6eb6c892416b2a15f0b5d9b19e80acac4, 379 members, 3383 trace/selection forwards excluding optimization and broad competence evaluation. Independent Python offline audit checked 50,568 items with zero mismatches, including 369 member hashes, all 96 raw source panels and 384 derived rows, 160 radius-calibration panels, 96 evaluation panels, and 1,815 executed donor-edit/sham arms. The auditor independently reconstructed exact rational posterior/action labels and structured observable hashes from the declared cases, checked split disjointness, every projection/dose gate, complete action and belief head deltas, ITT root effects, the fallback radius rule and preflight input. No new neural execution or factor refit was performed by the independent audit.

## Next experiment

Use prospectively registered fixed-radius, norm-controlled interventions on fresh contexts with a separate direction-only panel that does not depend on every competitor's donor projection support. Report a natural-support lane and an explicitly scaled-direction lane separately. Calibrate action logit-margin and posterior TV alongside full-head probability. Compare a one-token pulse with matched total physical dose across repeated invocations, and a last-token vs source-clue-position perturbation with actual causal state traces; re-reading untouched clue tokens during later attention is a plausible mechanism to test, not an established explanation. Require same-action controls to qualify before claiming selective planning. Preserve the full donor reference at its actual native displacement as a separate ceiling, rather than conflating it with its common-dose truncation. Test trained behavioral BPD factors against SVD initialization before attributing any gain to BPD training. No pretrained Inkling results or new competition entry; the plain coda/logit blend remains the required Phase 2 comparator.
