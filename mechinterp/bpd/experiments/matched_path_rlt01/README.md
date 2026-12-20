# Matched paths and read localization in a recurrent Transformer

**Teaching one lookup before training on whole graphs made all eight seeds reliable on this gym. The experiment could not isolate a benefit from the large model's internal states.** A uniform target on the two changed rows and a shuffled response control both reached the same ceiling. All tests used public development data. The result applies to an explicitly layered permutation reader.

[Primary protocol](PROTOCOL.md) · [Exploratory localization](SUPPLEMENT.md) · [Warm-up design](WARMUP.md) · [Offline replay](REPLAY.md) · [Distillfall teacher pipeline](https://github.com/patrickdugan/Distillfall/blob/a2727407b30103bc1fec8fc866595d866309644e/docs/MATCHED_PATH_RLT.md)

## What makes the endpoint shortcut fail?

Consider the first training graph. At start vertex 0 the paths through three successive matchings are as follows. Vertices in different layers can share an integer label.

| Version | Actual path | Can 0 reach terminal 0? | Can 0 reach terminal 3? |
|---|---|---|---|
| Base | 0 → 0 → 7 → 0 | Yes | No |
| Causal edit | 0 → 0 → 0 → 3 | No | Yes |
| Off-path edit | 0 → 0 → 7 → 0 | Yes | No |

The first and last matchings are byte-identical across the three views, including every edge incident to either queried endpoint. Each intervening matching is a permutation, so all vertex degrees and all destination multisets agree. Only reachability between the specified endpoints changes. Every edit changes two entries at one interior layer, squared one-hot displacement 4. A function of the endpoint neighborhoods alone must predict the same answer in both versions. It gets exactly 50% on the balanced binary questions and cannot pass any complete group.

A complete case requires the right eight-way destination on the base graph, the on-path edit and the off-path edit. We also ask both binary questions on both versions. The two-swap task requires the correct destination for both a restoration and a diversion after a first break. It preserves the endpoints and changes four entries in each version. Each normal forward pass gets the visible permutation rows and the starting node. No edit identity or intermediate state enters the student. BLC-05's explicit donor replacement is a separate diagnostic.

## What transferred?

The study used 192 matched training groups of three or four layers, 48 independently checked forward, causal and nuisance responses from the [BLC-07 InkyMini archive](../blc07/hosted_results/README.md), and eight fit seeds. We used a 1,152-parameter tied attention reader with three refinement visits per hop. It learns the addressing and output maps. The architecture supplies the layer order and eight table values at each hop. It has a strong structural bias. No analytical pointer initialization was used.

### Original comparisons

Entries count complete cases pooled over eight fits, each measured on the same 96 graph families. The exposure budget was 320 updates of 76 presentations. Exact traces supervise the intermediate readout. The two response treatments align the student's change in local prediction probabilities with either the teacher's input-edit effect or its internal patch effect. All original, localization, schedule and shuffle results are in [scores.csv](receipts/scores.csv) and [seeds.csv](receipts/seeds.csv).

| RLT training target | Same depth /768 | Five or six layers /768 | Two swaps /768 | Unfiltered BLC-05 /768 |
|---|---:|---:|---:|---:|
| Repeated base | 5 | 1 | 7 | 1 |
| Matched graphs with final targets | 1 | 3 | 5 | 2 |
| Verified intermediate traces | 98 | 96 | 98 | 101 |
| Change in teacher output after input edits | 2 | 3 | 6 | 2 |
| Change in teacher output after activation patches | 2 | 0 | 5 | 0 |
| Shuffled response 1 | 1 | 1 | 3 | 3 |
| Shuffled response 2 | 2 | 3 | 2 | 4 |

Matched training gained 0.26 percentage points on long paths over repeating the base. The paired graph bootstrap interval was 0 to 0.65 points. Patch responses lost 0.39 points against input-edit responses, with interval −0.91 to 0 points. Both Holm-adjusted two-sided sign p-values are 0.50 across the two planned contrasts. A single seed, 19, supplied all 96 long-path successes for the trace RLT. The corresponding direct loop and damped trace readers also passed 96 cases. These results give no evidence of a remaining-time schedule advantage.

### What was distilled?

The [Distillfall measurements](https://github.com/patrickdugan/Distillfall/tree/a2727407b30103bc1fec8fc866595d866309644e/runs/matched-path-rlt-01/teacher) use frozen FLAN-T5-base. Its prompt supplies the correct prefix node and just the next table. The intervention rotates the two changed value-token residuals after encoder block six towards a donor. All three donor arms move the same absolute distance at each edited position and preserve receiver radius. All 352 unchanged-state checks had zero maximum discrepancy across the 32,128-token head. Maximum relative dose and radius errors were below 0.000001. The eight-way probabilities are conditional on the eight terminal tokens.

The teacher initially answered 14/64 calibration queries correctly. Relative to the changed target, patching corrected 11 locally wrong predictions and spoiled none. Its mean probability gain for the new destination over an off-path intervention was 5.06 points. The 95/95 sham bound from a second off-path intervention reached 35.27 points. [EvalMath](receipts/flan-preflight.json) returned `TARGET_BELOW_EFFECT_FLOOR`. This is measured local sensitivity with inadequate resolution for a mechanistic claim.

The exploratory target asks **which of the two changed source rows explains the response**. For each changed row subtract the effect on its old destination from that on its new one. Choose the higher score. This recovered the verified address in 168/192 training groups using internal patches and 169/192 using input edits. The targets differed on 11 groups. The patch-localized RLT passed 193/768 long cases, versus 282 for input localization, 290 for exact addresses, 94 for uniform support and 3 for shuffled localization. Two seeds supplied 190 of the 193 patch successes. These controls were added after inspecting training losses.

### Fresh evaluation after changing the curriculum

We next used the first 80 updates for single lookups from the supplied, verified current node. Each update presented all three versions of 24 roots and supervised the first attention read. The last 240 updates trained ordinary terminal answers on the full matched graph batches with anchors. At inference only the start and the graph were available. The number of full-graph presentations changed. This follow-up was designed after exposure to the first results.

| Training signal | Prior fits on fresh long paths /768 | With warm-up /768 | Fresh two-swap pairs after warm-up /768 |
|---|---:|---:|---:|
| Verified address, RLT | 289 | 768 | 768 |
| Uniform mass on the two edited rows, RLT | 95 | 768 | 768 |
| Input localization, RLT | 282 | 768 | 768 |
| Patch localization, RLT | 191 | 768 | 768 |
| Shuffled patch localization, RLT | 1 | 768 | 768 |
| Patch localization, direct | 193 | 768 | 768 |
| Patch localization, matched damping | 189 | 768 | 768 |

Every warmed reader also passed all fresh same-depth cases, every scored intermediate trace and every first-read address at the intervention layer. The results are [broken down by seed](receipts/warmup.csv). The warm-up supplies the actual query node and the set of two changed rows always contains that node. Even shuffling the teacher signal preserves this information. Learning to associate an input symbol with its own table address can explain the ceiling. We cannot attribute it to the teacher or to a particular recurrence schedule.

### Transfer to the earlier BPD philosophy exercise

We converted each of the 288 public [GRADER-01 rewired questions](receipts/exam.json) into a partial function, labeling symbols by first mention and routing missing outgoing edges to a sink. The network sees the same table three times from the query start. The final comparison asks whether the predicted node is the requested endpoint. It receives no proof, teacher step or truth value. The table encoder is specific to these questions with at most one outgoing edge per source. The exercise evaluates three-hop logic on structured inputs. It excludes language parsing and preference reporting.

The [original patch-localization RLT](receipts/exam-controls.csv) completed 144/576 path-seed combinations, with four correct decisions required across two truth settings and two wordings. The [warmed RLT](receipts/exam-warm.csv) completed 576/576. All warmed controls reached the same ceiling. An independent NumPy forward implementation agreed with PyTorch on all 55,296 original long-panel destination predictions. The earlier exercise is exposed.

## Evidence limits and next decision

The independent unit for task effects is a newly sampled graph family conditional on the fitted models. The eight seeds reflect training variability on a common corpus. The panels, wordings, edits and visits do not create additional independent replications. Across the original two contrasts we averaged within each of 96 public long-path families, resampled graphs 20,000 times and used Holm adjustment at family alpha .05. The scientific minimum was eight points with a twelve-point target. The empirical 95/95 sham bound and within-root measurement increment were each 12.5 points. Estimated resolvable effects were 13.06 and 13.19 points respectively. No 80% sample-size projection clears that floor. The [matched comparison](receipts/matched-vs-repeated-preflight.json) received `TARGET_BELOW_EFFECT_FLOOR` and the [patch comparison](receipts/patch-vs-input-preflight.json) received `NO_POSITIVE_PILOT_SIGNAL`. The independent 64-root [historical planning replay](receipts/historical-preflight.json) concerned BLC-05's original models.

The appropriate next experiment would hide the edited-row set from the localizer, vary which layers are relevant and test branches and merges on unseen graph structures. A useful teacher signal must beat matched input edits and a control with the same candidate information. No sealed evaluation was opened or authorized.
