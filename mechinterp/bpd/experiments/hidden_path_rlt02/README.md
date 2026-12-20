# Hidden paths 02 — all-row distillation on branching graphs

**All 80 students recovered every reachable set on the 320 development families, including the models trained only on final answers.** The teacher labels helped the initial address lookup relative to uniform or shuffled supervision. After full-graph training, the shared representation and task supervision were sufficient for every treatment to reach the ceiling. These measurements do not identify a teacher-specific advantage in reasoning transfer.

[Protocol](PROTOCOL.md) · [Reproduction](REPLAY.md) · [Aggregate scores](receipts/scores.csv) · [Every fit](receipts/seeds.csv) · [Paired effects](receipts/effects.json) · [Prior experiment](../matched_path_rlt01/README.md) · [Distillfall pipeline](https://github.com/patrickdugan/Distillfall/blob/ebd281b9455fc16bc37fc2cffdea6ce3e9b04ab0/docs/HIDDEN_PATHS.md) · [Teacher captures](https://github.com/patrickdugan/Distillfall/tree/ebd281b9455fc16bc37fc2cffdea6ce3e9b04ab0/runs/hidden-path-rlt-02/teacher)

## How the task changed

In study 01 the two candidate rows revealed that one of them was the desired address. In study 02 the warm-up asks for an address among **all eight rows** on completely separate lookup probes. No graph edits or candidate pairs are used to construct those labels. Each graph forward pass receives only the ordered adjacency layers and the start ID. Graph variants are sampled independently during training. There is no paired-view input, row mask, edited layer, requested terminal, injected current node or proof at inference.

Each family contains the original, an answer-flipping view and an off-path control. The first and last layers are identical across all three. The two edits each rewire two edges in the same interior layer, preserve every in-degree and out-degree and change four binary adjacency entries. One edited source is reachable in the flip. Neither edited source is reachable in the control. Every graph contains a reached vertex with two successors and a reached vertex with two distinct active predecessors. The off-path edit leaves the entire sequence of reachable sets unchanged.

Here is the first six-layer family, `long-481651-0`. Start at vertex 5. Reachability refers to a specified source and destination, with separate vertices in each layer.

| View | After four layers | After five layers | Final reachable set |
|---|---|---|---|
| Original | 0, 2, 4, 6 | 0, 1, 3, 4, 5 | 0, 2, **3**, 4, 5, 6 |
| Answer flips | 0, 2, 4, 6 | 0, 1, 2, 3, 5 | 0, 2, 4, 5, 6, **7** |
| Off-path edit | 0, 2, 4, 6 | 0, 1, 3, 4, 5 | 0, 2, **3**, 4, 5, 6 |

Asking about 3 and 7 in both the original and the flip gives four balanced questions. Any deterministic endpoint-only rule must give the same answer across each pair, so it gets two right and cannot pass a complete family. A reader restricted to a single route also fails the complete-set test because each graph ends at two to six reachable destinations. The [fixed smallest-neighbor walk](receipts/single.csv) passed zero of 320 families. These controls establish the need for intermediate information and multiple destinations. They cannot identify how a learned reader represents that information.

## From teacher responses to addresses

Distillfall probes frozen FLAN-T5-base on 128 balanced training tables and 64 random calibration tables. Each table supplies a query and eight values. At every row separately, the instrument changes one input value, then rotates its original residual after encoder block six toward the donor value. All eight interventions within a table have the same Euclidean displacement, bounded by 0.65 times the smallest receiver radius and the shortest donor chord. The [delivery receipt](receipts/teacher.json) records zero maximum identity error across the full 32,128-token head, and less than 0.00000002 maximum relative error for both displacement and radius.

The selected row has the largest increase in new-minus-old value probability among eight digit answers. Patches recovered the query address on 96/128 training tables and input replacements on 92/128. They disagreed on 29. Both selected the correct row most often for each of the eight source IDs. A student can learn this simple identity rule by averaging noisy labels. Calibration address hits were 52/64 and 49/64. The teacher itself answered only 16/64 original calibration lookups correctly. Relative to the queried replacement, interventions converted 11 wrong decisions to correct and displaced none of the 11 initially correct decisions.

The average queried-row advantage over another row was 11.62 percentage points. Two random other rows yielded a 95th percentile upper tolerance bound of 32.44 points at 95% confidence across 64 independent calibration tables. Estimated resolution was 36.09 points. The [calibration preflight](receipts/calibration-preflight.json) returned `TARGET_BELOW_EFFECT_FLOOR`. A point estimate of sensitivity alone cannot establish the proposed mechanism.

## What the students learned

The 1,009-parameter recurrent reader learns a source-to-row attention matrix, refines the read three times using the same weights and uses a shared nonlinear classifier to turn incoming mass into membership probabilities. These probabilities drive the next hop. The task supplies vertex-indexed adjacency rows, layer order, a separate query for each possible source, and sum pooling. These choices give the model much of the structure of set propagation.

Each seed used 192 training families with four layers, plus 48 verified, archived InkyMini answers on two-layer BLC-07 examples. Local treatments used 80 address updates then 240 end-to-end graph updates. The two graph-only controls used 320 graph updates. An ordinary graph step used 72 individual views and four anchor examples. All eight seeds used matched initialization and graph draws across arms. Each local step drew 72 independent lookup examples with replacement. No teacher data from calibration entered model fitting.

| Training target | First-read addresses at update 80 /64 | At update 320 /64 | Complete six-layer families /1,024 |
|---|---:|---:|---:|
| Activation patches, RLT | 61 | 64 | 1,024 |
| Input edits, RLT | 57 | 64 | 1,024 |
| Shuffled patches 1, RLT | 10 | 64 | 1,024 |
| Shuffled patches 2, RLT | 8 | 64 | 1,024 |
| Uniform over all rows, RLT | 9 | 64 | 1,024 |
| Verified source, RLT | 64 | 64 | 1,024 |
| Final answers only, RLT | 59 | 64 | 1,024 |
| Verified traces, RLT | 61 | 64 | 1,024 |
| Activation patches, direct loop | 61 | 64 | 1,024 |
| Activation patches, damped loop | 61 | 64 | 1,024 |

The 64 address decisions are eight source IDs repeated across eight seeds. They are a descriptive readout of the first attention matrix. At update 80 the two graph-only controls have already had access to full tasks, so these scores do not measure equal full-task sample efficiency.

Each seed in every treatment also passed 96/96 new four-layer families and 96/96 dense six-layer families. Dense layers use five branching rows and sample first destinations with replacement, allowing vertices with no incoming edge. The ordinary layers start with a permutation and add three branches. Every predicted intermediate set was correct in all three views. At test time the student needed no explicit current frontier.

All ten treatments passed 72/72 structured GRADER-01 rewiring families per seed. The evaluator supplies the parsed partial function as a table repeated for three steps, with missing links sent to a sink. It asks whether the final set contains the requested target for both truth conditions and both wordings. This exposed test measures graph execution. It does not measure the ability to parse a philosophy question or distinguish paraphrases in text.

## What this experiment can resolve

The two planned contrasts were patch RLT minus input RLT and patch RLT minus the average of the two shuffled RLTs. Both effects were exactly zero, with 128 tied families, zero wins or losses, marginal 20,000-draw graph bootstrap intervals [0, 0] and Holm-adjusted sign p-values of 1. The intervals reflect a saturated empirical sample. They give no equivalence guarantee on a new population. The independent unit for these effects is one six-layer graph family conditional on the fits. Eight seeds share one training corpus. The 1,024 scores reuse the same 128 families and their 384 distinct views.

The planned scientific minimum was eight points and the target twelve. The 95/95 upper bound on shuffle-to-shuffle variation was zero over 128 families. Score resolution was 12.5 and 6.25 points, giving effective floors of 12.5 and eight points. Both [input](receipts/input-preflight.json) and [shuffle](receipts/shuffle-preflight.json) preflights returned `NO_POSITIVE_PILOT_SIGNAL`. No 80% power projection is warranted. These are public development results from a follow-up selected after study 01. No sealed readout was touched.

All 80 fits were trained twice, with identical bytes for 251 output files. An independent NumPy forward pass matched all 3,870,720 binary predictions including intermediate states and the exam. The graph explorer was checked against all 240 model-panel totals. Six BPD regression tests and 43 Distillfall tests passed locally.

The next useful distinction is whether a teacher can resolve an unfamiliar source-to-row mapping. Randomize source keys independently within each graph and require reading the keys from the input. A fixed identity matrix would then fail. A new pilot should measure transfer under a fixed, limited budget and retain the equal-information input-edit control.
