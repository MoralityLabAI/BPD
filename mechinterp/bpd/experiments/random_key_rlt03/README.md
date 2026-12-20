# Random keys 03 — can a student follow moving rows?

**The readers learned to follow the keys, but activation supervision had no measurable edge over input edits at the planned checkpoint.** On the difficult panel, the patch reader still chose the correct row every time. It gave too much weight to the other seven rows to propagate the correct set of destinations reliably.

[Design](PROTOCOL.md) · [Scores](receipts/scores.csv) · [All seeds](receipts/seeds.csv) · [Exploratory intervention](DIAGNOSTIC.md) · [Replay](REPLAY.md) · [Distillfall runner](https://github.com/patrickdugan/Distillfall/blob/9f7a897ea41fff6b90c8587510142776252e8eb1/docs/RANDOM_KEYS.md)

## What the reader can see

In [study 02](../hidden_path_rlt02/README.md) source 3 was always in slot 3. Here each layer has a fresh random vector for every source and an independent random order of the eight slots. The student sees a query vector for each logical source, a vector on each stored row, its destination bits, and the start vertex. It learns a bilinear matching rule and a positional bias. At each layer three attention updates read sets of destinations. A shared neural classifier turns incoming mass into the next soft membership vector. Supplying layered tables, matching vectors and sum pooling gives it substantial structure. An exact nearest-key algorithm can solve the lookup.

All three test views have byte-identical physical destination arrays, query vectors and start. Only two slot keys at one interior layer exchange places. The causal swap changes one terminal destination, the matched sham preserves every intermediate set, and both preserve all degrees and endpoint neighborhoods. Each graph has live branching and merging. Vector length is √24. The squared displacement summed over both keys is 96 for orthogonal codes, 48 for codes with pairwise cosine 0.5. The causal and sham dose agree within each family.

A position-only rule must predict the same outputs for the three views, so it cannot pass a family. It got exactly 50% of the balanced binary questions. Success requires all eight terminal bits correct on all three views. The trace score additionally checks every intermediate layer. A new assignment of both vectors and slots to the same six-layer families tested sensitivity to the encoding.

## Training and planned comparison

The [Distillfall source](https://github.com/patrickdugan/Distillfall/tree/9f7a897ea41fff6b90c8587510142776252e8eb1/runs/hidden-path-rlt-02/teacher) provides frozen FLAN-T5-base interventions from the previous study. These address labels were measured on ordinary tables. The training code maps each noisy teacher label to its current physical slot. The teacher itself never solved the new randomized graphs. Only the 128 training probes were used for fitting. The original 64 calibration probes were excluded. Study 02's mean intervention signal was below its sham floor.

There were 192 four-layer training families and 48 verified, archived InkyMini singleton-path responses. Each graph update sampled 72 views and four anchors. Each local update sampled 72 separately rekeyed probes. Local treatments used 80 local updates, then 240 graph updates. Terminal, trace and position controls used 320 graph updates. Direct and damped loops used the same patch labels and data as the RLT. All models started from scratch. Timing comparisons with graph-only controls reflect differing graph exposure.

Each ordinary six-layer column counts 128 new graph families across eight matched seeds. The dense column counts 96 different families across the same seeds. The primary readout was fixed at **update 160** before training.

| Target and schedule | 120 /1,024 | 160 /1,024 | 320 /1,024 | Dense, similar keys at 320 /768 |
|---|---:|---:|---:|---:|
| Activation patch RLT | 118 | 1,024 | 1,024 | 44 |
| Input edit RLT | 59 | 1,024 | 1,024 | 37 |
| Shuffled patch 1 | 0 | 0 | 707 | 67 |
| Shuffled patch 2 | 0 | 0 | 1,024 | 175 |
| Uniform | 0 | 154 | 1,024 | 665 |
| Verified address | 568 | 1,024 | 1,024 | 99 |
| Terminal only | 1,024 | 1,024 | 1,024 | 661 |
| Verified traces | 1,024 | 1,024 | 1,024 | 409 |
| Patch direct | 100 | 1,024 | 1,024 | 46 |
| Patch damped | 118 | 1,024 | 1,024 | 44 |
| Position only | 0 | 0 | 0 | 0 |

The patch RLT passed all 1,024 ordinary six-layer cases with exact traces under both assignments at update 320. It passed all 768 four-layer cases and 576/576 structured GRADER-01 families. Each exam case requires four decisions, including both wordings. The text was pre-parsed into partial functions. These results test structured execution and do not measure language parsing or general philosophical reasoning.

## Why similar keys hurt

The planned dense panel changed both the graph topology and key similarity. After seeing the result we [crossed both factors](receipts/diagnostic.csv) on frozen update-320 weights. Each column below reuses the same graphs and underlying random basis. The last column subtracts the mean of the eight vectors at each layer and normalizes each to length √24, separately on both sides of attention.

| Graphs and reader | Orthogonal keys | Similar keys | Similar keys after centering and normalization |
|---|---:|---:|---:|
| Ordinary, patch | 1,024/1,024 | 13/1,024 | 1,024/1,024 |
| Dense, patch | 768/768 | 44/768 | 768/768 |
| Ordinary, terminal only | 1,024/1,024 | 1,003/1,024 | 1,024/1,024 |
| Dense, terminal only | 768/768 | 661/768 | 768/768 |

The patch reader's top choice was correct on all 110,592 dense first reads, but the mean probability assigned to the right row fell from 89.9% to 53.4%. The terminal-only reader retained 77.3%. A correct argmax can coexist with a badly mixed soft read. The centering transform raised patch attention on the correct row to 94.1%. These similar keys use a single shared additive component and a common rescaling. Centering removes that component algebraically. This exploratory repair has no guarantee for other similarity structures. The next discriminating test would use unequal, clustered offsets with a frozen transform and unused graphs.

## Evidence limits

The [two registered comparisons](receipts/effects.json) used graph-level differences conditional on the eight fits. There were 128 independent families, 384 views and 1,024 family-seed combinations. The act of repeating a graph across seeds, encodings, visits or views provides no new independent graph. Both contrasts used the same training corpus. There were no discarded fits.

- Patch minus input was zero, with 128 ties, Holm-adjusted two-sided sign p = 1 and a 20,000-draw marginal graph bootstrap interval of [0, 0]. [EvalMath](receipts/input-preflight.json) found no positive signal and no usable 80% power estimate. Saturation cannot demonstrate equivalence.
- Patch minus the two-shuffle mean was +100 percentage points, with 128 wins, adjusted p ≈ 1.18 × 10⁻³⁸ and a bootstrap interval of [100, 100] points. The [planning report](receipts/shuffle-preflight.json) returned SEAL_FRESH_CONFIRMATION, with an eight-point estimated resolution and a nominal six-root projection driven by zero observed variance. That extreme projection cannot establish out-of-sample power. Both shuffles failed every complete case at the planned checkpoint. Their later scores diverged.

The scientific minimum was eight points, target twelve, with family alpha .05. The empirical 95th percentile upper tolerance bound at 95% confidence for the shuffle difference was zero across the 128 roots. Effective floors including measurement increments were 12.5 points for input and eight for shuffles. These are exposed development outcomes. Neither gate authorizes confirmation, and no sealed sample was opened. The strong shuffle contrast shows that the choice of warm-up labels matters at this budget. The input and graph-only results leave the unique benefit of internal activations unresolved.
