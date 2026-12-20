# Clustered keys 04 — does a reader need adaptive attention?

**Stronger attention largely repaired the shifted-key failures. Knowing which rows to sharpen added one complete case over a learned constant across 1,024 graph-seed combinations.** A fixed gain of 16 and a discrete read each did slightly better on this panel. The prespecified tests did not resolve a distinct benefit from dynamic control.

[Series handoff and theory](HANDOFF.md) · [Frozen design](PROTOCOL.md) · [Replay](REPLAY.md) · [Distillfall](https://github.com/patrickdugan/Distillfall/blob/6b52c5e9097656d22e63bfbd8a4bbe5ca0962dc4/docs/CLUSTERED_KEYS.md) · [Totals](receipts/scores.csv) · [Every seed](receipts/seeds.csv)

## Intervention

We froze the final 24 RLTs from [study 03](../random_key_rlt03/README.md). Eight were warmed up on FLAN-T5-base activation-patch labels, eight on input-edit labels, and eight saw terminal answers throughout. We trained two controllers for each reader. A single learned gain applies to every lookup. The adaptive controller computes a gain for every query at every visit from the gap between its two largest unscaled logits, their full distribution's normalized entropy and the zero-based visit index. Both multiply the attention logits before softmax. Both started at 2, were bounded between 1 and 16 and had 160 Adam updates at learning rate 0.04 on identical batches of 64 fresh layouts. Only the final destination sets supervised this stage. No new teacher calls or changes to the reader weights were needed.

A family comprises an original graph, a key swap that changes reachability and an equal-sized off-path swap that preserves the trace. Each graph branches and merges along reachable paths. The three physical tables, query vectors, start and endpoint layers are identical. Exactly two stored keys at an interior layer change under either edit. Correctness requires **all 24 terminal bits** across the three views. Trace requires every intermediate set too.

Each layer randomly divides the eight keys into groups of 3, 3 and 2. A key is a mixture of a private unit axis and its group's unit axis, scaled to length √24. With shared squared loadings r and s, within-group cosine is √(rs) and cross-group cosine is zero. At the edited layer both exchanges cross groups so their squared displacements are both 96. This conditioning limits generalization to other types of edits. The competing keys elsewhere in a read still include similar within-group neighbors.

Training used 192 fresh four-layer families with independently varying loadings between .10 and .75. The same 128 new six-layer families, bases, slot orders, cluster assignments and loading quantiles were evaluated with zero, training-range, shifted [.55, .89] and extreme [.86, .98] loadings. The 96 dense six-layer families use shifted keys. These are independent of the prior 02/03 graph banks. No panel was sealed.

## Results for the patch-trained readers

| Setting | Shifted /1,024 | Extreme /1,024 | Dense shifted /768 |
|---|---:|---:|---:|
| Original gain 1 | 101 | 0 | 75 |
| Center and normalize, gain 1 | 651 | 1 | 410 |
| Fixed gain 4 | 1,009 | 51 | 762 |
| Fixed gain 16 | 1,016 | 325 | 764 |
| Learned constant | 1,014 | 122 | 763 |
| Adaptive | 1,015 | 212 | 763 |
| Constant using average training gain | 1,014 | 228 | 763 |
| Adaptive gains rotated by one query | 1,014 | 221 | 763 |
| Adaptive gains rotated by five queries | 1,015 | 222 | 763 |
| Hard top choice from learned scores | 1,017 | 356 | 764 |

The adaptive reader passed all 1,024 orthogonal cases and all 1,024 training-range cases. On shifted keys its mean gain rose from 4.82 at visit one to 9.33 at visit three. First-visit mean correct-row mass rose from 61.6% unregulated to 97.0% with the controller. At the last visit it rose from 61.3% to 99.5%. Last-visit row hits actually fell slightly, from 147,415 to 147,408 of 147,456. A read can assign too much weight to incorrect rows even when the top row is right.

Both rotation controls replay the exact sequence of realized gain multisets from the adaptive pass, reassigned along the source dimension within every example, layer and visit. They preserve the overall visit schedule. Their results leave open whether a global visit schedule would be enough. On extreme keys the adaptive controller beat the learned constant by 90 cases but lost to both rotations and the training-average constant. The extreme result does not isolate the value of conditioning on the local query.

## Transfer across training histories

| Reader history | Shifted adaptive /1,024 | Extreme adaptive /1,024 | Extreme hard /1,024 | Dense adaptive /768 | Structured exam adaptive /576 |
|---|---:|---:|---:|---:|---:|
| Activation labels | 1,015 | 212 | 356 | 763 | 576 |
| Input edits | 1,019 | 203 | 363 | 765 | 575 |
| Terminal answers | 1,024 | 643 | 819 | 768 | 576 |

The terminal-only history had 80 more full-graph updates in study 03 than either warm-up treatment. These differences describe the resulting readers. They cannot establish that activation labels caused poorer transfer. The earlier [GRADER-01 exam](receipts/exam.csv) reuses 72 public paths, four decisions per path, eight seeds and a pre-parsed graph interface. The patch reader went from 31/576 at gain 1 to 576/576 under either learned controller. No language understanding was measured by this task.

## Uncertainty and evidence class

We fixed two primary contrasts on shifted ordinary six-layer families using the patch readers. Each has 128 independent development graph families conditional on the fits, 384 views and 1,024 family-seed combinations. Shared training sets, the eight initialization seeds, key layouts and layer reads do not multiply the graph count.

| Adaptive minus | Difference in percentage points | Marginal 95% graph bootstrap interval | Wins / ties / losses | Holm p |
|---|---:|---:|---:|---:|
| Learned constant | +0.098 | [0, 0.293] | 1 / 127 / 0 | 1 |
| Mean of both rotations | +0.049 | [0, 0.146] | 1 / 127 / 0 | 1 |

[Effects](receipts/effects.json) use 20,000 paired graph draws and two-sided exact signs with family alpha .05. Only seed 91 supplied the constant contrast and only seed 19 the rotation contrast. The scientific minimum was eight points with target twelve. The 95th-percentile upper tolerance bound at 95% confidence from the paired rotation difference was zero across 128 roots, with order statistic 126. This does not mean the two rotations agreed everywhere. Measurement increments were 12.5 and 6.25 points, giving effective floors of 12.5 and eight points.

[EvalMath on the learned constant](receipts/scalar-preflight.json) estimated resolution at 12.80 points and returned TARGET_BELOW_EFFECT_FLOOR with no 80% projection. [The rotation comparison](receipts/roll-preflight.json) estimated 8.15 points and returned PILOT_EFFECT_BELOW_FLOOR. Its nominal six-root projection for the hypothetical target does not overcome the observed weak signal. These are power-limited development results. No equivalence, promotion or confirmation is claimed.

## Reproducibility

The clean CPU replay reproduced all weights, losses, predictions and scores byte for byte. A separate NumPy forward implementation agreed on every complete-case and full-trace outcome. Two of 22,671,360 intermediate and terminal membership bits and one last-visit address count differed near floating-point ties in the extreme rotation controls. [The audit](receipts/audit.json) retains the logits and indices. Four BPD tests and 47 Distillfall tests passed locally.
