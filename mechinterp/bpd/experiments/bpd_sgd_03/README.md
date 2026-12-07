# BPD-SGD-03 — Visit-42 endpoint gradients

**Status — draft protocol.** This is a CPU-only development pilot with a zero-worker confirmation budget. Its primary question is whether projecting the visit-42 gradient into the frozen BPD enrichment improves whole-board repair over full-site descent at the same physical dose, while preserving clean boards.

The bounded execution stopped at screening. The [execution report](RESULTS.md) records the synthetic passes, native deadline terminations, and the single independent gradient recovered.

SGD-02 built its directions from visit-7 loss and measured repair at visit 42. Its enriched edit repaired 2/7 and 0/7 wrong boards across the two fits and harmed 2/4 clean boards in each. Full-site descent repaired 2/7 and 3/7 with zero observed clean-board harms. SGD-03 changes the differentiation objective to the scored endpoint and holds the physical site, dose and enriched spans fixed. A direct comparison between early and endpoint gradients would require paired arms on the same roots. [SGD-02 results](https://github.com/MoralityLabAI/BPD/blob/a212ae9e6008e1f59b5961aabf57d00f03d4c8ef/mechinterp/bpd/experiments/bpd_sgd_02/RESULTS.md)

## Locked model and interventions

Use the frozen `gaoxin492` 7M Sudoku TRM, the B4 Stage 4 `bpd_ref` factors, the SGD-01 recurrent instrumentation and Windows Job Object supervisor. Lock the checkpoint, factor, instrumentation and supervisor hashes against the SGD-02 provenance. The only editable weight is `layers.0.o_proj.weight`. Use CPU FP32 with the math attention backend. [Inherited provenance](https://github.com/MoralityLabAI/BPD/blob/a212ae9e6008e1f59b5961aabf57d00f03d4c8ef/mechinterp/bpd/experiments/bpd_sgd_02/receipts/provenance.json)

Use both fixed rank-eight bases from SGD-02, in their original order. Read only the `basis` array from each direction archive. Verify each archive hash and the physical shape, rank, and Frobenius orthonormality of its basis. Both bases describe a visit-7 curvature enrichment. The pilot tests transfer of those spans to the visit-42 objective.

| SGD-03 gradient seed | SGD-02 basis seed | SHA-256 of inherited `directions.npz` |
| --- | --- | --- |
| 270301207 | 270201207 | `090eb039079d221734fce7a2f5f5936f1eeab942c8031e60781411d8e2674aa0` |
| 270302207 | 270202207 | `7ba4f4750d2e94d5aead7f2ee58c7ebb3ec7716747164597e49637fe2bcba6ec` |

For each fit seed, average three independent physical gradients of mean blank-cell digit cross entropy at visit 42. Differentiate one tied weight through all 42 visits, with gradients through the full high- and low-state trajectories. Compute each per-root gradient in FP32 and average in float64. Require all three gradients for each fit and freeze the mean `g` before scoring.

| Arm | Frozen physical edit |
| --- | --- |
| Full site | `−ρ g / ‖g‖F` |
| Enriched | `−ρ E(Eᵀg) / ‖Eᵀg‖₂`, with physical weight flattened in the inherited layout |
| No-op | Exact zero edit through the same instrumentation |

Fix `ρ = 0.005 ‖W‖F`. Apply each edit persistently from the first visit through visit 42. Each arm receives one forward per scored root at the same horizon. The sign comes from fit gradients before scoring. Record full and projected gradient norms, angle between edits, and predicted first-order loss change. A zero or nonfinite full gradient or a projected norm at or below `10⁻¹²‖g‖F` makes the affected arm unavailable. The registered dose is measured on the delivered FP32 weight change, with at most 0.2% relative error.

## Fresh development roots

Generate unique-solution boards with the existing generator. Seed each fixed slot with `BPD-SGD-03:{namespace}:{seed}:{index}`. Allow up to 60 construction attempts inside each slot. Record failed slots and retain their places in the order.

| Namespace | Seed | Ordered slots |
| --- | ---: | --- |
| Fit A | 270301207 | Three boards with 22, 23 and 24 clues |
| Fit B | 270302207 | Three boards with 22, 23 and 24 clues |
| Derivative audit | 270303207 | Two boards with 22 and 23 clues, assigned to A and B respectively |
| Screen | 270304207 | 32 boards alternating 22 and 23 clues |
| Assessment identity | 270305207 | An ID reserved for each screen slot before model evaluation |

Freeze the ordered manifest, generator hash, and puzzle and solution hashes before model execution. Reject identity or content overlap across fit, audit, and screen cohorts or against prior SGD-01 and SGD-02 receipts. Preserve all existing sealed splits, including ARG-03-N. Assessment uses the first eight baseline-incorrect and first eight baseline-correct boards in the frozen screen order. Retain the source-puzzle identity when assigning its assessment ID. Use clean visit-42 whole-board correctness as the only selection criterion. The minimum analyzable gate cohort is six wrong boards and eight clean boards. A shortfall yields descriptive results.

## Instrument gates and worker budget

Before native integration, test tied-weight differentiation and deliberate truncation on a synthetic recurrence, projected descent and its zero-gradient case, signed FP32 dose delivery, and the paired repair and harm gates. For native work, verify all asset and source pins, the parent parity receipts, and Job Object enforcement before use.

During screening, compare the clean implementation with the explicit zero edit at every visit. Require at most `10⁻⁵` maximum absolute difference on states, full logits and the halt head. Test the endpoint gradient on one fresh audit root per fit using both frozen unit directions. Compare the autodiff directional derivative at the unedited model with a centered finite difference at displacement `ε = 0.0005 ‖W‖F` in each direction. Require absolute error within the larger of 0.005 nats per unit Frobenius norm and 5% of the autodiff magnitude. The audit checks the derivative for both signs and leaves direction choice fixed. Require dose and no-op parity again during scoring. The no-op must reproduce every clean whole-board prediction.

| Worker allocation | Maximum |
| --- | ---: |
| Endpoint-gradient fits, one fresh board each | 6 |
| Fit reserves, one per fit for exact checkpointed recomputation of a failed slot | 2 |
| Clean screening and zero-edit parity, up to eight candidates per worker | 4 |
| Independent derivative audits | 2 |
| Matched scoring | 12 |
| Repair-side reserves for incomplete audits or scoring | 6 |
| **Total native workers** | **32** |
| **Confirmation workers** | **0** |

Use CPU and system RAM only, one CPU thread, a hard 6 GiB process-tree commit ceiling, and 25 seconds per native worker. Count failed launches, timeouts and retries against the allocation. Exact gradient checkpointing may recompute segments while preserving the full derivative. Record all unfinished units as missing. Include setup and controller CPU time where measurable, worker CPU and wall time, peak job commit, and every termination.

## Endpoints and decision

Freeze the complete assessment roster, source hashes, gradient and basis hashes, signed edit vectors, expected doses and scoring schedule before reading intervention outcomes. The independent unit is the source Sudoku root. Both fits reuse the same assessment roots as paired observations.

- **Repair.** Among baseline-incorrect roots, count an arm as successful only when all 81 cells are correct at visit 42. The primary contrast is enriched minus full-site repair. Report paired wins, reverse discordances and ties for each fit, and the root IDs that win under both fits.
- **Harm.** Among baseline-correct roots, count any newly incorrect board at visit 42. Report exact counts and denominators for both arms and the no-op.
- **Engineering advancement.** Require the minimum cohort, passed instrument gates, complete matched delivery including the no-op, at least two distinct enriched-over-full repairs on the same roots in both fits, zero reverse discordances in either fit, and zero clean-board harms from enrichment in either fit. On the target eight wrong roots, two paired wins correspond to a 25-point conditional repair gain.
- **Full-site viability.** Separately flag full-site descent as a candidate for further study if it repairs the same two or more wrong roots under both fits with zero clean-board harms under either fit and passes the instrument gates.

Record endpoint loss, correct-cell recovery and corruption, and recovery of blank cells that retain the same wrong digit with confidence of at least 0.9 at visits 21 and 42. These are secondary diagnostics. Report conditional repair and harm on the selected development cohorts. The two fits contribute one independent unit per shared source puzzle. A score failure or incomplete cohort leaves the advancement decision descriptive without imputing missing arms. Archive per-root outcomes, unrounded metrics, manifests, source and artifact hashes, raw physical gradients, worker receipts, and gate verdicts.

Any power decision follows the development gates and a separately registered matched-sham calibration. Keep EvalMath gated on observed paired effects and sham variation. A 95/95 sample-maximum sham bound requires at least 59 independent sham roots under the iid continuous assumption. Zero observed harms in this small cohort is an engineering gate. The confirmation budget remains zero.
