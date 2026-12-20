# Handoff • From premise changes to attention control

**Close the series as a reproducible development result.** The students can track reachability when both endpoints and physical row contents stay fixed and only the binding between keys and rows changes. Sharpening soft reads can restore performance when distractors take probability from a correctly ranked row. No experiment here establishes a transfer advantage specific to large-model activations, to an RLT schedule, or to query-specific temperature control.

For an exact lookup with unambiguous matching keys, retain a deterministic lookup as the structural ceiling. For a learned reader, compare against a scalar temperature and hard selection before adding a controller. Keep graph execution and natural-language interpretation as separate evaluations.

[Final report](README.md) · [Replay and failure log](REPLAY.md) · [Paired outcomes](receipts/effects.json) · [Distillfall pipeline](https://github.com/patrickdugan/Distillfall/blob/6b52c5e9097656d22e63bfbd8a4bbe5ca0962dc4/docs/CLUSTERED_KEYS.md)

## What the successive tests established

| Study | Shortcut or ambiguity removed | What survived the control |
|---|---|---|
| [01 · Matched paths](https://github.com/MoralityLabAI/BPD/tree/4f554f84d7088407e1c25fc5067632db4e61dfa1/mechinterp/bpd/experiments/matched_path_rlt01) | Swapping interior edges leaves the endpoint neighborhoods unchanged. | Patch-guided readers rose from 191/768 to 768/768 on fresh long paths after local warm-up. Uniform and shuffled targets still exposed the same two candidate rows and also reached the ceiling. |
| [02 · Hidden rows](https://github.com/MoralityLabAI/BPD/tree/7efbffdcc99c04b140be1c416a9559c1dd0299dc/mechinterp/bpd/experiments/hidden_path_rlt02) | All eight rows were eligible. Branches and merges required complete sets of reachable destinations. | All 80 students passed every development family. Even terminal-only training could learn the fixed relationship between a vertex and its row number. |
| [03 · Random keys](https://github.com/MoralityLabAI/BPD/tree/27e45022db17de4800428df86ae39cc745d12ea9/mechinterp/bpd/experiments/random_key_rlt03) | Fresh physical positions and vectors broke fixed addressing. | The position-only model passed zero families. For patch-guided readers with one common key offset, attention ranked every dense address correctly but solved just 44/768 families. Centering and normalization restored 768/768 in an exposed diagnostic. |
| [04 · Unequal clusters](README.md) | Multiple cluster directions and unequal loadings broke the algebraic cancellation in study 03. | On the shifted panel centering passed 651/1,024, the original reader 101, a learned constant 1,014 and dynamic control 1,015. Two rotations of those dynamic gains passed 1,014 and 1,015. |

Study scores do not form a single learning curve. The target, architecture, graph populations, count of eligible addresses and exposure changed. Use comparisons within a study for effect estimates.

## Theoretical lessons

### 1. A counterfactual can exclude a shortcut without identifying the algorithm

Let two views have identical visible features X and opposite labels for the same endpoint query. Any deterministic predictor of X alone returns the same answer on both. It scores exactly half on a balanced binary pair and cannot pass the joint test. Independent random guesses can occasionally pass a pair, so the impossibility is specific to deterministic rules or shared randomness.

The first study set X to the endpoint neighborhoods. The last two also held the full physical value table fixed and changed two keys. A key-blind deterministic reader cannot tell the cases apart. Success demonstrates use of information beyond X. An exact match followed by Boolean propagation is also sufficient. These tests cannot distinguish that implementation from every other successful algorithm.

### 2. The support of a training target is itself supervision

If the right row is always one of two, a uniform target on those two narrows the search from eight to two. Under a uniform prior and symmetric candidate generation that is log₂(8/2) = 2 bits of address information. The calculation illustrates the shortcut. Study 01 did not estimate mutual information. Randomizing weights inside the support preserves that information. The right null either exposes the same side information explicitly or removes it from every treatment. In 02 and 03, inference receives neither edited-row masks nor teacher prefixes.

### 3. Ranking and probability mass are separate properties

Write zₜ for the correct logit, β for the positive inverse temperature, and m for the margin over the strongest distractor. For eight rows, when m is positive,

    pₜ = 1 / (1 + Σⱼ≠ₜ exp(−β(zₜ − zⱼ)))
    pₜ ≥ 1 / (1 + 7 exp(−βm)).

A sufficient condition for at least 95% of the mass on the target is βm ≥ ln(133), about 4.89. A tiny positive margin is sufficient for perfect ranking. It does not imply a concentrated read. Scaling a fixed logit vector by a positive number preserves its ranking. If the intended row ranks below a rival, increasing β eventually concentrates mass on a wrong choice. A tie also stays tied. In these recurrent readers β changes the feedback into later visits, so later rankings can change even though the current ranking cannot.

### 4. Small routing errors can compound

For a binary destination vector vᵢ and its attention-weighted estimate, the largest absolute coordinate error is at most 1 − pᵢ, where pᵢ is the mass on the right row. For a true active set S, a soft frontier ŝ and an exact indicator s, triangle inequality gives a bound on incoming mass error before the learned classifier.

    max coordinate error ≤ ‖ŝ − s‖₁ + Σᵢ∈S (1 − pᵢ).

The bound uses values in [0,1]. It does not assume independent reads and does not guarantee a bit error. Downstream margins can absorb errors, and paths can merge. The final refinement uses step size one, so the last attention distribution supplies the relevant row estimate. Multiple active sources create more opportunities for contamination, while the next layer reuses an imperfect state.

A useful empirical check comes from hard routing. On the extreme patch panel, 701 of 1,024 family-seed combinations had at least one last-visit mistake at a truly active source. All 668 failed families were among them. The other 33 survived the mistake. This [post-result audit](receipts/audit.json) locates a failure boundary and does not identify a unique cause.

### 5. Global offsets, clusters and calibration require different controls

In 03 each similar key had the form a·uᵢ + b with a common offset b and positive scale a. Subtracting the layer mean cancels b exactly. Restoring vector length removes a. In 04, each key has a private component and a differently weighted group component. Subtracting one mean leaves residual directions. The reader can still rank most keys correctly while weak margins spread mass over several members of the same group.

For the shifted patch reader, dynamic gain raised the last correct-row probability from 61.3% to 99.5%. Almost all the task improvement was reproducible with one learned constant. Rotating gains preserves their distribution and visit timing while breaking their correspondence with the local query. That intervention is more informative about conditional control than comparing only with gain one. It does not remove the shared visit schedule.

### 6. A useful teacher measurement need not reveal a transferred mechanism

Study 02's FLAN patch labels found 96/128 training addresses and input edits found 92/128. Both voted for the correct row most often for each source ID. Even a learner that averages noisy votes could recover this rule. The instrument measured a response to an internal intervention, while the student received only an address label. A student matching the teacher's output does not establish a matching internal circuit. A stronger claim would require an advantage over information-matched input and oracle controls and a prospectively specified paired intervention on the student.

## Transfer boundaries and lineage

The early philosophy exercise asked whether intermediate premises mattered. This series addresses that question on explicit typed graphs. The GRADER replay supplies parsed edges and a start vertex. The examiner's preference, answer key, natural-language parse and proof are outside that interface. Results on the structured version do not demonstrate that a language model can interpret a paraphrase, distinguish epistemic preference from truth or generalize to arbitrary graph algorithms.

- InkyMini contributed archived, verified [BLC-07 training responses](../blc07/hosted_results/README.md). Prior readers used 48 two-layer singleton paths. Study 04 inherits them through the frozen checkpoints.
- The internal-state instrument used local FLAN-T5-base. See [01 intervention capture](https://github.com/patrickdugan/Distillfall/blob/a2727407b30103bc1fec8fc866595d866309644e/docs/MATCHED_PATH_RLT.md), [02 all-row controls](https://github.com/patrickdugan/Distillfall/blob/ebd281b9455fc16bc37fc2cffdea6ce3e9b04ab0/docs/HIDDEN_PATHS.md), and [03 label transport](https://github.com/patrickdugan/Distillfall/blob/9f7a897ea41fff6b90c8587510142776252e8eb1/docs/RANDOM_KEYS.md). No InkyMini hidden-state access was inferred.
- [Coda](https://github.com/MoralityLabAI/LoopedTransformers/tree/ef866b0a05cc284c0456cd38f54e8f21152a9971/research_gym/inkling_coda_01) concerns permutation composition. [LoopedLens](https://github.com/MoralityLabAI/BPD/tree/18b225b28ee2f058ab0984e5384680b34538f0c7/LoopedLensChallenge/outputs/swl01) concerns staged action choices. [LoopTrace](https://github.com/MoralityLabAI/BPD/tree/5d985a1a0bc61d61233a9625165f7414d1aeef1c/Manifold/gym/looptrace07_native/lt07k_development) scores Sudoku predictions. Each has a different input interface, target and independent unit. These archives provide context. They supply no additional graph replications.

## Decision record for the next owner

Keep the whole-family scorer, the input-edit baseline, the terminal-only baseline and the gain-reassignment control. Retain soft mass and active-source rank measurements alongside accuracy. Use the [replay guide](REPLAY.md) to recover the exact reader inventory. Treat all existing panels and all chart selections as exposed.

There is no outstanding training or release job. No model was promoted or merged, and no scientific confirmation set was used. Reopen the adaptive-control claim only if a new task gives a concrete reason that different queries need different gains, with credible costs for overconfidence and underconfidence. Freeze a strong fixed or visit-only comparator, uncertainty thresholds and an independent population before observing that readout. A larger rerun of the saturated comparison alone would not resolve the mechanism.
