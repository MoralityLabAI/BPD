---
title: "Behavioral Parameter Decomposition as a Training Instrument"
subtitle: "Loop-resolved supervision, trajectory protection, and the DataGoblin architecture"
author: "MoralityLabAI research synthesis"
date: "11 December 2026 · Working paper v0.1"
---

# Abstract

Behavioral Parameter Decomposition (BPD) extends parameter decomposition to networks that reuse physical weights across recurrent visits. Recent experiments suggest that an atlas of component writes can guide where a model receives training credit, preserve behavior during sequential adaptation, and support targeted edits to a running state. We synthesize the native Jinn/Beast studies, recurrent-trajectory protection in GoblinBench, and the proposed DataGoblin Aleph architecture. In the HB02 development study, BPD-guided auxiliary training reached 89.63% preference-revision accuracy and 88.56% auxiliary reasoning, compared with 87.50% and 83.14% for matched-compute unguided training. In a separate five-seed local recurrent student, trajectory protection reduced Task-A forgetting from 0.3792 under sequential LoRA to 0.0008. These results motivate training over typed recurrent visits and explicit interfaces between reasoning and answering in Aleph. The architecture's published 1B configuration remains a design, and several competing explanations and failed development gates limit the causal and scaling claims. We propose a compute-matched program for testing whether BPD guidance improves compact models on verified tasks and research workflows.

**Keywords:** recurrent transformers; mechanistic interpretability; parameter decomposition; recurrent credit assignment; continual learning; compact language models.

# 1. Motivation and scope

A recurrent transformer runs part of its network more than once. Its parameter count can stay fixed as inference depth increases. A physical matrix may perform different work on its first and fourth visits because its input state, attention context and downstream sensitivity have changed. Training with an end-of-sequence loss alone can make it difficult to determine which visit learned a useful computation or which later visit destroyed it. The repeated applications also couple gradients: an update intended to fix one pass can alter every other pass that uses the same weights.

BPD's useful unit is therefore a physical parameter component together with its execution address. The research program has progressed from decomposition and interventions on frozen checkpoints to experiments that exploit loop-specific discoveries in training. The most informative studies are those that compare against equally supervised and equally costly alternatives. This paper uses publicly described research receipts [1–11], including their negative results, as a working synthesis rather than an independent reproduction. No new model training or protected evaluation was performed for this manuscript.

# 2. BPD and the recurrent computation graph

Let $h_t$ be the residual state at visit $t$, $x$ an input representation, and $C_\theta$ a weight-tied core. A generic looped model has the form

$$h_0=P(x),\qquad h_{t+1}=C_\theta(h_t,x,e_t),\qquad \hat y=D(h_T).$$

Here $e_t$ denotes optional visit or depth conditioning. A linear map within the core admits a decomposition

$$W_m=\sum_{c=1}^{k_m}u_{m,c}v_{m,c}^{\top}+E_m.$$

For the map's actual input $z_{m,t,i}$ at token or spatial location $i$, component $c$ reads a scalar and writes a vector:

$$a_{m,c,t,i}=v_{m,c}^{\top}z_{m,t,i},\quad w_{m,c,t,i}=u_{m,c}a_{m,c,t,i}.$$

The factor pair is tied across visits. Its write changes with state. The collection of factors, read/write events, downstream responses and context addresses constitutes a **weight-print atlas** in this synthesis. Residual $E_m$ accounts for decomposition error; reconstruction parity and the downstream behavioral effect must be measured separately. Factor indices alone have no canonical identity across seeds: permutation, rescaling and changes of basis require alignment or physical invariants. BPD v1 extends the single-pass VPD family to shared recurrent matrices [1].

![One physical parameter set, multiple execution addresses. The same rank-one factor writes into different states as the model revisits its core. Diagram is conceptual.](figures/fig1.png)

The atlas can be constructed from a frozen model using fit-only trajectories. A readout may decode a task variable while the native model never uses it. For example, a direction $q$ can encode a preference yet lie in the nullspace of the local task readout $R$, with $Rq\simeq0$. Even then later recurrent transitions may rotate that direction into an observable one. Locally, the final output perturbation from a small edit at visit $t$ is approximated by

$$\delta y\simeq J_D J_{T-1}\cdots J_t\,\delta h_t,$$

where $J_j=\partial C_\theta/\partial h_j$. A nullspace at one visit is not a global behavioral nullspace. A finite edit requires a full continuation, since the linearization may fail. A weight update $\delta\theta$ also enters through each tied visit; their Jacobian-transformed contributions sum. This is why final-state orthogonality alone may fail to preserve a skill during adaptation.

## 2.1. Interventions and evidence

Given an orthonormal basis $Q_t$ at a specified site and visit, a projection ablation removes the subspace, and a donor patch replaces its coordinates with those of a valid donor state $h_t^d$:

$$h'_t=(I-Q_tQ_t^\top)h_t,\qquad h'_t=h_t+Q_tQ_t^\top(h_t^d-h_t).$$

A component intervention acts instead on the scalar reads $a_{m,c,t,i}$ or their resulting writes. Those interventions need not agree with residual projection. Correct-item recovery, clean-item corruption, full-head parity, actual displacement, state radius, donor access and complete continuation provide a stronger contract than probe accuracy. Matching random, orthogonal, wrong-donor and shuffled-credit controls is especially important in recurrent networks, where extra computation and generic state drift can explain gains.

# 3. Turning a decomposition into a training signal

## 3.1. Pass-specific credit

In HB02 [2], the atlas identified visit 2 as a validation-selected bottleneck. The BPD-guided auxiliary arm allocated supervision at that visit, included hard cases and penultimate-state supervision, and encouraged subspace separation. A schematic objective is

$$\mathcal L=\mathcal L_{\mathrm{final}}+\lambda_c\mathcal L_{t_*}+\lambda_h\mathcal L_{\mathrm{hard}}+\lambda_p\mathcal L_{T-1}+\lambda_o\mathcal L_{\mathrm{orth}}.$$

This describes the recipe family; the exact loss definitions and coefficients belong to the experiment source. The choice of $t_*$ and all fitted directions must be frozen before fresh evaluation. The intervention atlas becomes a hypothesis about *where to send gradients*. An ordinary auxiliary head controls for added supervision; shuffled credit controls for the meaning of the selected visit. An orthogonality penalty encourages distinct representations but cannot guarantee independent causal mechanisms.

![BPD-assisted training cycle. Fit an atlas on training/validation roots, intervene and compare matched controls, choose a visit, train, then audit fresh roots. The loop returns a new checkpoint for a new fit-only atlas.](figures/fig2.png)

## 3.2. Protecting a trajectory during adaptation

A complementary strategy in GB-V5-03 [4] protects a reference trajectory when learning a new task. A simplified objective uses a per-visit projection $P_t$ and an optional output-distribution anchor:

$$\mathcal L_{\mathrm{new}}+\lambda\sum_t\omega_t\|P_t(h_t^\theta-h_t^{\mathrm{ref}})\|_2^2+\beta\mathcal L_{\mathrm{anchor}}.$$

The anchor is a KL term in the reported trajectory-protection arm. Reference states may come from unlabeled examples; computing or storing them still incurs cost. A projector at the final visit cannot see intermediate changes that cancel or amplify across later visits. Constraining all recurrent visits gives a more direct target for protecting an existing computation. Random all-visit protection was competitive in the reported study, so the distinctive value of a BPD-chosen basis requires a control that also matches the KL anchor and reference access.

## 3.3. Learned component dictionaries

BPD v2c [1] goes further, learning reads, writes and action coefficients from initialization in a small linear recurrent model: $W_a=I+\sum_c g_{a,c}u_cv_c^\top$. The objective combines transition and terminal rollout errors with group sparsity over action coefficients. This demonstrates a trainable reference dictionary with real gradients. Native transformer integration remains open. A practical next design is a small component-constrained residual adapter at selected typed visits, $h_{t+1}=C_\theta(h_t,x)+U_k f_k(U_k^\top h_t,e_t)$, where $U_k$ comes from fit-only discoveries. This is a proposed design family in this paper, with no claimed Aleph-scale result.

# 4. Evidence from native looped students

## 4.1. HB02: credit allocation and Jinn preference state

HB02 ran 28 Stage-1/2 native weight-tied Jinn LDT models, one smoke model and 33 decompositions over 10.42 hours on RTX 5080. The report contains 2,064,384 enforced tournament outcomes over 64 fresh independent development village worlds. These outcomes include repeated configurations and must not be treated as that many independent samples. The following training scores are reported in [2].

| Training arm | Preference revision | Auxiliary reasoning |
|:--|--:|--:|
| Standard supervised | 85.85% | 58.77% |
| Shuffled credit | 86.28% | 58.44% |
| Recurrent credit | 86.94% | 81.57% |
| Matched-compute unguided | 87.50% | 83.14% |
| BPD-guided auxiliary | **89.63%** | **88.56%** |

The incremental gains over matched-compute unguided training are +2.13 and +5.42 percentage points. Against shuffled credit, the auxiliary gain is +30.12 points. Both comparisons matter: most of the improvement over terminal supervision can already come from recurrent supervision, while the pass-specific recipe adds a smaller improvement over a stronger control.

![Measured HB02 development scores, redrawn from the report. Preference revision and auxiliary reasoning share a 0–100% scale.](figures/fig3.png)

Frozen-state interventions strengthen the training interpretation. The reported context-reset preference ablation showed a +38.28-point effect against matched shams (95% interval +32.81 to +43.36; Holm-adjusted p = 4.16e-17). The planner required a fresh confirmation seal. A rank-limited single-module component ablation caused zero flips; removal of obsolete preference produced −1.95 points with −14.06 points of collateral auxiliary change. These null and harmful interventions suggest distributed redundancy and the cost of deleting a direction shared by multiple functions.

HB03 [3] then studied frozen HB02 models. Rank-4 transport derived from BPD write directions and an authoritative preference store recovered 100% on two restoration experiments, with at most 2 points auxiliary change. The persistent village tournament reported context-loss preference revision rising from 37.5% to 100%, with adaptive stopping reducing CPU latency by 49.7%. These are development results, including only eight fresh village seasons in the latter experiment. Confirmation worlds were sealed without inference. Cross-owner and cross-seed transport are promising subjects for stronger tests; a privileged donor may otherwise smuggle the answer into an intervention.

The Jinn Village BPD-01 study [5] found a useful warning: a frozen small GRU encoded a preference parameter (linear $R^2=0.942$), but its representation was 96.8% orthogonal to the readout. Internal donor and steering arms had no positive pilot signal. A rank-one readout intervention improved a pilot yet missed the registered effect floor and had a strong wrong-world control. Decodability, causal effect, and deployable steering are separate evidence tiers.

## 4.2. GB-V5-03: recurrent skill retention

The five-seed local student in [4] had width 96, rank 8 and six visits. The report measures joint performance and Task-A forgetting after sequential adaptation (larger forgetting is worse). Results are on a local recurrent student rather than the deployed Inkling or Aleph model.

| Adaptation arm | Joint score | Task-A forgetting |
|:--|--:|--:|
| Sequential LoRA | 0.6935 | 0.3792 |
| Orthogonal gradient projection | 0.7073 | 0.4033 |
| Modular skill adapters | 0.7079 | 0.3492 |
| Final-visit BPD protection | 0.8246 | 0.0692 |
| Random all-visit protection | 0.8423 | 0.0733 |
| Recurrent trajectory + anchor | **0.8504** | **0.0008** |
| Labeled replay ceiling | 0.9950 | 0.0000 |

![Measured GB-V5-03 joint score versus forgetting. Lower forgetting and higher joint score are favorable. Labels distinguish the unlabeled trajectory method from the labeled replay ceiling.](figures/fig4.png)

Single-visit patching shifted a margin without decision flips. Patching visits 1–5 yielded 100% selective flips against four matched controls, but also 20% clean-item corruption, above the preregistered 15% limit. The report explicitly marks decision-level causal verification false. Joint protection is a promising engineering result; the experiment does not yet establish that the BPD basis itself is the indispensable ingredient. A width/rank/depth sweep reached 0.8802 joint at width 128 and depth six; depth eight degraded to 0.8257. More loops can hurt.

# 5. DataGoblin: a different execution schedule

DataGoblin is both a model-development program and a research harness. Aleph-1B is the proposed compact driver configuration. Loop Schedule Algebra (LSA) distinguishes physical block groups from the order in which they are executed. The published comparison [6] describes the following designs. A repeated group shares physical parameters across visits; the labels describe roles rather than a proof that those roles have been learned.

| Architecture | Execution schedule | Physical blocks | Default executed blocks |
|:--|:--|--:|--:|
| Inkling-2-Mini | $P_6 C_{12}^{3} D_6$ | 24 | 48/token |
| Basil-1B | $(P_2 C_5^r D_7)^{T_{\mathrm{denoise}}}$ | 14 | 29/denoise pass at $r=4$ |
| DG Aleph-1B (design) | $P_1(A_5 B_5)^r Y_2^s D_1$ | 14 | 24/token at $r=2,s=1$ |

![Loop schedule comparison. Identical colored blocks within a row denote shared physical groups; repeated boxes represent execution, not additional stored parameters. Basil has a second recurrence across denoising passes. Aleph is a proposed architecture.](figures/fig5.png)

Aleph's planned $999{,}352{,}320$ stored parameters include a tied vocabulary embedding/head, width 2048 and 16 query/4 KV heads (GQA). Its two reasoning groups $A$ and $B$ are distinct physical groups visited alternately. The answer group $Y$ has a separate repeat count. The design includes a visit/planned-depth clock, reasoning-state injection or RLT boundary interpolation, and soft answer-state carry into $Y$. At the default schedule, the nominal BF16 KV cost is $2\times24\times512\times2=49{,}152$ bytes per token (48 KiB), under the stated cache assumptions. Basil's documented step-indexed 29-slot MHA cache costs 232 KiB/token. Basil additionally has noisy tokens, a commitment mask and a latent loophole across denoising passes; its executed depth and latency are not comparable to autoregressive block counts without accounting for token/block generation and actual hardware.

## 5.1. What BPD changes for Aleph

In a single repeated core, a useful atlas typically indexes physical module, visit, token/site and behavior. Aleph's proposed address also specifies the typed group and the transition crossing: $\mathcal A=(g,r,\ell,i,\text{site},\text{task})$, where $g\in\{P,A,B,Y,D\}$. An A-to-B transition is a specific opportunity to test whether a partial reasoning state is read, refined, overwritten or ignored. A B-to-Y transition allows a different hypothesis: preserve the result of reasoning while learning a better answer rendering policy. These are testable role assignments; the group names alone establish no functional specialization.

A proposed training objective uses task loss, fit-selected visit credit, protected trajectory losses on existing skills, and a verifier-mediated compute cost. Separate weights and separate reference projectors can be chosen for A/B and Y. Because A and B each recur, the trajectory penalty still needs to cover repeated visits. Variable $r$ and $s$ must be evaluated jointly, including unfamiliar schedules, clean-state corruption and cost-matched fixed-depth baselines. Training on one fixed clock can yield a horizon-timed integrator instead of an iterative solver, as the Jinn study illustrates [5].

## 5.2. A research manager around the model

The broader DG concept places a compact driver inside an outer research loop. Given typed research state and a finite budget, the driver proposes an experiment, chooses a permitted worker or tool, receives a verifier-owned result, and revises its next decision. A proposed objective is verified utility gain minus charged compute and memory costs and invalid-action penalties. The model's internal loop, the outer loop that executes tools, and the training loop that updates weights are distinct clocks. A verifier may return a target for training without exposing sealed labels or granting execution authority.

![Two timescales in DataGoblin. Internal typed recurrent visits lead to a proposed action; the environment-owned verifier and authorization boundary control execution and update public typed research state. Outer feedback can become a training example only after custody checks.](figures/fig6.png)

HB02's external Beast controller accepted all legitimate actions and reported zero false accepts across 2,064,384 enforced outcomes, including context resets [2,7]. The raw model's critical false-accept rate reached 44.37% in a wide standard-supervised arm. The model can learn preferences and propose actions, but authoritative revocation and grant consumption belong to the external controller. These are fixture-level controller invariants, not a security guarantee for arbitrary deployments.

# 6. Transfer to research workflows and limits

GoblinBench supplies executable, verified workflows and training custody. GB-V5-03 [8] reported a spectral research planner achieving 87.5% planning accuracy and 2,316.3 verified jobs per million tokens versus base Inkling's 75.0% and 1,856.4. Native-tool apprenticeship on 21 disjoint training trajectories improved the spectral adapter to 27/32 on the public test, restored 32/32 loop-budget retention and preserved 24/24 retention. This involves tool-format training on Inkling, rather than a direct test of BPD-guided Aleph pretraining. Its relationship to the trajectory-protection study is a design motivation.

DG-META-02 [9] completed 672 small-model fits but found adaptive scheduling gains of just 0.126 percentage points in-family and 0.244 on the held-out permutation, against a provisional 5-point gate. Students were near chance; even the hindsight policy had little room to improve. BASIL-DG-01 [10] found that low verified teacher coverage made five curation selectors choose the same pool; the tiny byte-GRU student scored 5.86%, below a 7.81% majority control. Both results identify capability and data-coverage prerequisites. A sophisticated scheduler or projector cannot extract a useful training signal where verified examples or successful student behavior are absent.

The BPD research inventory spans hundreds of PRs [11]. This manuscript selects studies directly bearing on training, recurrent geometry, architecture and research-tool use. No production Aleph checkpoint is evaluated here. The current results justify targeted trials, with the following adjacent research lanes kept explicit.

## 6.1. Related training directions

**Latent prediction and step traces.** The recent BPD-JEPA exploratory threads reported a 5,720-parameter recurrent transformer on Boolean chains, where latent next-state prediction reached 98.68% at depth 16 versus 34.91% for step supervision. That result involved only two seeds. A subsequent shuffled pointer-graph pilot found learning highly sensitive to aligned query/key initialization; energy-matched ablations weakened the claim that a dominant singular direction carried a uniquely important computation. These figures are from prior research-thread summaries; their run bundles were not independently recovered for this paper. Treat them as pilot motivations for fitting a predictive latent objective at A/B transitions, including matched step supervision, initialization and variance controls.

**Weight-space updates and compact TRMs.** Theta asks whether a learned map can express useful local parameter changes in few coordinates. BPD asks which physical writes and execution sites affect behavior. A functional error metric should weight a parameter displacement by its induced output or trajectory change, e.g. $\delta w^\top F\delta w$ for a local sensitivity metric $F$. A PCA or gradient-based direction can be a strong comparator. The BPD-THETA-02 and -03 source protocols [13] register those controls, parameter and dose matching, and CPU engineering checks; they explicitly record zero scientific units in those protocol snapshots. A small TRM gym should establish reliable task learning before it attributes a benefit to a learned delta compiler. Parameter reconstruction error alone cannot establish behavioral fidelity.

**Distillation and research-agent training.** Teacher traces may supervise intermediate calculations, but the student must be evaluated on complete verified answers and retained skills. The architecture admits separate supervision of reasoning and answering groups. The failed Basil curation experiment is a reminder that inadequate teacher coverage invalidates many selector comparisons. GoblinBench demonstrates the additional importance of native tool-format training and a custody-aware verifier. A future DG study should independently vary trace labels, BPD pass credit and the typed architecture, then distinguish direct imitation from actual iterative improvement.

# 7. Proposed experimental program

The first native Aleph experiment should start with a compact, trainable surrogate implementing the actual A/B/Y schedule, then scale to the 1B configuration only after matched-control gates pass. Select independently generated training, validation and development roots, record all failures, and keep prospective confirmation roots sealed. Use exact task verification for pointer chase, Boolean repair, stateful storyworlds and research workflows. A root is an independent world or independently trained model as appropriate; multiple visits, tokens and perturbations are repeated measures.

The factorial comparison should include terminal supervision, generic deep supervision, validation-selected BPD credit, shuffled credit, final-visit protection, random all-visit protection and BPD all-visit protection. Match parameter counts, supervised tokens, update counts, discovery and reference access, KL anchors, and total training/measurement compute. Compare typed A/B/Y with a shared homogeneous core under the same physical parameter budget and effective FLOPs. Capture each visit's component writes and run dose-matched ablations, donor restoration and multi-visit patches with clean-item recovery/corruption. Include a held-out longer schedule, wrong-owner donors, cache/reset perturbations, and an independent verifier.

Primary endpoints should be verified task success, old-skill forgetting and verified utility per compute. Pre-register a meaningful minimum effect and tolerance for clean-item corruption. Use EvalMath's independent-root planning and matched-sham calibration before a confirmatory release; report intervals, root counts and selection exposure. Preserve a cost-matched fixed-depth policy as the strongest simple baseline. If random protection with the same KL anchor ties BPD, retain the engineering method and narrow the mechanistic claim. If the typed model does not learn the task, improve training data or initialization before comparing causal effects. If all controls pass, reproduce across independently trained roots and architectures before moving toward full-scale training.

# 8. Conclusion

The most defensible current advance is that recurrent computation can be supervised and protected at the level of the trajectory. BPD provides a structured vocabulary for discovering visits and writes worth testing. The evidence for specialized BPD directions is strongest when causal interventions succeed against physically matched controls and weaker when generic all-visit regularization or readout structure can explain the result. Aleph's typed groups and independently repeated answer stack offer a richer experimental surface for precisely these questions. Its utility as a research driver will depend on verified learning outcomes, budget-aware action selection, and external authority boundaries.

# References and provenance

Internal research receipts (commit-pinned wherever a study pin was verified; PRs are ongoing and may change):

1. MoralityLabAI/BPD. [BPD v1 baseline](https://github.com/MoralityLabAI/BPD/tree/6a7eca333f635c79b0f25f74d51c46c2fab9ea38); [v2c reference trainer](https://github.com/MoralityLabAI/BPD/blob/main/v2c/README.md). The latter is a moving main-branch source, read 11 December 2026.
2. [HB02 native Jinn/Beast report](https://github.com/MoralityLabAI/BPD/blob/1211494b87dc7b2109dbaf53219ecfb32579232b/research/harness_bpd/hb02/REPORT.md), BPD PR #350.
3. [HB03 preference transport and attractor geometry](https://github.com/MoralityLabAI/BPD/blob/1ae282ce2dff9093ba411060555820bef293807a/research/harness_bpd/hb03/REPORT.md), BPD PR #354.
4. [GB-V5-03 BPD trajectory protection](https://github.com/MoralityLabAI/BPD/commit/9624b24b2df7e5eb756dd6f0c2114f4c190973f7), [PR #357](https://github.com/MoralityLabAI/BPD/pull/357). Metrics come from the PR's reported study commit; its head subsequently differed at retrieval.
5. [JINN-VILLAGE-BPD-01](https://github.com/MoralityLabAI/BPD/blob/46c251053fc32ab6738ebbf35f673bf82c6063ef/mechinterp/bpd/experiments/jinn_village_bpd01/RESULTS.md), BPD PR #353.
6. [Basil / Inkling / Aleph architecture comparison](https://github.com/MoralityLabAI/DataGoblin/blob/850a90bf49c308821f6b0d967b1e35a7b73c155a/docs/basil_gauntlet_01/ARCHITECTURE.md), DataGoblin PR #328.
7. [Atomic Beast authorization boundary](https://github.com/MoralityLabAI/DataGoblin/blob/df94803d38fafbe855cad182e3cae224ace878b0/docs/hb02_harness_invariant_authorization.md), DataGoblin PR #330.
8. [GB-V5-03 research operator report](https://github.com/MoralityLabAI/DataGoblin/blob/254e4f7cd244a0aae5cd683d37cfce5b7eb14b7d/reports/goblinbench_v5_03/REPORT.md), DataGoblin PR #333.
9. [DG-META-02 RTX 3050 results](https://github.com/MoralityLabAI/DataGoblin/blob/2283e635ee17a5d03e9fd42acb8e5efb2273701b/docs/dg_meta02_3050_report.md), DataGoblin PR #323.
10. [BASIL-DG-01 CPU curation](https://github.com/MoralityLabAI/DataGoblin/tree/ec91877a81a739efb1f85bed9e3ebf8a6d17ceaf/research/basil_dg01), DataGoblin PR #326.
11. [BPD experiment and paper inventory](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory), BPD PR #347; [GoblinBench v5 inventory](https://github.com/MoralityLabAI/DataGoblin/blob/e1446e01d5221285f4f1d4111818a46f40f60eab/reports/goblinbench_v5/REPORT.md), DataGoblin PR #327.
12. Goodfire, [Interpreting language model parameters](https://www.goodfire.ai/research/interpreting-lm-parameters), VPD background as cited by the BPD repository. External literature was not independently surveyed for this version.
13. [BPD-THETA-02 functional reconstruction protocol](https://github.com/MoralityLabAI/BPD/tree/f1c0643560928f2f859a79f0de45b9b71df64fdb/research/bpd_foundations/theta02_functional); [BPD-THETA-03 circuit-local delta compiler engineering gym](https://github.com/MoralityLabAI/BPD/tree/d4552798674cc9135b3680bd2e645e1835557def/research/bpd_foundations/theta03_circuit_local).

**Evidence and disclosure.** Figures 1, 2, 5 and 6 are original explanatory schematics. Figures 3 and 4 transcribe the published development aggregates, not raw traces. The manuscript was composed from available repository reports, PR descriptions and previous research-thread context. No source checkpoint, sealed cohort, additional GPU workload or protected raw data was accessed. All experimental validation statuses remain those of their respective reports.
