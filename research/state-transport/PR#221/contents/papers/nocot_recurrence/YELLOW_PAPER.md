# Direct answers at the trained depth

*BPD yellow paper · 3 December 2026*\
*Trace compression and component selection in looped transformers*

**Abstract.** Can a transformer replace written reasoning steps with repeated use of its own weights? On three-hop graph questions, one progressively compressed student answered 62 of 64 new questions with a single token at its trained depth. A fourth visit erased 53 correct answers. Keeping the eight highest-ranked Behavioral Parameter Decomposition (BPD) components in one projection preserved 29 answers, one more than singular value decomposition (SVD) at the same rank. On Sudoku, two released models both benefited from carrying state, yet their rank-eight submodels solved zero boards. Recounting the individual digits shows how differently those submodels failed. The most reproducible training gain came on a separate task where a verifier supplied the intermediate states. These results establish that a student can internalize a short computation. Reliable training across seeds and economical isolation of that computation in a learned basis remain open problems.

## 1. What counts as a direct answer?

An input describes a permutation $f$ of eight nodes and supplies a starting node $q$. The target is $f^3(q)$. If the path is $2\to5\to1\to7$, a traced answer emits `5 1 7` and a direct answer emits `7`. In each forward pass, the same causal block processes the input $R$ times. At $R=3$, a direct answer costs three physical block visits. Generating three symbols takes three growing-prefix forwards and nine visits. Forcing two filler symbols before the answer gives the decoder those same nine visits without supplying the hop values. [Task implementation][slm] · [Experimental registration][registration]

Two seeds saw the same 2,048 training examples, 1,200 AdamW updates and batches of 32. The compute comparison matched the core matrix shapes, sequence length and visit count. All arms paid for the same cached teacher pass. The response-label comparison supervised one position per example. Progressive compression removed the earliest explicit hop every 400 updates. Qualification scored only the terminal token and required at least 32/64 correct in either direct or traced mode. Uniform chance is 8/64 and copying the query gives 16/64 on this bank. Each number in the last two columns is a **qualification** score out of 64, in the order **direct / traced**. [Training records][qualification]

| Training recipe | Response labels | Seed 151 | Seed 163 |
|:--------------------------|-----------:|-------:|-------:|
| Explicit trace, matched compute | 115,200 | 16 / 64 | 15 / 63 |
| Explicit trace, matched labels | 38,400 | 16 / 64 | 16 / 64 |
| Final answer only | 38,400 | 17 / 16 | 18 / 17 |
| Match teacher hidden states | 38,400 | 12 / 12 | 15 / 15 |
| Match permuted teacher states | 38,400 | 14 / 14 | 13 / 10 |
| Progressive compression, matched compute | 76,800 | 12 / 17 | **61 / 18** |
| Progressive compression, matched labels | 38,400 | 18 / 17 | 14 / 9 |

On the separate 64-graph development bank, the two compute-matched trace students each scored **64/64 traced** and **18/64 direct**. Fillers yielded **8/64** and **11/64**. At the same forward count, letting the student generate its learned hop symbols yielded many more correct endpoints. The first token of an ordinary trace was trained on the first hop, so its direct score also measures a change in the requested output. In the compressed condition, only seed 163 learned to emit the endpoint reliably. Neither seed did so under the one-label budget. [Development scores][cells]

## 2. When does the hidden state contain the answer?

Freeze the successful compressed checkpoint and change only the number of visits. With one, two, three and four visits, its direct scores were **18, 8, 62 and 9** on the same 64 graphs. Of the 46 graphs missed at the first visit, the third visit repaired 44 and spoiled none of the 18 successes. From visit three to four, **53 correct answers became wrong and zero wrong answers became correct**. Resetting the carried state before each repeat gave 18/64 at every depth. The third visit makes the endpoint readable on nearly every graph. A reset removes that gain, and continued iteration usually destroys it. These observations establish dependence on the carried state and the readout time. Which graph hop, if any, a single visit implements remains unknown. [Paired graph outcomes][observations] · [State and component interventions][factorial]

![Direct answers on 64 development graphs. Left, accuracy across tested depths for the dense and reset student. Right, accuracy at the trained depth after retaining eight components in one projection. The vertical line is the number of correct answers needed to match dense accuracy per core FLOP at rank eight.](depth-and-rank.png)

For an arm $a$, let $A_a(R)$ be the fraction of graphs correct at depth $R$. Define its recurrence gain $\Delta_a(R)=A_a(R)-A_a(1)$ and its interaction with the dense model $I_a(R)=\Delta_a(R)-\Delta_{\rm dense}(R)$. Comparing identical graphs cancels their baseline difficulty. Count a **repair** when a wrong answer becomes correct and a **regression** for the converse. The empirical 95% intervals below resample whole graphs within this checkpoint. Training-seed variation is a separate source of uncertainty. [Paired effect estimates][effects]

At three visits, the dense gain was **+68.8 percentage points** (95% interval +57.8 to +79.7). Retaining eight BPD components gave 15 repairs and four regressions from its own one-visit baseline, a gain of +17.2 points. Its interaction was **−51.6 points** (−64.1 to −39.1). At the same three visits, all 29 graphs solved by the retained model were also solved by dense. The intervention lost 33 dense successes and added none. [Matched-depth contrasts][matched]

## 3. How much of the computation survives component selection?

The intervention acts on the output projection of the tied block’s multilayer perceptron (MLP). In row-vector convention the fitted matrix is $\widehat W=VU=\sum_j v_j u_j^\top$. The native fit starts from SVD and optimizes a closed-loop BPD objective on the frozen decoder. Rank each of the 32 terms by $\lVert v_j\rVert_2\lVert u_j\rVert_2$. Retention executes the sum $W_S$ over the top eight. Ablation subtracts that sum from the original dense $W$. Reconstructing from all components tests fit fidelity. Adding the residual $W-\widehat W$ back checks whether replacing the layer itself changes predictions. Rank-matched SVD retains the same number of singular directions. Equal rank controls the size of the factorization but leaves the size of the induced activation change free to differ. [Native factor fit][symbolic-fit] · [Initialization][components] · [Frozen interventions][factorial]

| Direct inference at three visits | Correct / 64 | Core matrix FLOPs per graph | Median CPU time |
|:-------------------|------:|-------------:|---------:|
| Original dense projection | 62 | 775,680 | 1.05 ms |
| Retain eight BPD components | 29 | 606,720 | 1.07 ms |
| Retain eight SVD directions | 28 | 606,720 | 1.09 ms |

Against a random set of eight fitted components, BPD gained 18 answers and lost four, for **+21.9 points** (95% interval +7.8 to +35.9). Against SVD it gained one and lost none, for **+1.6 points** (0 to +4.7). Random, shifted and rotated selections each scored 15/64. Full BPD reconstruction and residual add-back each scored 62/64. Subtracting the selected terms left 15 correct, compared with 24 after subtracting random terms. BPD outperformed a random subset. The fit still selected the first eight component indices after optimization. Refitting the vectors and ranking them added one correct graph over the SVD starting basis at this rank and depth. [Component controls][matched] · [Full arm scores][cells]

**The compute break-even is 49 correct answers.** For a method that answers $c$ of 64 graphs correctly at cost $F$ per graph, the yield is $c/(64F)$. At the lower cost, the minimum integer score with equal or better yield is

$$\left\lceil 62\,\frac{606{,}720}{775{,}680}\right\rceil=49.$$

BPD saved 21.8% of core matrix FLOPs but scored 29, giving **59.8% of the dense correct answers per core FLOP**. The recorded single-worker medians also show no latency gain. Readout, controller and pointwise work fall outside this FLOP estimate. [Compute and timing measurements][cells]

**Selection during training answers a different question.** A follow-up projected the MLP gradient before each AdamW update and refreshed factors at each curriculum stage. Across seeds 151, 163, 179 and 191, direct qualification scores were **9, 61, 18, 16** with dense gradients, **11, 55, 15, 12** with BPD gradients, and **11, 59, 16, 12** with shifted components. Only seed 163 qualified in these arms. Its corresponding dense-inference development scores were 62, 59 and 60. The unprojected gradient and the shifted ordering both preserved the success. This follow-up reused the inspected banks and two original seeds. [Training comparison and controls][report]

## 4. What did zero solved Sudoku boards conceal?

Two independently released 7M-parameter Attention-TRMs qualified at 8/8 boards. Both then received the same 16 fresh, propagation-solvable puzzles with 42 blanks and 39 clues apiece. One native outer step executes 42 block visits and emits a whole grid. Dense inference improved from 14/16 to 16/16 for `gaoxin492` and from 12/16 to 16/16 for `yagizdevre` between the first two steps. At the digit level these improvements required just **three** and **twelve** blank-cell repairs respectively, with zero damaged correct digits. Resetting the high state between steps returned the whole-board scores to 14 and 12. Resetting only the low state preserved both perfect scores at step two. [Dense experiment][sudoku-dense] · [State interventions][sudoku-interventions]

For each model, the fit initialized 64 components at SVD in the first attention output projection, then took 128 optimization steps on eight separate calibration boards. Its objective was activation-weighted reconstruction. No behavioral loss was applied. The full product solved 16/16 boards at step two. BPD, random and SVD rank-eight retention each scored **0/16 at every tested depth**. We recounted the archived digit predictions at step two, comparing each with its solution and grading original clues separately. Each checkpoint column gives **exact boards / correct blanks / correct clues**. Its three denominators are **16 / 672 / 624**. [Board-level audit data][audit-csv] · [Fit and controls][sudoku-fit]

| Intervention at outer step two | gaoxin492 | yagizdevre |
|:--|--:|--:|
| Dense | 16 / 672 / 624 | 16 / 672 / 624 |
| Retain BPD top eight | 0 / 125 / 474 | 0 / 304 / 618 |
| Retain random eight | 0 / 167 / 536 | 0 / 129 / 434 |
| Retain SVD top eight | 0 / 132 / 479 | 0 / 298 / 616 |
| Subtract BPD top eight | 0 / 458 / 623 | 0 / 193 / 537 |
| Subtract random eight | 8 / 581 / 597 | 3 / 664 / 574 |

BPD retention predicted fewer missing digits correctly than random selection in the first model and more in the second. Across the 672 blanks, BPD alone was correct on 10 and SVD alone on 17 in the first model. Those counts were 12 and six in the second. In the second model, random ablation filled **664/672 blanks** correctly yet corrupted **50/624 supplied clues**. Only three boards were entirely correct. Thus a zero can hide substantial partial accuracy, and a high blank score can hide damage to the input. Digits on one board share constraints. The independent unit for uncertainty remains the board. [Audit method and source archives][audit-code]

The dense and residual-add-back arms produced identical predicted grids at all 112 board–depth combinations per checkpoint. Reciprocal rescaling of the retained factors matched all 112 original retained predictions in the first model and 111 in the second. The one difference changed one digit at depth 16 on an already incorrect board. These are checks on decoded predictions. Logit equality and activation-displacement matching would require additional measurements. A validity check using the public clues stopped dense inference after a mean of **47.25** and **52.5** visits while solving all 16 boards, compared with 84 visits for fixed depth two. The verifier’s own cost is outside that comparison. [Stopping measurements][stopping]

## 5. Which findings travel beyond these checkpoints?

**Verified intermediate states helped at both tested seeds.** DataGoblin generated 4,096 programs composed of affine maps modulo seven, with 256 disjoint development programs. Forward execution, prefix composition and inverse replay verified the training labels. After 1,000 updates per arm, students trained on final answers alone solved **26/256** and **30/256**. Giving each student the intermediate state and halt labels yielded **256/256** at both seeds. The paired gains were +89.8 points (95% interval +86.3 to +93.4) and +88.3 points (+84.0 to +92.2). Both supervised students also solved every program at fixed depth. Their learned halt used 961 visits over the bank versus 1,536 for fixed six. Program length was visible to the halt head and a deterministic length rule achieves the same count. The comparison bundled the intermediate-state and halt labels. In the graph task, matching a historical teacher’s hidden activations yielded only 12/64 and 15/64 direct qualification answers. The successful program recipe had access to the exact state of each computation. The transferred material was verifier-produced training data. The campaign recorded zero Inkling teacher rollouts and zero transferred learned-component labels. [Training manifest][manifest] · [Paired program outcomes][transfer]

**An extra visit has different meanings across interfaces.** On indexed recall, two continued tiny Aleph models fell from 62 to 37 and from 64 to 59 correct out of 64 between depths one and sixteen. The deeper runs added zero repairs. In the addressed MOLT models, carrying state through sixteen operations gave 64/64, against 5/64 with resets. Each step reads another operation, so that comparison measures memory over an incoming sequence. The two MOLT releases share trained weights. HybridTRMLDT’s curation and retrieval models illustrate a third case. Dense curation fell from 44 to 33/64 between depths one and sixteen, while retrieval scored 64/64 at both. Their low-rank interventions materialized dense matrices and executed the original matrix FLOPs. [Native readout definitions and paired controls][report] · [Hybrid task adapter][hybrid]

**Qualification can reward a constant prediction.** Both LOOP-T reachability models passed with 37/64 on qualification, ahead of a training-selected constant at 27/64. Each predicted a single class on all 64 graphs and scored 23/64 at every development depth. Prediction diversity and a fresh bank exposed the failure. [Qualification records][qualification] · [Development outcomes][cells]

**Official language scores remain open.** A Dory probe used the upstream arithmetic and courtcase development banks. Ten rows were persisted before the memory guard stopped the run. Eight completed responses lacked the required reasoning-token count, including all four positive-control completions. Two rows recorded transport errors. Official placement on the No-Chain-of-thought Reasoning Index (NCRI) and the No-CoT Knowledge Index (NCKI) remains unmeasured, as does reasoning surplus conditional on knowledge. [Sanitized probe records][language] · [Pinned upstream benchmark][upstream]

**Statistical scope.** A graph, board or program supplies one paired unit. Repeated visits, repeated checkpoints on the same board, and multiple cells per puzzle do not increase the number of independent inputs. The campaign’s finite-sample analysis classified the dense three-visit graph gain as *suggestive* and BPD versus SVD as *inconclusive*. All pinned EvalMath mechanistic power preflights returned `REDESIGN_OR_PILOT_ONLY`. Sixteen boards cannot calibrate a 95th-percentile sham tolerance with 95% confidence. The ten-percentage-point effect floor, exposed development banks and limited number of independently trained models bound the claim. A stronger BPD-specific result would require the selected intervention to clear the matched alternatives on fresh roots and to repeat across fitted models. [Finite-sample decisions][finite] · [Power inputs and decisions][power] · [EvalMath implementation][evalmath]

**Evidence and reproduction.** The pinned campaign archive includes the graph scores, per-root outcomes, code and artifact SHA-256 digests. This paper adds the third-to-fourth-visit transition count, compute break-even and Sudoku digit audit by reanalyzing those development predictions. The companion script recreates the figure and per-board table from the pinned evidence directory and four verified ZIPs. It requires Python and Matplotlib. [Campaign archive][report] · [Artifact registry][artifacts] · [Paper replay script][audit-code]

[slm]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/slm.py
[registration]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/registration.md
[report]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/REPORT.md
[qualification]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/qualification.csv
[cells]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/cells.csv
[observations]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/paired-observations.csv.gz
[effects]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/paired-effects.csv
[factorial]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/factorial.py
[matched]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/matched-selection.json
[sudoku-dense]: https://github.com/MoralityLabAI/LoopedTransformers/actions/runs/46982872998
[sudoku-interventions]: https://github.com/MoralityLabAI/BPD/actions/runs/46984011321
[stopping]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/sudoku-stopping.json
[manifest]: https://github.com/MoralityLabAI/DataGoblin/blob/fef94fe06ae89320fc9a12b41c9441bc0671ff03/research/nocot_distillation/training-manifest.json
[transfer]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/procedural-transfer.json
[hybrid]: https://github.com/MoralityLabAI/HybridTRMLDT/blob/4b18f6a691320604942304b9553d2b3959326885/research_gym/nocot_skill_01/run.py
[language]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/language-development.json
[upstream]: https://github.com/neelnanda-io/nocot-bench/tree/2956bd1b987a019ec673aac148b87da12f18dae9
[finite]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/finite-sample.json
[power]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/power.json
[artifacts]: https://github.com/MoralityLabAI/LoopedTransformers/blob/de40bc426674c75c18dfc265a17af8d74c71890f/research_gym/nocot_recurrence_02/evidence/artifacts.json
[evalmath]: https://github.com/MoralityLabAI/EvalMath/blob/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power/scripts/preflight.py
[components]: https://github.com/MoralityLabAI/BPD/blob/42ecc8e8dc3675a839167a588767f53fba1224ff/mechinterp/bpd/components.py
[symbolic-fit]: https://github.com/MoralityLabAI/BPD/blob/42ecc8e8dc3675a839167a588767f53fba1224ff/mechinterp/bpd/experiments/loop_reinforcement/decoder_pilot.py
[sudoku-fit]: https://github.com/MoralityLabAI/BPD/blob/789c46139bd80fa3d5a76f868e453b26c987ff19/mechinterp/bpd/experiments/nocot_sudoku_01/capture.py
[audit-csv]: https://github.com/MoralityLabAI/BPD/blob/research/nocot-sudoku-development/papers/nocot_recurrence/sudoku-cell-counts.csv
[audit-code]: https://github.com/MoralityLabAI/BPD/blob/research/nocot-sudoku-development/papers/nocot_recurrence/reproduce.py
