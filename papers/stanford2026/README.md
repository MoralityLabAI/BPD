# Stanford Spring 2026 (CS 221M & Goodfire `causalab`) — BPD Triage

Curated sorting of [Stanford CS 221M: Mechanistic Interpretability (Spring 2026)](https://cs221m.github.io/) ([course repo](https://github.com/rkapur102/cs221m-course)) and its backing engine [`goodfire-ai/causalab`](https://github.com/goodfire-ai/causalab) for the `BPD` research threads indexed in [INTERNAL_REPORTS.md](../recent_experiments/INTERNAL_REPORTS.md), [PAPER.md](../shared_weights_dark_fibers/PAPER.md), [BPD_ECA_CROSS_PROGRAM_SYNTHESIS_20261118.md](../BPD_ECA_CROSS_PROGRAM_SYNTHESIS_20261118.md), and [LITERATURE_SCAN_2026-12-17.md](../LITERATURE_SCAN_2026-12-17.md).

> **Note on existing bibliography:** `BPD` already cites `geiger2024das` (`arXiv:2303.02536`), `makelov2024illusion` (`arXiv:2311.17030`), `bricken2023monosemanticity`, `gao2024scaling`, and `dunefsky2024transcoders` in [shared_weights_dark_fibers/references.bib](../shared_weights_dark_fibers/references.bib) and [recent_experiments/references.bib](../recent_experiments/references.bib). This subsection organizes the **new and missing** Stanford 2026 / Goodfire `causalab` foundations, benchmarks, and comparators alongside their exact `BPD` target workstreams.

---

## 1. Core Causal-Abstraction & Benchmark Backbone

| Work | Source | Relevance to `BPD` |
|---|---|---|
| **Geiger et al. (2025, JMLR 26:1–64)** — *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/geiger2025-causal-abstraction-foundation.pdf) | Generalizes causal abstraction from hard replacement to arbitrary mechanism transformations and intervention algebras under graded faithfulness; unifies patching, mediation, scrubbing, SAEs, DBM, DAS, and steering. |
| **Geiger, Harding, & Icard (2026)** — *How Causal Abstraction Underpins Computational Explanation* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/geiger2026-computational-explanation.pdf) | Formalizes what it means for a neural system to *implement* a high-level computation over internal representational vehicles in connection with generalization and prediction. |
| **Mueller et al. (2025, ICML / PMLR 267)** — *MIB: A Mechanistic Interpretability Benchmark* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mueller2025-mib.pdf) | Circuit Localization + Causal Variable Localization benchmark. Key finding: supervised DAS outperforms SAEs and raw neurons on causal variable localization, while SAE features do not beat raw neurons. |
| **Mueller et al. (2026, CompLing 52(1))** — *The Quest for the Right Mediator* | [PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/mueller2026-quest-right-mediator.pdf) | Taxonomy of causal units (mediators) and search strategies through the lens of causal mediation analysis. |
| **Goodfire `causalab` + Lecture 9 Counterfactual Design** | [causalab](https://github.com/goodfire-ai/causalab), [09_counterfactual_design.ipynb](https://github.com/rkapur102/cs221m-course/blob/main/09_counterfactual_design.ipynb) | Separates `<V>_targeted`, `<V>_isolated`, and `random` counterfactual datasets and enforces pre-patching **distinguishability rate** $\mathrm{Dist}_{V,W}(\mathcal{D})$ ($Y_V(b,s) \neq Y_W(b,s)$) before interpreting IIA heatmaps. |
| **Lecture 10 Abstraction Under Translation & MDAS** | [10_causal_abstraction_ii.ipynb](https://github.com/rkapur102/cs221m-course/blob/main/10_causal_abstraction_ii.ipynb), [10_automated_causal_interpretability.ipynb](https://github.com/rkapur102/cs221m-course/blob/main/10_automated_causal_interpretability.ipynb), [huang2024-ravel.pdf](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/huang2024-ravel.pdf) | Bijective translation $\tau$ pulling back interventions across alternative carvings; **DBM vs DAS vs Multi-task DAS (MDAS)** jointly optimizing *Cause* and *Isolate* in one orthonormal rotation $R$. |

---

## 2. Workstream Mapping in `BPD`

### A. Trajectory Manifolds & Conceptual Belief Space (`CURV`, `PDG`, `NFM`, `LOOPSCOPE`)

- **Bigelow et al. (2026)** — *Stories in Space: In-Context Learning Trajectories in Conceptual Belief Space* ([arXiv:2605.12412](https://arxiv.org/abs/2605.12412); featured on `cs221m.github.io` as Goodfire's *"Meandering on Manifolds"*).
  - **BPD alignment:** Models in-context belief updates as trajectories on low-dimensional structured manifolds reflected consistently in behavior and internal representations, decodable via linear probes and causally steerable along the manifold geometry. Directly informs `BPD`'s geometry workstreams (`CURV`, `PDG`, `NFM`) and `LOOPSCOPE` belief-trajectory audits.

### B. Recurrent Quotients, Approximate Abstraction & Translation (`LOOPSCOPE-03`, `Compactification-Theory`, `NOR-ECA`)

- **Rubenstein et al. (2017)** — *Causal Consistency of Structural Equation Models* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/rubenstein2017-causal-consistency.pdf))
- **Beckers, Eberhardt, & Halpern (2019)** — *Approximate Causal Abstraction* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/beckers2019-approximate-abstraction.pdf))
- **Geiger et al. (2021)** — *Causal Abstractions of Neural Networks* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/geiger2021-causal-abstractions.pdf)) + **Geiger et al. (2025)** + **`10_causal_abstraction_ii.ipynb`**
  - **BPD alignment:** Provides the formal approximate-abstraction and bijective-translation apparatus for `BPD`'s quotient commutativity tests:
    - `LOOPSCOPE-03` decomposition $H_t = V_t + C_t + R_t$ ($C_t = \hat{H}_\theta(x, V_t)$), testing when $C_t$ forms a closed causal quotient on propagation vs stalled boards;
    - `NOR-ECA` update-closure condition $q(F(h_t, e_{t+1})) \approx T(q(h_t), e_{t+1})$ for the $\Delta^2$ Bayesian posterior quotient in [BPD_ECA_CROSS_PROGRAM_SYNTHESIS_20261118.md](../BPD_ECA_CROSS_PROGRAM_SYNTHESIS_20261118.md).

### C. Algorithmic State Tracking & Intermediate Supervision (`blc05`, `LoopedChase`, `BPD-ECA`)

- **Li, Guo, & Andreas (2025, ICML / PMLR 267)** — *(How) Do Language Models Track State?* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/li2025-track-state.pdf))
  - **BPD alignment:** Studies permutation composition (a universal reduction target for finite automata and boolean evaluation) and shows LMs learn either pure *associative scan* or *parity-pruning heuristic + scan*, controllable via intermediate training tasks. Connects directly to `blc05` permutation gyms, `2610.24135` (Sesodia et al. permutation traversal), `LoopedChase`, and `BPD`'s finding that $\lambda = 0.1$ vs $\lambda = 1.0$ intermediate supervision separates clean belief commutation from the $\ker(\text{lm\_head})$ readout blind spot.

### D. Memory Slot Binding, Lookbacks & KV Transport (`BPD-AMM`, `RAM-BPD`, `MoLT` / `MLT-01..03`)

- **Prakash et al. (2026, ICLR 2026)** — *Language Models Use Lookbacks to Track Beliefs* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/prakash2026-lookbacks.pdf))
- **Gur-Arieh, Geva, & Geiger (2026, ICLR 2026)** — *Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/gurarieh2026-mixing-mechanisms.pdf))
- **Boguraev, Potts, & Mahowald (2025, EMNLP 2025)** — *Causal Interventions Reveal Shared Structure Across English Filler–Gap Constructions* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/boguraev2025-filler-gap.pdf))
  - **BPD alignment:** Low-rank Ordering IDs (OIs) and two-stage lookbacks (*binding lookback* → *answer lookback*), plus mixing across positional/lexical/reflexive retrieval mechanisms, inform `BPD-AMM` (rank-3/two-slot agent memory), `RAM-BPD` (reuse-and-append memory), and `MLT-01..03` KV-cache transport under matched continuations. `Boguraev et al. (2025)` provides a cross-construction Distributed Interchange template for testing whether causal variables stay invariant across task variants.

### E. Activation-Space Baselines & Erasure Comparators vs `BPD`/`VPD`/`TCA`

- **Wu et al. (2023)** — *Interpretability at Scale: Identifying Causal Mechanisms in Alpaca* (Boundless DAS) ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/wu2023-boundless-das.pdf))
- **De Cao et al. (2020, EMNLP; 2022, BlackboxNLP)** — *Differentiable Masking* & *Sparse Interventions* ([2020 PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/decao2020-differentiable-masking.pdf), [2022 PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/decao2022-sparse-interventions.pdf))
- **Wu et al. (2024)** — *ReFT: Representation Finetuning for Language Models* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/wu2024-reft.pdf))
- **Ravfogel et al. (2020, ACL)** — *Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection (INLP)* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/ravfogel2020-null-it-out.pdf))
- **Marks & Tegmark (2024, COLM)** — *The Geometry of Truth* ([PDF](https://github.com/rkapur102/cs221m-course/blob/main/materials/papers/marks2024-geometry-of-truth.pdf))
  - **BPD alignment:** Supplies the standard activation-subspace (`Boundless DAS`, `MDAS`, `DBM`), subspace-finetuning (`LoReFT`), linear-probe (`04_probes.ipynb`), and iterative linear erasure (`INLP`) baselines against `BPD` parameter decomposition, `TCA` (`HUG-CAL-02`), and `LOOPSCOPE-03` joint $V$-only erasure / conditional refill.

---

## 3. Excluded / Low-Priority Course Items

- **Introductory Week 1–2 & standard primers:** `02_review_of_lms.ipynb`, Rush et al. (2018), Elhage et al. (2021), Tenney et al. (2019), Sundararajan et al. (2017), Wendler et al. (2024), Finlayson et al. (2021), Vig et al. (2020), Meng et al. (2022), Geva et al. (2021, 2023), Wang et al. (2023), Gurnee et al. (2023), Cunningham et al. (2024), Templeton et al. (2024).
- **Pragmatic RSA extra (`extra_rsa_pragmatics.ipynb`):** Frank & Goodman (2012), Goodman & Frank (2016), Scontras et al. (2021) — deferred unless `ROTATE` / `Hypergames` explicitly models RSA speaker–listener inference.
- **Unlinked guest slots (Weeks 6–10):** Merullo, Bau, Nanda, Lindsey, Saphra have no posted slides/readings; Potts links only external slides; Huang's memorization/provenance block (`huang2024-verbatim-memorization.pdf`, `zhang2023-counterfactual-memorization.pdf`, `carlini2021`, `carlini2023`, `kuditipudi2025-palimpsestic-provenance.pdf`) is only needed if auditing training-data provenance.
