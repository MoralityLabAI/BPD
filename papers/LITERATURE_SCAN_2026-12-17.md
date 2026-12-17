# Literature Scan — BPD & Looped MechInterp (2026-12-17)

Curated external papers relevant to Behavioral Parameter Decomposition (`BPD`), parameter-space interpretability (`APD` → `SPD` → `VPD` → `BPD`), and weight-tied / recurrent-depth transformer dynamics.

## Parameter Decomposition Lineage

| Paper | Venue / ID | Relevance to BPD |
|---|---|---|
| **Attribution-based Parameter Decomposition (APD)** — Braun et al. (*Interpretability in Parameter Space: Minimizing Mechanistic Description Length with Attribution-based Parameter Decomposition*) | [arXiv:2501.14926](https://arxiv.org/abs/2501.14926) | Foundational parameter-space decomposition using gradient-based attribution and top-$k$ selection; proved toy feasibility but suffered from hyperparameter brittleness and scaling bottlenecks. |
| **Stochastic Parameter Decomposition (SPD)** — Bushnaq et al. | [arXiv:2506.20790](https://arxiv.org/abs/2506.20790) | Replaced APD's gradient-attribution bottleneck with stochastic optimization to avoid weight shrinkage and improve stability. |
| **adVersarial Parameter Decomposition (VPD)** — Bushnaq et al. (*Interpreting Language Model Parameters*) | [arXiv:2610.20748](https://arxiv.org/abs/2610.20748) | Direct single-pass ($T=1$) predecessor to `BPD`. Uses adversarial ablation/sampling so decomposed rank-one subcomponents preserve I/O behavior under worst-case masks; scales to attention layers and small LLMs. |

## Looped & Recurrent-Depth Transformer Interpretability

| Paper | Venue / ID | Relevance to BPD |
|---|---|---|
| **Ouro: Scaling Latent Reasoning via Looped Language Models** — Zhu et al. | [arXiv:2510.25741](https://arxiv.org/abs/2510.25741) | Pre-trained LoopLM family with entropy-regularized depth allocation; primary open-weight target for shared-weight loop decomposition. |
| **Scaling up Test-Time Compute with Latent Reasoning (Recurrent-Depth Transformers)** — Geiping et al. | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) | Recurrent-depth architecture (Huginn-style) showing internal block iteration as an alternative to explicit CoT. |
| **Cyclic Fixed Points and Stages of Inference in Looped Reasoning Models** — Blayney et al. | [arXiv:2604.11791](https://arxiv.org/abs/2604.11791) | NeurIPS 2026 mechanistic analysis showing recurrent layers converge to distinct fixed points and cyclic trajectories ("stages of inference") across loop iterations—directly informs `BPD`'s pass-indexed causal importance $g_{b,p,\tau,c}$ and dark-fiber trajectory readouts. |
| **Virtual-Unrolling Jacobian Lens on Looped Transformers** — Wang & Reid | [arXiv:2609.01924](https://arxiv.org/abs/2609.01924) | Already cited in `mechinterp/bpd/docs/design_and_positioning.md`: justifies one shared dictionary $(V_m, U_m)$ with pass-indexed importance $g_{b,p,\tau,c}$ on `Ouro-2.6B` and `Huginn-0125`. |
