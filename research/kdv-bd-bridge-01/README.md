# KdV–Bäcklund–Darboux research bridge (proposal)

**Source:** [RSITopology exact KDV-HOLONOMY-01–07 bundle](https://github.com/MoralityLabAI/RSITopology/tree/b2bc6bfff489c2cb32d8029b6f3cef705a17e407/research/kdv-holonomy-01) at `b2bc6bfff489c2cb32d8029b6f3cef705a17e407` ([draft PR #12](https://github.com/MoralityLabAI/RSITopology/pull/12)). Original Astra worktree `347914919fdb41df4728555ee88d570ddab860cc`; 113/113 tracked source outputs matched the source Git blobs. Source-reported 46 Python tests and 93 Lean theorems; independent packaging replay pending. The fixed rational KP field has H=2L, B_min=L+3 for all integers L>=2 under the specified paths, while the projected flux remains exactly four turns. Other fixed-germ multiplicity bounds require the stated regularity/contact conditions. Analytic lifting is written mathematics; the Lean coverage is explicitly scoped. No growing intrinsic holonomy, general neural transfer, absolute shtuka or cryptographic break has been proved.

**Relevant primary literature:** [Ben-Zvi and Nevins, D-bundles and integrable hierarchies](https://arxiv.org/abs/math/0603720); [W-symmetry of the adelic Grassmannian](https://arxiv.org/abs/0807.4992).

## BD-BEHOLDER-01 — ground-truth transport

Reuse [Beholder #480](https://github.com/MoralityLabAI/BPD/pull/480) at `024613e37214d545fec556aa512e4931dad4f56f`, [BAE-HARDEN-01 #482](https://github.com/MoralityLabAI/BPD/pull/482) at `4c89d3d3f01c224104c5072cc787a1f1f64b881a`, and [Deli #483](https://github.com/MoralityLabAI/BPD/pull/483) at `f3fb60c732d026f2c48dc4438ff23164279de7da`. Create synthetic pairs with known invertible gauges, rectangular transport on a known retained invariant subspace, genuinely different operators, and identical spectrum but different behavior. Split whole generator families, independently verify intervention labels and transport equations, guard zero maps, compare PCA/CCA/SAE/BAE/random controls at matched exposure/budget. Require causal accuracy rather than reconstruction alone. Next transfer to competent Qwen Q1/Q2 held-out tasks only after the synthetic gate; [checkpoints](https://huggingface.co/AlephFunk/qwen-gimme-02-30m-checkpoints/tree/051b3bacec69efaff875b9889216bba679101d5b).

## BD-EXIT-01 — calibrated recurrent stopping

Compare fixed visits against margin-only and transport-based adaptive stopping on KV recall and lineage counterfactuals. Fit on train roots, then evaluate task correctness, risk/coverage, false convergence and saved visits on disjoint root families. No inference that conserved flux implies correct completion.

Publication of this note does not launch an experiment, authorize spending, change checkpoints or promote a result. Use commit-pinned code/data, CPU-first controls and reproducible negative evidence.
