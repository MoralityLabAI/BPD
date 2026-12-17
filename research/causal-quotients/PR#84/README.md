# SUB-01: does low clean KL imply a causal quotient?

[Original PR #84](https://github.com/MoralityLabAI/BPD/pull/84) · [pinned source `980a1d0be028fce839db3dcc17751c71efaef24b`](https://github.com/MoralityLabAI/BPD/tree/980a1d0be028fce839db3dcc17751c71efaef24b)

The original eight-root engineering result failed the causal gate. A rank-10 PCA quotient had low clean prediction KL (around 0.0027 nats) while source null-fiber interventions still changed the terminal readout (0.4113 logit RMS on selection). Use this as a test-design lesson, not evidence that every low-rank quotient fails. Exact orthogonal conjugacy remains the positive control; unmatched intervention coordinates are a negative control. [The follow-up series](../PR%2390/) tests future-output, nearby-rotation, nonlinear closure and clock-specific alternatives.

All 12 original PR files are archived with exact Git blobs. No new execution, split access, or confirmation claim. Workflow YAML under contents is inert and replay uses the original pinned checkout.
