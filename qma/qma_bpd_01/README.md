# QMA-BPD-01: exact forward-adjoint histories

Sources: https://arxiv.org/html/2609.15926v3 (Appendix A; the main construction now differs) and https://arxiv.org/html/2609.13032v1. This is a finite classical analogue, not a quantum verifier implementation.

Run `node reference.cjs` (Node 18+, no dependencies). The receipt comes from executing the same run() in a JS isolate. Fixtures are deterministic real dyadic operators, dimensions 2/4, depths 4/8/12/16. Symmetric spectra use Walsh conjugation. Nonnormal examples use bidiagonal contractions with row/column norm <=5/8. Repeated matrix families are engineering fixtures, not independent statistical samples. An initial test failed because some short histories meet the adjoint threshold before the cyclic one. The corrected test extends the cyclic depth separately when needed. The exact closure identity alone does not implement the quantum verifier.

## Derivations

Let B=I-L⊗A on a finite clock, b=e_0⊗z, x=B^-1 b, g=B^-T x, S=||x||². Then Bx=b, B^Tg=x, b^Tg=S and K_s=BB^T-bb^T/s. The exact witness satisfies K_S g=0. For ||z||=1, ||A||<=2/3 and s>=2, S<=9/5. Factor K_s=B(I-xx^T/s)B^T. Thus K_s >= (1/10)(1/3)^2 I=I/90. This is an independently derived classical bound for the chosen threshold, not the paper's block-encoding constants. The finite tests on the adjoint do not prove the bound for all vectors; the analytic argument does.

For J=||x||²/2, g_T=x_T; g_t=x_t+A^T g_(t+1). Gradient wrt z is g_0, wrt tied A is sum g_(t+1)x_t^T. Independent forward JVP agrees exactly. If r=B^T g_hat-x then ||g_hat-g||<=||r||/(1-q) for ||A||<=q<1. For approximate forward states define r=B^T g_hat-x_hat, s=B x_hat-b; error <=||r||/(1-q)+||s||/(1-q)^2. Euclidean norm over the full clock. Expansive cases require finite resolvent or singular-value bounds.

## QMA-BPD-02 agent task (proposed preregistration)

CPU-only, no hosted rollouts initially. Port to Python and compare all exact fixtures. Generate disjoint train/dev/confirm operator roots split by spectrum, basis family and nonnormal block topology. Dimensions 8/16/32 train, 32/64 held-out; T=4/8/16/32 train, 64/128 held-out. Include symmetric PSD contractions, signed nonnormal contractions, near-critical and expansive controls. Certify norms separately; report bound applicability. Start with exact forward states, then test approximate forwards and the two-residual inequality.

Compare exact reverse recurrence, forward JVP, truncated reverse, learned shared recurrent adjoint trained on residual only, exact adjoint supervision, and shuffled adjoint supervision. Match parameters/training steps and compute for learned arms. Nonlinear TRM extension: freeze trajectory and use state-dependent Jacobian-vector/vector-Jacobian products, with uniform contraction required for the bound. Retain residual, relative gradient error, directional derivative error, cosine, task accuracy, time, memory and failure strata. Include singular direction stress and random perturbations. Proposed confirm gate: median relative gradient error <=0.1 and p90 <=0.25, >=10% lower error than shuffled with matched budget, zero violations of certified bounds. Freeze thresholds before training. Report negative results and distinguish residual from exact kernel. No claim of training benefit or quantum advantage from this reference.

AI-assisted research preparation; claims limited to stated finite model.
