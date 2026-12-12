# Action-fiber obstruction and finite control accounting

Let a finite state sample S have weights p_i>0 summing to 1. A finite common action library A defines binary verified success R(i,a), including a fixed continuation horizon. For trajectory confinement, use R=1 only if the independently verified condition holds at EVERY required time; terminal correctness alone is a weaker property. For fixed public context, let z be the delivered observation (quantized when pricing bits). No other state information is available to the policy.

Full-information finite-menu ceiling: U=Σ_i p_i max_a R(i,a).
Observation-constrained ceiling: U_z=Σ_{fiber B} max_a Σ_{i∈B} p_i R(i,a).
Any policy based only on z satisfies P≤U_z≤U because each fiber uses the same action distribution; linearity in that distribution makes a deterministic maximizing action optimal for this expected criterion.

Exact decomposition:
1-P = (1-U) + (U-U_z) + (U_z-P).
These are library impossibility, observation ambiguity and policy regret. All are nonnegative for a policy measurable in z and evaluated with the same action menu. If the physical intervention protocol includes stochasticity or additional observations, include those in the information model. Hindsight ceilings are offline and not deployable. An exhaustive finite menu does not upper-bound success with arbitrary continuous actions.

For zero failure at a fiber B, the intersection of safe action sets must be nonempty. For two equally weighted states with disjoint nonempty safe sets, any randomized policy fails with probability at least 1/2. Pairwise intersection does not imply joint intersection: {a,b}, {b,c}, {a,c} is an exact example. The best shared action succeeds on 2/3.

If arbitrary discrete observation encoders may be designed on a finite state set with all states individually recoverable, the minimum number of observation labels sufficient for zero failure equals the minimum number of actions whose safe sets cover S. Proof: each used label selects an action; these selected actions cover S. Conversely assign each state a label corresponding to a covering action that succeeds on it. Thus a static, deterministic, fixed-length message needs at least ceil(log2 cover_number) bits, conditional on fixed public context. This is a finite communication bound, not a dimension bound for unquantized real sensors, and not a replacement for the July data-rate theorem. If any state is unrecoverable the zero-failure problem is infeasible for that library.

For differentiable scalar score f and additive small action u in an orthonormal write subspace B with ||u||≤r, the local best first-order improvement is r ||P_B ∇f||. If Hessian norm ≤H on the full radius ball, maximum attainable improvement lies within H r²/2 of this value. This is a per-state bound on a smooth score; exact binary recovery additionally requires a margin threshold and verified nonlinear rollout. A worst-direction infimum alignment cannot upper-bound best-case recovery. A controller with full carry and limited training is not an action oracle, and a fitted closure map on full carry need not predict exactly.

Finite test: finite_fibers.mjs enumerates all 512 binary 3x3 outcome matrices, all five partitions of three states, and all deterministic policies on each partition. It verifies the decomposition and the finite covering claim. This is exact finite enumeration, no neural evidence.
