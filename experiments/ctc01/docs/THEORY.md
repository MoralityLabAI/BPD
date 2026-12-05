# CTC-01: equilibrium computation, credit assignment and computational cost

5 December 2026. Evidence classes: established complexity theorem, derived
finite-dimensional identities, exact finite witnesses, and measured synthetic
development results. The executable record lives beside this note.

## The theorem and its computational resource

Aaronson and Watrous prove

\[
\mathsf P_{\rm CTC}=\mathsf{BPP}_{\rm CTC}
=\mathsf{BQP}_{\rm CTC}=\mathsf{PSPACE}
\]

in Deutsch's model. A uniform polynomial-time procedure constructs the circuit;
causal consistency supplies a distribution or density matrix fixed by its
induced evolution. Correctness holds for every consistent state. The quantum
upper bound evaluates symbolic expressions for an exponentially large
superoperator using polynomial space. Section 4.3 constructs the fixed-point
projector, and section 5 studies perturbation sensitivity. [AW08]

CTC-01 implements finite matrix and recurrent-network experiments on an ordinary
CPU. Their costs include the effort required to recover a consistent state.
Each empirical claim concerns the explicitly represented systems in its
receipt. Conclusions about general circuits or pretrained language models
require their own access model and measurements.

## Three objects that the implementation keeps distinct

| Object | Equation | Meaning of the state |
|---|---|---|
| Invariant distribution | \(Pp=p\) | Probability assigned to finite configurations |
| Nonlinear point equilibrium | \(F(h)=h\) | One recurrent latent vector |
| Fixed observable | \(P^T f=f\) | A function whose expected value survives a transition |

A distribution on a periodic orbit can be invariant while every individual
configuration continues moving. Averaging those configurations can produce a
vector that fails the nonlinear equilibrium equation. The exact example
\(F(h)=1-h^2\) swaps zero and one. Its equal mixture is invariant, its mean is
\(1/2\), and \(F(1/2)=3/4\).

The transfer operator of nonlinear dynamics acts linearly on distributions.
Representing it fully can enlarge the state space dramatically: a distribution
on \(b\) Boolean bits has \(2^b\) entries, and a vectorized density matrix on
\(q\) qubits has \(4^q\). A finite feature model of this operator needs a measured
closure error on held-out transitions.

## Abel projection and finite restart

Use column distributions. Suppose \(P\geq0\) and
\(\mathbf1^T P=\mathbf1^T\). For \(0<z<1\), put \(\alpha=1-z\) and define

\[
R_z=z(I-\alpha P)^{-1}
=z\sum_{k\geq0}\alpha^kP^k.
\]

The coefficients are nonnegative and sum to one, so \(R_z\) preserves the
probability simplex. This is the classical form of the projector construction
in [AW08]. The identities below are derived here for the gym.

Because the powers of a finite stochastic matrix stay bounded, its eigenvalues
lie in the closed unit disk and its Jordan blocks on the unit circle have size
one. The scalar eigenmode response is

\[
g_z(\lambda)=\frac{z}{1-\alpha\lambda}.
\]

It tends to one at \(\lambda=1\) and to zero at the remaining eigenvalues.
For an interior Jordan block \(\lambda I+N\) of size \(m\),

\[
R_z=z\sum_{j=0}^{m-1}
\frac{\alpha^jN^j}{(1-\alpha\lambda)^{j+1}}.
\]

Every term tends to zero. Hence the limit \(\Lambda\) exists and obeys

\[
P\Lambda=\Lambda P=\Lambda,
\qquad \Lambda^2=\Lambda.
\]

This projection can be oblique. Power-bounded quantum channels support the
same argument, and convex combinations and limits preserve their channel
properties. A generic Jacobian needs separate spectral and power bounds.

For fixed \(p_0\), the finite-\(z\) state satisfies

\[
p_z=zp_0+\alpha Pp_z.
\]

Thus \(p_z\) is the stationary distribution of a process that restarts at
\(p_0\) with probability \(z\). The target selected by the original dynamics is
\(p_*=\Lambda p_0\). CTC-01 records distance to this target as well as residuals
for both equations:

\[
r_{\rm stat}=\|p-Pp\|_1,
\qquad r_z=\|p-zp_0-\alpha Pp\|_1.
\]

An exact restarted solution has
\(\|p_z-Pp_z\|_1\leq2z\). A small value can therefore arise from the restart
parameter even when the state remains far from \(p_*\).

The probability-preserving finite approximation is

\[
u_{k+1}=zp_0+\alpha Pu_k,\quad u_0=p_0,
\]

with

\[
u_K=z\sum_{k=0}^{K-1}\alpha^kP^kp_0+\alpha^K P^Kp_0.
\]

Its last term carries the remaining geometric mass. Dropping it leaves total
mass \(1-\alpha^K\); the C0 diagnostic records that deficit. The main C arm
keeps it. One bound is \(\|u_K-p_z\|_1\leq2\alpha^K\).

For Cesaro averaging,
\(c_K=K^{-1}\sum_{k=0}^{K-1}P^kp_0\), telescoping gives
\(\|c_K-Pc_K\|_1\leq2/K\). The distance to the selected limit still depends
on the dynamics.

## Error, conditioning and the choice of invariant state

When a geometric bound
\(\|(P^k-\Lambda)p_0\|\leq C r^k\|p_0-p_*\|\), \(r<1\), holds, summing it yields

\[
\|p_z-p_*\|\leq
\frac{Cz}{1-\alpha r}\|p_0-p_*\|.
\]

Periodic chains admit Abel limits through a different mechanism. For a normal
matrix, the response on the complement of the fixed space is governed by
\(\max_{\lambda\ne1}z/|1-\alpha\lambda|\). A diagonalizable nonnormal matrix
also introduces its eigenvector condition number. The full resolvent norm
handles defective matrices.

For a stochastic \(P\), the nonnegative inverse has every column sum equal to
\(1/z\), giving

\[
\|(I-\alpha P)^{-1}\|_1=1/z.
\]

A linear-system residual of size \(\delta\) therefore permits a state error
as large as \(\delta/z\). The resolvent identity additionally gives

\[
\|R_z(P)-R_z(Q)\|_1\leq\frac{\alpha}{z}\|P-Q\|_1.
\]

For the small-\(z\) expansion, define the group inverse
\(S=(I-P+\Lambda)^{-1}-\Lambda\). Then
\(R_z=\Lambda+zS+O(z^2)\). This expression exposes transient sensitivity that
eigenvalue magnitudes can hide.

There is a precise residual certificate when the invariant state is unique.
Let \(Q\) have orthonormal columns spanning
\(H=\{e:\mathbf1^Te=0\}\), and let
\(\delta_H=\sigma_{\min}(Q^T(I-P)Q)>0\). Every normalized \(p\) satisfies

\[
\|p-\pi\|_2\leq\frac{\|(I-P)p\|_2}{\delta_H},
\qquad
d_{\rm TV}(p,\pi)\leq
\frac{\sqrt N\,\|(I-P)p\|_2}{2\delta_H}.
\]

Multiple attractors make that restricted matrix singular. On
\(E=\ker\Lambda\), a corresponding inverse bound controls the transient
component, while selected-target accuracy also needs
\(\|\Lambda p-\Lambda p_0\|\). The stationary residual contains no information
about that last quantity. Task accuracy introduces a further requirement:
the selected state's readout must solve the underlying task.

## Executable witnesses

For

\[
P=\begin{pmatrix}1&\epsilon\\0&1-\epsilon\end{pmatrix},
\quad p_0=(0,1)^T,
\]

the selected invariant state is \((1,0)^T\), and

\[
p_z=\frac{(\alpha\epsilon,z)^T}{z+\alpha\epsilon}.
\]

The exact distances are

\[
d_{\rm TV}(p_z,p_*)=\frac{z}{z+\alpha\epsilon},
\qquad
d_{\rm TV}(p_z,Pp_z)=\frac{\epsilon z}{z+\alpha\epsilon}.
\]

The witness uses rational \(\epsilon=10^{-9}\) and \(z=10^{-3}\), verifying
the restart equation exactly. Almost all probability stays on the wrong state
while the stationary TV residual is approximately \(10^{-9}\).

A deterministic chain requiring \(L\) transitions to reach an absorbing state
has Abel terminal mass \((1-z)^L\). Its transient eigenvalues are all zero.
The Jordan structure retains the long trajectory. On an \(m\)-cycle, Cesaro
averaging is exact after a multiple of \(m\) steps while the point state keeps
rotating.

The Sudoku family executes synchronous single-candidate rules. A stalled board
is stationary under those rules. A direct board verifier checks completion and
every constraint. The 4x4 domain enumerates all 288 solutions independently;
the 9x9 cases reuse LoopScope's rule on new clue masks from a permuted base
solution. Their orbit matrices include the cost of computing the entire
propagation trajectory. Claims about broader Sudoku generalization require
additional source families.

The one-qubit witness checks unitary bit flips, dephasing and amplitude damping.
For each channel it verifies Kraus completeness, density-matrix validity and
the finite-restart equation. Slow damping reproduces the gap between residual
and target-state accuracy in the quantum representation.

## Correct gradients for recurrent learning

Deep equilibrium models use the implicit function theorem to differentiate a
converged recurrent state. Their memory depends on the solver workspace and
the retained block graph instead of the full forward trajectory. [BKK19, DEQ]

Let \(h_*=F_\theta(h_*,x)\), \(J_*=\partial_hF_\theta\), and
\(B_*=\partial_\theta F_\theta\). Assuming \(I-J_*\) is invertible,

\[
\frac{dh_*}{d\theta}=(I-J_*)^{-1}B_*.
\]

With \(g_* = \nabla_h\mathcal L\), solve
\((I-J_*^T)v_*=g_*\), then use
\(\nabla_\theta\mathcal L=\partial_\theta\mathcal L+B_*^Tv_*\).
CTC-01 performs this solve through a callable VJP and GMRES.

For the restarted point equation

\[
h_z=z h_0+\alpha F_\theta(h_z,x),
\]

the exact derivative is

\[
\frac{dh_z}{d\theta}
=(I-\alpha J_z)^{-1}
\left[z\,\partial_\theta h_0+\alpha B_z\right].
\]

The factor \(\alpha\) multiplies the parameter derivative of the transition.
A parameter-dependent initializer contributes its own term. Both are checked
against finite differences and long explicit backpropagation in the runner.

Applying a damped adjoint at the original equilibrium gives

\[
\widetilde v_z=(I-\alpha J_*^T)^{-1}g_*,
\qquad
\widetilde v_z-v_*
=-z(I-\alpha J_*^T)^{-1}J_*^T v_*.
\]

This defines the G surrogate arm. It can improve an optimizer's trajectory
while carrying gradient bias, which the receipt measures. Each exact arm's
finite-difference check evaluates its own objective.

Abel projection retains the eigenspace at one. The ordinary equilibrium
gradient requires an invertible \(I-J_*\). These conditions concern different
uses of the resolvent. Multiplying a credit-assignment inverse by the Abel
prefactor \(z\) changes the gradient scale.

## Training for affordable equilibrium solves

If \(F\) has Lipschitz constant \(L\) and \(\alpha L<1\), the restarted
map is a contraction and has a unique point equilibrium. Its residual gives

\[
\|h-h_z\|\leq
\frac{\|h-z h_0-\alpha F(h)\|}{1-\alpha L}.
\]

When the original map also has a chosen fixed point \(h_*\),

\[
\|h_z-h_*\|\leq
\frac{z}{1-\alpha L}\|h_0-h_*\|.
\]

These bounds connect restart bias with solver conditioning. The synthetic G
training code caps the recurrent weight's operator norm, so the tanh map has
a controlled global Lipschitz bound. A production study can compare an
explicit Jacobian penalty, a constraint on the smallest singular value of
\(I-J\), and a measured solve-cost term. Jacobian regularization already has a
DEQ literature [BKK21]; CTC-01 contributes the accounting and failure cases
for this particular BPD proposal.

For LoopScope, forward distributions use \(R_zp\) and feature expectations use
\(R_z^Tf\). A local Jacobian diagnostic should record nonnormality and a
singular-value probe alongside eigenvalues. Residuals enter the trace receipt
together with an independently verified answer.

## What a compactification ratio measures

Fix the target state or observable, task-quality requirement \(q\), tolerance
\(\varepsilon\), access interface \(\mathcal A\), and workload size \(M\).
An admissible time ratio is

\[
\mathcal C_{\varepsilon,q,\mathcal A}(M)=
\frac{T_{\rm baseline}(M;\varepsilon,q,\mathcal A)}
{T_{\rm prepare}+T_{\rm fit}+T_{\rm candidate}(M;\varepsilon,q,\mathcal A)}.
\]

Both methods must meet the same quality requirement. Record an unmet budget
as a failure or censored cost. A ratio becomes meaningful once the target is
met. Learned predictors carry their fitting and label-generation costs, with
any amortization stated through \(M\).

The ledger records full-matrix access, actual operator calls, factorization
work, retained arrays and elapsed CPU time. A dense solve has cubic arithmetic
cost in matrix dimension and quadratic storage. Constructing the matrix of a
succinct transition rule can dominate every subsequent operation. The Sudoku
family makes that preparation visible by marking the fully executed trace.

## Evidence contract

Finite roots and synthetic model seeds identify the independent units.
Repeated steps, examples and sham directions stay grouped under their root.
The complete arm set and configuration are hashed before evaluation. All
outcomes, including numerical and task failures, remain in the receipts.

The separate EvalMath calibration compares a damped direction with the exact
readout-optimal direction at equal edit norm in a linear system. Cauchy-Schwarz
already bounds its gain by zero. It is an instrument negative control. Its
`REDESIGN_OR_PILOT_ONLY` verdict provides no estimate of a native transformer
effect. The planned confirmation count in that receipt is a planning input;
CTC-01 generates no confirmation cohort.

G uses its own synthetic loss-scale floor. The development table describes
the measured optimizer behavior. Native BPD claims need a checkpoint-bound
block, matched physical edits, full-head parity, root-level controls and a
separate prospective study.

## Sources

- [AW08] Scott Aaronson and John Watrous, *Closed Timelike Curves Make Quantum
  and Classical Computing Equivalent*, 2008.
  https://arxiv.org/pdf/0808.2669
- [BKK19] Shaojie Bai, J. Zico Kolter and Vladlen Koltun, *Deep Equilibrium
  Models*, NeurIPS 2019. https://arxiv.org/pdf/1909.01377
- [DEQ] Authors' implicit-layers tutorial, chapter 4.
  https://implicit-layers-tutorial.org/deep_equilibrium_models/
- [BKK21] Shaojie Bai, Vladlen Koltun and J. Zico Kolter, *Stabilizing
  Equilibrium Models by Jacobian Regularization*, ICML 2021.
  https://arxiv.org/abs/2106.14342
