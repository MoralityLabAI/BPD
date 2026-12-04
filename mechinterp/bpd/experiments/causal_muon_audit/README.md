# CM-AUDIT: quadratic optimality certificate and CM-04 receipt replay

No training, no new root population, no confirmation release. This is
stacked on CM-04. Preserve the original registered CM-04 analysis, even if
a descriptive secondary comparison looks favorable.

## Fixed-gain suboptimality bound

Let H be SPD, g nonzero, d feasible for the fixed-gain plane and Euclidean
ball. Let f(x)=x^T H x, q=g^T d, P=I-gg^T/(g^T g).
For any lambda>=0 set B=H+lambda I and r=P B d.
For x on the gain plane, strong convexity yields
L(x)>=L(d)+2 r^T(x-d)+m||x-d||^2 >=L(d)-||r||^2/m,
where L(x)=f(x)+lambda(||x||^2-rho^2), m=lambda_min(B)>0.
At the constrained optimum x*, L(x*)<=f(x*), hence

0 <= f(d)-f(x*) <= ||r||^2/m + lambda(rho^2-||d||^2).

With complementary slackness the last term disappears. If r=0 and
complementary slackness holds, d is optimal for the full metric. The
bound may be loose when curvature is small. The implementation selects
the tighter of lambda=0 and a nonnegative least-squares tangential
multiplier. It is a floating-point diagnostic of an exact-arithmetic
theorem, not an interval-arithmetic or Lean certificate. It establishes
neither finite nonlinear preservation nor a novel optimizer theorem.
It applies to the fixed-gain solver before subsequent line-search and
boundary corrections. A full metric must be available or bounded; if
per-visit Jacobians already exist then their cross terms are cheap.

## Audit

Read the untouched full CM-04 artifact, check source SHA, all 64 exact
development seeds, complete arm sets, primary and sham receipt parity,
all reported means, trajectory feasibility and monotone calibration CE.
Calculate all 13 arms' stall rates, correct/wrong counts, heldout old-drift
budget exceedances and eight-step calibration curves. Four specified
paired contrasts report 20,000 root-bootstrap marginal descriptive
intervals and per-root joint gain/preservation dominance. No post-hoc
hypothesis promotion. A common calibration budget is not a guarantee
of old evaluation preservation. Evaluation exceedance is a diagnostic.

From repository root, after the source run has succeeded:
```sh
gh run download 47368126537 -R MoralityLabAI/BPD -n cm04-cpu-receipts -D /tmp/cm04-artifact
python mechinterp/bpd/experiments/causal_muon_audit/audit.py --artifact /tmp/cm04-artifact --out /tmp/cm04-audit.json
python mechinterp/bpd/experiments/causal_muon_audit/test_audit.py
```
Run ID is the original CM-04 job, not a substitute or new cohort.
The caller must verify GitHub run head dfc4cdea20764776f03e061fcd6cecd9f206c667
and successful conclusion before interpreting the artifact; the local script
validates source SHA and internal consistency, not remote provenance.
Receipt replay has no mechanism to open confirmation data.
