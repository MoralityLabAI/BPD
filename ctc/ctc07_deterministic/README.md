# CTC-07 / 07b: deterministic adjoint equilibrium certificates

Development-only synthetic CPU experiments inspired by Aaronson and Watrous (arXiv:0808.2669). Each pilot uses 36 independent recurrence roots, with 64/128-dimensional hidden states and no downloaded weights. 07b uses a new seed domain after observing 07. Both protocols precede their own runs. Run from this directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiment.py
python followup.py
python -m unittest -v
```

## Results

CTC-07: forward 12/36 certified, Anderson 36/36, Krylov 24/36, rank-eight random 0/36, dense adjoint 24/36, Krylov+forward fallback 28/36. Krylov and dense were accurate on all roots but failed certification on all 12 task-coupled nonlinear cases. Median query counts 256,8,7,9,97,9 respectively (forward or VJP counted as one; not equal compute). Anderson charged 290 queries for 36 certificates; Krylov 252 for 24. Median timed solver costs 397 and 203 microseconds respectively. Random control receives eight dimensions even where Krylov terminates at four.

CTC-07b: fresh rank-one tanh worlds include aligned, nuisance and mixed axes. Anderson and structural joint adjoint each certified 36/36; ordinary Krylov certified 12/36. Total calls Anderson 305, joint 304; joint additionally performed 20 scalar bisections (50 iterations each). Median solver timings 451 and 212 microseconds respectively. The joint estimator receives the nonlinear axis and coefficient and the verifier knows the model contraction bound. The solver has exact VJP access and is not a passive estimator. No claim of generic acceleration or equal information interfaces. The fixed-point readout is linear; the recurrence is low-rank nonlinear with a deliberately small task closure. Full FP64 dense J already exists, construction excluded from timed solves. No transformer execution or formal interval arithmetic.

## Certificate

For F(x)=Ax+b+gamma*u*tanh(u^T x), ||A||+gamma<1 and ||u||=1, the fixed point has ||x*||<=R=||b||/(1-L). J=A+gamma*u*u^T. For a witness v_f with r_f=f-(I-J^T)v_f,

f^T x*=v_f^T b+gamma*(v_f^T u)*(tanh(s)-s)+r_f^T x*, s=u^T x*.

Compute a second witness for u, giving s+kappa*(s-tanh(s))=v_u^T b+r_u^T x*. If kappa=gamma*v_u^T u>=0, the scalar inverse is 1-Lipschitz. For an approximate scalar solution s_hat with residual e, the task readout error is bounded by R*||r_f||+|gamma*v_f^T u|*(R*||r_u||+|e|). The code uses a 1e-10 numerical margin; exact real-arithmetic proof does not establish interval-verified FP64 arithmetic.

All 360 non-timing arm records matched repeat runs. All observed bounds covered oracle error; 5 regression tests passed. Oracle residual tolerance is separate from solver budget. Results include all roots and arms. This is a synthetic numerical pilot with no causal intervention, no physical sham calibration, no EvalMath native confirmation authorization, and no protected roots accessed. Further native tests require independent matched-dose sham effects, a prospective effect floor and strict preflight.
