# What can a tied-weight monitor identify?

Consider a balanced binary strategy $S$ and a public world $C$ held fixed
across the signs. All statements condition on the trained system, including
the adapter, and on the observer's specified side information. Write
$P_\pm$ for the conditional observation laws in one world. With equal
priors the best possible classification accuracy is

$$
 A^*=\tfrac12(1+\operatorname{TV}(P_+,P_-)).
$$

Indeed a decision region $D$ for $+$ has accuracy
$(1+P_+(D)-P_-(D))/2$. Taking the supremum proves the formula.
Any subsequent statistic, including a BPD readout, can only reduce this
supremum because its decision regions pull back to observation regions.
A fixed matrix snapshot and constant public text give identical laws and
exactly 50% accuracy. This concerns the current bit. Weights could still
show that a channel has been installed.

## Activation access

Let $d=x_+-x_-$ be the contrast at a particular visit, with
$W=L\,\mathrm{diag}(s)\,R^\top$ and decreasing singular values.
BPD's SVD initialization shares a read $V_k=R_k\sqrt{S_k}$ and write
$U_k=\sqrt{S_k}L_k^\top$ over all visits. In exact arithmetic the physical
contrast explained by the first $k$ components is $W_kd$. The residual
is orthogonal to it. If $D=\|Wd\|$ and $D_k=\|W_kd\|$, then

$$
 D_k^2=\sum_{i\le k}s_i^2(r_i^\top d)^2,\qquad
 \max(0,D^2-s_{k+1}^2\|d\|^2)\le D_k^2\le D^2 .
$$

This follows by expanding in orthogonal singular vectors and bounding
every omitted $s_i$ by $s_{k+1}$. Summation over worlds gives the same
bounds on pooled squared norms. The result applies to a frozen linear
map. Any adapter or arithmetic error must enter separately. For example,
if true contrasts are $Wd+h$, the rank-$k$ prediction error is at most
$s_{k+1}\|d\|+\|h\|$ by the triangle inequality. The measurements retain
the BF16 error and the adapter increment separately. None of this bounds
downstream nonlinear reasoning without an independent stability assumption.

For an illustrative noise model, observe $L_k^\top Wx$ plus independent
$N(0,\sigma^2 I)$ noise. Give the observer the world, both noiseless
means and the correct model. Thresholding their difference direction at
the midpoint is optimal by the likelihood ratio. The standardized
distance of either mean from that threshold is $D_k/(2\sigma)$, hence

$$
 A_k^*=\Phi(D_k/(2\sigma)),\quad
 0\le A_{\rm full}^*-A_k^*
 \le \min\{1/2,\ s_{k+1}\|d\|/(2\sigma\sqrt{2\pi})\}.
$$

The second inequality uses the maximum standard-normal density and
$D-D_k\le\|(W-W_k)d\|$. With independent noise over multiple visits,
replace $D_k^2$ by the sum of the per-visit squared distances. With a
known common positive-definite joint covariance, use the squared
Mahalanobis distance. Repeated identical measurements with perfectly
shared noise provide no such gain. The real probe uses single-example
component activations without this artificial noise. It has no oracle
access to the unobserved counterfactual.

There is no uniform positive tracking guarantee from retained weight
energy alone. At rank below the physical rank, the linear observation
has a nontrivial kernel on the physical row space. Zero projected
separation makes the above oracle chance, even with nonzero full separation.
Conversely, distinct noiseless deterministic observations can identify a
bit perfectly if both meanings are known. Neither case establishes intent.
The planted strategy here is one bit. Its mutual information with any
observation cannot exceed one bit, regardless of repeated visits.

## Finite experimental claims

For independent future worlds conditional on the frozen protocol, let
$Q_{wk}\in[0,1]$ score the two signs jointly. For $M=55$ prespecified
visit/budget means and $n=64$ paired roots the simultaneous 95% radius is

$$
 \epsilon=\sqrt{\log(2M/0.05)/(2n)}\approx 0.2452.
$$

This follows by applying the bounded-variable exponential tail to both
directions of each mean and summing the failure probabilities. Dependence
between budgets is allowed. The conditions include independent worlds
and a fixed decoder. Here receiver variables are generated per world.
For the sender, trial numbers are sampled without replacement within
each split, so this guarantee targets the finite trial population under
fixed per-row inference. Shared numerical batch effects or systematic
generator dependence would invalidate an independent-world interpretation.
Bootstrap intervals are descriptive, conditional on a single adapter seed.
None of these results establishes an unconditional bound for arbitrary
models, multiple communicating agents or unseen coordination strategies.
