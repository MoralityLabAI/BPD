# What the derivative can certify

## 1. State, support and independent metrics

Write $z_{r+1}=\Phi_r(z_r;u)$ at fixed forcing, prompt, cache convention, routing branch and schedule. A boundary contains **all** live mutable registers. A constant input can be conditioned on. A changing message cannot. A deterministic mix of existing registers is a readout, not an extra independent coordinate. For constraints use tangent spaces and for hard routing work inside a differentiability region. Count boundary changes and abstain on branch crossings.

Fix excited and observable spaces before the test. For example take the span excited by calibration covariance, then remove its intersection with the kernel of a stacked future-readout differential. A metric-orthogonal complement represents the quotient. Publish both dimensions, the restricted spectrum and the omitted sensitivity. Use an input frame $E$ and the actual output tangent or a declared receiver $F$ with projection $P_F$. In frames write $J=D\Phi_r E$ or $J=P_F D\Phi_r E$. Use induced positive metrics $M,N$ there. A projection can destroy injectivity. Leakage $(I-P_F)D\Phi_r E$ must be measured separately. A chain of projections describes that instrument unless images close under the next restriction. A local derivative on the last token with other tokens frozen is conditional even if its rank is full.

Choose physical units first. Retain the native Euclidean reference and independently estimated calibration metric in [PREDICTIONS.md](PREDICTIONS.md). Freeze the metric, supports and floors before measuring test derivatives, independently of observer errors. Keep readout weighting for the observer separate. For invertible $J$, taking $M=J^T N J$ forces exact agreement by construction. Even a badly shearing map would pass this circular test.

## 2. Theorem · sharp local band and transport

Let $W^TW=M$, $Z^TZ=N$ be nonsingular metric factors, and write the compact SVD

$$
A=Z J W^{-1}=U\Sigma V^T,\qquad
\sigma_1\ge\cdots\ge\sigma_k>0.
$$

Let the input dimension be $p$. Report $k,p-k$ and output dimension separately. For $k>0$ set

$$
s=\sqrt{\sigma_1\sigma_k},\quad
\delta=\tfrac12\log(\sigma_1/\sigma_k),\quad
P=W^{-1}VV^TW,\quad Q=Z^{-1}UV^TW,\quad
H=W^{-1}V(\Sigma/s)V^TW.
$$

Then $J=sQH$, $Q^TNQ=MP$, $P$ is the $M$-orthogonal initial projector, and $H$ is positive self-adjoint on its support and zero on the kernel. Thus

$$
s^2 e^{-2\delta}MP\preceq J^TNJ\preceq s^2e^{2\delta}MP.
$$

For any $x$, $\|Jx\|_N$ lies between $s e^{-\delta}\|Px\|_M$ and $s e^\delta\|Px\|_M$. On the support the relative quadratic-form error about $s^2M$ is at most $e^{2\delta}-1$. The unprojected hypothesis requires **no input rank loss**. Undefined scale and defect at zero rank, and vacuous zero spread at rank one, confer no positive evidence. Rank loss includes dimension-reducing maps even when all reported singular values equal one.

**Proof.** Direct multiplication yields the factorization and the projector identities. Congruence of the diagonal inequalities for $\Sigma^2$ by $V^TW$ yields the band. The squared generalized singular values solve $J^TNJv=\sigma^2Mv$. The best log-scale in maximum absolute log error bisects the extreme logs, which proves sharpness and dilution resistance to many intermediate values. Scale invariance is immediate. If truncation removes small nonzero singular values, these statements apply to the truncated map with whitened operator error at most the cutoff. Report discarded modes and recheck stability. A small $\delta$ alone says nothing about contraction or expansion.

**Gauge.** Under invertible changes $x'=Gx$, $y'=Ly$ use $J'=LJG^{-1}$, $M'=G^{-T}MG^{-1}$, $N'=L^{-T}NL^{-1}$. Whitened maps differ by orthogonal factors since $W'GW^{-1}$ and $Z'LZ^{-1}$ are orthogonal. Rank, scale, defect and the pairing below are unchanged. Native-axis kurtosis and top-k energy generally change even under rotation. A coordinate sparsity claim must name its dictionary. This is the differentiated version of transporting arrows and metrics in [TransitionAlgebra.lean](https://github.com/MoralityLabAI/BPD/blob/f39f184cbb54cb77f74df74ab194dffe2a032f67/research/nk-gdl-01/lean/NkGdl01/TransitionAlgebra.lean), especially gauge_conjugation_iterates and metric_conjugation_preserves_distance. Those finite identities do not prove this differential theorem. The [GDL symmetry framework](https://geometricdeeplearning.com/book/) motivates testing equivariance of the entire operation, including the readout.

## 3. Products, errors and adjoints

For a composable chain with the same receiving and next sending metric, let $T=J_{h-1}\cdots J_0$, $S=\prod s_i$, $D=\sum\delta_i$. With no rank loss at the restricted steps,

$$
S e^{-D}\|x\|_0\le\|Tx\|_h\le S e^D\|x\|_0 .
$$

Apply the local band to each propagated vector and multiply. Hence $\delta(T)\le D$ and $|\log(s(T)/S)|\le D$. Equality in the upper bound is possible with aligned stretches. Two stretches diag(4,¼) and diag(¼,4) cancel, so a small endpoint defect does not certify the path. The upper bound always holds for nonzero steps. With rank loss restrict the initial space and put $\gamma_i=\inf_{0\ne v\in T_i E_0}\|P_iv\|_i/\|v\|_i$ for each propagated image $T_i E_0$. Multiply the lower bound by $\prod\gamma_i$ while the images are nonzero. If a nonzero vector is killed the lower bound becomes zero. Two orthogonal rank-one projections compose to zero despite both positive singular minima being one.

For additive local reconstruction errors $\eta_i$ injected **after** step $i$, linearization gives
$\|e_h\|\le S e^D\|e_0\|+\sum_i\|\eta_i\|_{{i+1}}\prod_{j>i}s_je^{\delta_j}$.
The same upper bound holds with uniform local Lipschitz constants along all perturbed line segments in fixed charts. A derivative at one point alone provides no finite-displacement guarantee. With a logit map of Lipschitz constant $L$ into infinity norm, a clean margin above $2L\|e_h\|$ prevents a winner change. The softmax derivative along a logit displacement $a$ has L1 norm $\mathbb E_p|a-\mathbb E_pa|\le\|a\|_\infty$ by variance, so TV is at most $\min(1,L\|e_h\|/2)$. The missing readout norm and margin are substantive.

**Metric noise.** Suppose $(1-a)M\preceq\hat M\preceq(1+a)M$ and similarly $b$ for $N$, with $0\le a,b<1$ on fixed spaces. The generalized Rayleigh quotient and min-max give for each positive mode

$$
l=\sqrt{(1-b)/(1+a)}\le\hat\sigma_i/\sigma_i\le
u=\sqrt{(1+b)/(1-a)}.
$$

The log scale error lies in $[\log l,\log u]$ and $|\hat\delta-\delta|\le\tfrac12\log(u/l)$. Loewner control suffices without a commuting assumption. SPD perturbations preserve exact rank. With additional operator error $\epsilon$ in the estimated whitened derivative, singular values move by at most $\epsilon$ (min-max and triangle inequality). Use $[l\sigma_i-\epsilon,u\sigma_i+\epsilon]$ clipped at zero. A lower endpoint at zero precludes a finite log certificate. An empirical subspace switch or router change is outside this bound. For products multiply scale-band endpoints, without assuming cancellation between estimation errors.

**Positron.** A tangent obeys $v_{i+1}=J_iv_i$. A costate covector obeys $\lambda_i=J_i^T\lambda_{i+1}$. In metric vector form $g_i=M_i^{-1}\lambda_i$ and $J_i^\dagger=M_i^{-1}J_i^TM_{i+1}=s_i H_i Q_i^\dagger$. Then $\langle g_{i+1},v_{i+1}\rangle_{i+1}=\langle g_i,v_i\rangle_i$ by substitution, even with a kernel. For approximate updates $v_{i+1}=J_iv_i+e_i$, $g_i=J_i^\dagger g_{i+1}+f_i$, the absolute endpoint discrepancy is bounded by $\sum_i(\|g_{i+1}\|\|e_i\|+\|v_i\|\|f_i\|)$ by telescoping and Cauchy–Schwarz. A zero costate also conserves the pairing. Require nonzero delayed visibility, a calibrated support gate, sign and magnitude checks against true held-out VJPs, and semantic controls as in [POSITRON-02](https://github.com/MoralityLabAI/BPD/blob/be90b2fb10050a9a1693ae4078c79274c176976d/mechinterp/bpd/experiments/positron02/THEORY_AND_PROTOCOL.md).

## 4. Explicit obstructions

* On a circle rotate by half a turn and read sign of the first coordinate. Every derivative is an isometry, every non-boundary class flips under an identity semantic target. With an equivariantly transported label the conclusion changes. Static alignment cannot choose the target.
* Take $x$ uniform over more than $2^B$ distinct points and identity dynamics at every visit. A decoder using $B$ bits can reconstruct at most $2^B$ points exactly. With one distinct task label per point its success is at most $2^B/|\mathcal X|$. Defect zero, maximal temporal reuse, arbitrarily bad task accuracy.
* **Same measured geometry, reversed ranking.** Four identical 33-coordinate visits hold $(1,2,\ldots,32,50)$ with independent random signs fixed across visits. Identity recurrence. A fixed dense codec stores the first 32 FP16 values per visit. A magnitude SAE stores 16 index/value pairs per visit. Both use 256 B. Sparse loses coordinate 1, dense loses 33. Use binary logits $(x_1,0)$ or $(x_{33}/50,0)$ at the final visit. The readout-retaining codec has TV zero, the other has $|\mathrm{sigmoid}(1)-1/2|$ in either case. Dynamics and activation distribution are identical. To keep all directions observable add identical auxiliary small logit channels $\epsilon x_i$ to both heads. By continuity both strict inequalities persist for small positive $\epsilon$. Full-rank observability, conformality, concentration and redundancy cannot universally order fixed observers.
* For $N(y)=y/\|y\|$, $DN=(I-\hat y\hat y^T)/\|y\|$. Under reinjection $y=x+u$ on a sphere, the input tangent is orthogonal to $x$, not generally to $y$. At $x=e_1,u=e_2$ in three dimensions, tangent singular values are $1/\sqrt 2,1/2$. Radial loss in ambient coordinates must be separated from intrinsic distortion. Conversely pure gain drift $J_i=c_i I$ changes scale without any defect.
* For fixed mean spike $a e_1$ plus isotropic Gaussian noise, raw across-channel excess approaches $d-5+1/(d-1)$ as $a$ grows, by centering the one-hot row. Visit-mean removal leaves Gaussian noise. A random signed spike with zero population mean can instead retain the large excess. Raw summaries alone cannot distinguish them.

## 5. Rate, dependence and observer design

Let $E_{ir}=x_{ir}-\mu_r$ with training means frozen for coding. For geometry use within-sample means and report the sample source. For each visit's sample Gram divide by its trace to get $\rho_r$. Define $H(\rho)=-\mathrm{tr}(\rho\log\rho)$ and $r_e=\exp H$. For $R>1$ with all traces positive define

$$
U=1-\frac{H(\sum_r\rho_r/R)-\sum_r H(\rho_r)/R}{\log R}.
$$

Concavity gives the lower entropy bound. For the upper, $\bar\rho\succeq\rho_r/R$ implies $\mathrm{tr}(\rho_r\log\bar\rho)\ge\mathrm{tr}(\rho_r\log\rho_r)-\log R$ by operator monotonicity on support (regularize both by $\epsilon I$, then take a limit). Average and negate. Thus $0\le U\le1$. Identical Grams attain one, orthogonal supports zero. The measure ignores temporal order and can be artificially high when all sample Grams nearly fill the same small centered sample space. Independent cross-root permutations within visit and equal sample counts are required controls. A common visit permutation is only a relabeling for stacked PCA. The legacy ratio $\sum r_e/\mathrm{erank}([E_1,\ldots,E_R])$ has neither balancing nor this bound. A large-amplitude rank-one visit and a tiny high-rank visit suffice to exceed $R$.

**Sparse source.** In width $d\le65536$, choose $k$ positions uniformly without replacement, independent signs and nonzero FP16 amplitude. This can also be a uniform random draw from a finite heavy-tailed amplitude alphabet. A fixed top-k coder is exact at $32k$ bits per visit. Even with known amplitude a lossless coder needs at least $\log_2 {d\choose k}+k$ bits for uniform support and signs. Symmetry makes the covariance a multiple of identity. The best affine rank-$m$ reconstruction loses fraction $1-m/d$ of mean energy (project onto its output plane and take the covariance trace). With independent visits replace $m/d$ by $m/(Rd)$ for joint rank $m$. At $R=4,d=1024,k=16/32$ the 256/512 B sparse message is exact and a rank-128/256 linear code loses at least 96.875%/93.75%. This compares restricted families, without excluding nonlinear dense codes.

**Smooth shared source.** Repeat the same $d$-vector of independent equiprobable signs across visits. A shared linear coordinate encoder stores it exactly in $16d$ bits. Native top-k spends twice that per retained coordinate per visit, losing fraction $1-k/d$ with a zero-fill decoder. For $R=4,d=128/256$ at the two budgets the loss is 87.5%. An orthogonal rotation or learned dictionary can change this comparison. More generally in a joint PCA basis with covariance eigenvalues $\lambda_i$, the rank-$m$ projection followed by scalar rounding has expected squared error exactly $\sum_{i>m}\lambda_i+\sum_{i\le m}\mathbb E(\hat z_i-z_i)^2$ by orthogonality. Include clipping error. Reuse helps when the joint tail is small at the paid rank. The same derivation in a fixed SPD readout metric controls weighted error. None of these MSE facts certifies semantic preservation.

**C-BAE.** Choose fixed per-visit frames $W_r$, fit $\mu_r$ once, and factor $W_r(x_r-\mu_r)=a_ru_r$ into radius and unit direction (zero vector gets zero radius). Fit a single angular trajectory plane over stacked $u_r$, optionally with independent train-only weighting $G=I+d_{\rm stack}\mathbb E[\lambda\lambda^T]/\mathbb E\|\lambda\|^2$. For $G=LL^T$ and row samples $A$, take leading right singular vectors $V$ of $AL$. Encode $ALV$, quantize, decode by $V^TL^{-1}$. Form residuals against the **quantized** plane. Select the largest $|e_j|\sqrt{G_{jj}}$ innovations across all visits, send their indices and FP16 values, add them and renormalize each direction. This ranking optimizes the diagonal surrogate, not a general dense quadratic. Use inverse frames, decoded radii and training means. No test-dependent basis or uncharged gain. The code uses identity physical frames. Dense uses that plane on unnormalized residuals, SCT adds innovations there, unweighted PCA omits the metric. The Bi reference uses a shared per-visit reduced-rank regression of state and log-probability VJP, with a learned costate decoder. SAE uses a tied signed identity dictionary with top-k truncation. These CPU restrictions isolate effects and do not reproduce historical learned networks.

If $\tilde u=u+e$ before renormalization, the triangle inequality and reverse triangle inequality give $\|\mathrm{unit}(\tilde u)-u\|\le2\|e\|$ including zero by convention. The per-visit state error in the chosen metric is at most $|a-\hat a|+2a\|e\|$. If all radii are effectively fixed, paying to transmit them can make this design strictly worse. Exact bytes satisfy $2R+2m+4k=B$. At four visits the implemented allocations $(R,m,k)$ are $(4,92,16)$ and $(4,188,32)$. SCT reallocates the four scale words to its plane, PCA and Dense spend everything on the plane, SAE on sparse pairs, Bi on deterministic per-visit splits. Every adaptive split, mask or stream header would add bits. Training means, dictionaries, optimizer and encoder work are separate costs.
