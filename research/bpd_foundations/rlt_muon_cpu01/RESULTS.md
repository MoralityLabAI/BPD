# RLT-MUON-CPU01: negative optimizer interaction, useful depth transfer

## Registered development result

The RLT-inspired teacher with PyTorch Muon + AdamW scored 556/2048 (27.15%)
noisy all-six reversible signatures, versus 1662/2048 (81.15%) for the same
architecture with AdamW: -54.0039 pp, all eight paired roots negative. The
minimum meaningful positive gain was +10 pp. Direct feedback scored 1766/2048
(86.23%) with AdamW and 1313/2048 (64.11%) with Muon. Descriptive factorial
interaction -31.8848 pp. Stop scaling this specific fixed-budget contrast.
No optimizer tuning, GPU work, or confirmation cohort. This is a teacher-fit
comparison, not an isolated comparison of optimizers for an RLT-BPD lens.

| Arm | Clean K=2 /1024 | Clean K=4 /1024 | Clean K=8 /1024 | Noisy K=4 /2048 | Mean final train CE | Mean clean K=4 NLL | Mean noise amplification |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct AdamW | 5 | 937 | 0 | 1766 | .013047 | .039425 | .044082 |
| Direct Muon | 20 | 766 | 0 | 1313 | .018339 | .120636 | .169969 |
| Rectified AdamW | 498 | 892 | 57 | 1662 | .004295 | .063260 | .125881 |
| Rectified Muon | 61 | 346 | 159 | 556 | .026023 | .313526 | .304675 |

Rectified feedback improves the off-training-depth result at K=2 under AdamW
(48.63% versus 0.49%), although the four-visit direct AdamW model wins the
matched-depth accuracy and the measured amplification comparison. None of the
arms has strong K=8 results. The RLT Muon clean score is already 53.32 pp below
RLT AdamW, so much of the noisy deficit reflects teacher fit/generalization.
The absolute clean-to-noisy gap is 6.64 pp versus 5.96 pp, respectively. Do not
interpret the negative primary as an isolated noise-sensitivity effect, a
proof about long-run Muon, or a theorem that rectified feedback is worse.

Muon uses the built-in torch.optim.Muon (match_rms_adamw) on the stored shared
hidden 2D matrices; all other parameters use AdamW. This is not Prime RL
v0.12.0 parity; fused QKV and gate-up matrices have not been partitioned.
This native streaming H/L teacher implements the paper's interpolation and
all-step supervision, without the paper's language-model training or AdaLN
conditioning. Equal updates and nominal LR are frozen design choices, not
equal optimized training budgets or a best-over-hyperparameters comparison.

## Mathematical link to BPD

For a fixed operation input and K native visits, suppose the native map is
L-Lipschitz in joint state on the relevant trajectories. The rectified visit
G_j=(1-eta_j)Id+eta_j F has Lipschitz bound 1+eta_j(L-1), hence the operation
bound A_K=product_{i=1}^K (1+(L-1)/i). For L>=1, A_K<=exp((L-1)H_K),
where H_K is the harmonic sum; the direct bound is L^K. The scalar model
F(x)=Lx attains these product bounds, verified for L=3/2 and K=1,2,4,8,16.
The bound is conditional on L and cannot rank independently trained models
without controlling their native sensitivities. The observed amplification
is a finite-noise trajectory statistic, not a Lipschitz upper bound.

Let z be a correct state with all-six full-head margins positive. For each
continuation u and competing token v, the margin m_uv(z) is the target row
minus competitor row of the full head evaluated at the native endpoint.
Under the above trajectory assumptions for every operation, its Lipschitz
bound is C_uv=||W_target-W_v|| A_K^{|u|} for the joint-state Euclidean metric
and the H query-token projection. Any radius r with r*C_uv<m_uv(z) for every
pair preserves the finite signature (provided those trajectory assumptions
hold throughout the ball). This connects state stability to behavioral
invariance. A stable physical trajectory alone gives no semantic guarantee:
a constant map to the other bit's representative is 0-Lipschitz. The
trained-model margins were measured; no global L or certified neural radius
was obtained. A learned lens changes the native map and thus the bound:
for F(z+B(z)), the bound is L_F*(1+L_B); for F(z)+B(z) it is L_F+L_B.
Muon orthogonalizes updates, which does not impose these Lipschitz bounds.

## Reproduction and decision

Registered source commit 6597eaec2e6b2989702d429147c41127e592c50c,
base FDN-07 head 4ceb488fabc5e31fd616c28156c8622fa789b39d. Run from a
full BPD checkout with Python 3.13.5, torch 2.10.0+cpu and NumPy 2.3.5:

    python -m unittest research.bpd_foundations.rlt_muon_cpu01.test_experiment -v
    python -m research.bpd_foundations.rlt_muon_cpu01.experiment --smoke --out smoke
    python -m research.bpd_foundations.rlt_muon_cpu01.experiment --out main
    python -m research.bpd_foundations.rlt_muon_cpu01.audit main
    python -m research.bpd_foundations.rlt_muon_cpu01.experiment --out replay
    python -m research.bpd_foundations.rlt_muon_cpu01.audit replay
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot main/pilot.json --report --strict --out main/preflight-report.json

Local execution used the FDN-05 replay source bridge (native model excerpt,
not the full checkout), FDN-03 source blob 877ec48ae8cddce0251ac60e90a3b13c3382916f,
and EvalMath preflight blob bc45006d675378ab963aae42dd3270939e25e150.
All 3 unit tests, smoke (51,200 audited endpoints), 32 development fits,
409,600 endpoint audit and full same-host replay passed. Replay matches every
raw NPZ hash, weights, losses and metrics after removing fit_seconds. Max
recorded joint noise dose discrepancy 9.537e-7. Audits reconstruct exact
labels and raw-logit scores; they do not independently rerun neural states.
The 32 main fits took 56.724 seconds excluding inference and imports.
Full-checkout integration, hosted CI and cross-host replay are unverified.

Pinned EvalMath strict exit 2, NO_POSITIVE_PILOT_SIGNAL. The 8 independent
paired seed/symbol roots share a single algebra; 409,600 endpoints are
repeated measures. The noise-draw differences used for the planning input
(absolute maximum 7.03 pp) are repeatability shams, not an optimizer-specific
null. The sham tail is uncalibrated, and there is no sealed readout. The
conditional normal-power estimate is not authorization. Preserve raw and
receipt hashes in summary.json and the offline replay archive.

Next: retain AdamW as the current default for the tiny RLT teacher; if testing
Muon further, prospectively calibrate an optimizer schedule on new training
roots and freeze it before a fresh paired readout. Test the optimizer on the
visit-shared BPD lens separately, after the active GPU experiment's engineering
gates; do not borrow this teacher result as lens evidence. PR #318 untouched.
