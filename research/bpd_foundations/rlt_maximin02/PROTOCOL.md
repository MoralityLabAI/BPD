# RLT-MAXIMIN-02: privileged dose and joint-margin diagnostic

Parent: PR #318, fe14f34d0368bf70c426988815fdc94fc714e0d7.
CPU-only, FP32, one thread; separate branch. No work on the Dory GPU branch.
Prospective development registration after an isolated engineering smoke
(seed 1268299, eight teacher updates, two solver updates per restart).
No confirmation, no GPU, no remote inference or downloads.

Four new model/symbol seeds 1268201..1268204 within the fixed unary algebra.
Fit native width-32 attention TRM for 128 AdamW updates using length-two
programs and intermediate supervision. Freeze teacher. All 128 length-three
prefixes per root; 20 future words. Oracle target is opposite recipient bit.
This is an outcome-informed diagnostic, not policy generalization. Numeric
seeds distinct from the parent and known FDN series; no global seed registry
audit. Roots are independent conditional on the fixed algebra, not distinct
task families. Each root is one unit; prefixes and words are repeated.

Hold H fixed at each intervention. Preserve each L token radius.
Original L radius r per token is measured at recipient. Exact cumulative
chords d*r for d in {0.5,1,1.5,1.9}; one-write applies all before first
operation, two-write applies half before each operation. Second visit is
conditioned on first operation only, with a separate free direction for each
recipient and first-op branch. No access to the second operation in its
direction. One-write has fewer degrees of freedom; scheduling comparison
does not isolate sharing or training compute. Each schedule/dose includes
signed training centroid and two independently seeded random sham directions.
No edit is the dose-zero reference. First-step results are unequal-dose
diagnostics. Audit actual L radii and individual/cumulative chords, tolerance
1e-4. Direct H writes are absent by construction.

For each dose/schedule fit privileged directions for 24 AdamW steps at
lr .03, wd 0, two fixed restarts: centroid, random. Optimize per-recipient
softplus of negative minimum target-minus-max-other-vocab logit margin over
II, IX, XI, XX, plus .25 times mean CE on the twelve length-two reset words.
At dose 1 one-write compare identical initialization and update budget with
worst reversible CE plus the same reset penalty. Both objectives choose the
restart maximizing the actual final minimum reversible margin per recipient.
Preserve both restart results, loss traces, selected index and selected
physical state/logits. No optimization of ordinary lens weights.

Primary descriptive contrast: one-write margin objective minus one-write
worst CE at d=1, simultaneous four reversible successes /128 per root.
Scientific floor +10 pp; target +20 pp. Report full length-two signature,
complete-20 signature, reset errors and gross reset corruption, and each
dose/schedule and control, including failures. All other contrasts
exploratory, no confirmation claim. A viable next lens budget should have
at least 80% witnessed simultaneous correctness and <=5% gross reset
corruption of reset endpoints; require full-length-two signatures as a
secondary qualification. If no dose qualifies, report the actual achieved
frontier and diagnose before scaling; do not infer impossibility.

For each cap, union successes of explicit feasible witnesses at equal or
lower exact doses, retaining recipient identity. This monotone envelope is
an achieved lower bound on the true capped maximum, not proof of
infeasibility or global optimum; exact-dose scores may be nonmonotone.
The privileged two-write space includes additional branch-specific
directions. No claim of equal compute or trainable tied-policy performance.
Use independent raw audit and pinned EvalMath preflight --report --strict
for planning, with two same-dose sham-clean contrasts and a sham-sham
difference at d=1. Four roots cannot calibrate a 95/95 sham envelope, no
sealed confirmation roster. Stop the exact objective contrast if
nonpositive; do not scale a subthreshold effect. Use achieved geometry
and reset diagnostics to decide whether a distinct new hypothesis is
worth registering.

Commit source, protocol, report and manifests. Local same-host replay if
within bounded compute; preserve explicit failures and test status.
