# RLT-MAXIMIN-04: adaptive allocation of matched H/L displacement

CPU privileged development diagnostic, separate from the Dory GPU branch.
Parent MAXIMIN-03 8fd54e72a58284c3120c2e45487d3cc00c75e209.
Read AGENTS.md and EvalMath skill pinned at 814bc8f4bdac895f13c2811a204ba711503b8516.
Smoke 1268499 passed with eight teacher and two solver updates before
registration, excluded from scientific readout. Four designated new
model/symbol roots 1268401..1268404. Global seed-registry disjointness
not audited. Fixed unary algebra, 128 teacher AdamW updates, one CPU
thread, native width-32 TRM; held length-three prefixes (128/root) and
20 continuation words. Teachers frozen. Oracle opposite bit supplied.
No ordinary lens trained; privileged target losses on recipient futures.

Per-token full head null radius r_H and L radius r_L. Budget B=1.5 r_L.
Preserve full 11-way immediate head and both state radii. Feasible
d_H=B sin(theta), d_L=B cos(theta), theta in [0, asin(min(1,r_H/r_L))].
Each chord <=1.5 corresponding radius, combined chord B. Thus t in [0,1]
parametrizes the entire nonnegative feasible allocation interval for
this budget and cap. Fixed starts at theta=min(theta_max,pi/4), exactly
MAXIMIN-03 large_joint allocation. All arms use the same initial
directions (signed training centroids, one random restart), 24 AdamW
updates per restart, lr .03, no wd; optimize the same softplus negative
minimum full-head margin across II, IX, XI, XX plus .25 mean length-two
reset CE. Select restart by actual final minimum margin per recipient.
L_only optimizes directions at t=0; fixed optimizes directions at fixed t;
adaptive jointly optimizes directions and t, clipping t to [0,1] after
each update; allocation_only optimizes t with initial directions frozen.
The adaptive solver has additional optimization variables, not a shared
policy. Float64 geometry, FP32 inference, tolerance 1e-4 on full-head,
both radii, each chord and combined chord; preserve raw states and logits.
Save both restarts, selections, traces. Paired random directional shams
for fixed and adaptive use their selected allocations with identical two
random draws; adaptive sham is outcome-conditioned on optimized allocation,
not an independently optimized or calibrated null. 17 arms including clean.
Primary: adaptive minus fixed simultaneous four-word accuracy, paired per
root. Scientific floor +10 pp, target +20 pp, resolution 1/128, one contrast.
Report all-four, Full16, Full20, reset recovered/corrupted (or gross
corruption), allocation and geometry, paired gains/losses and all restarts.
80% all-four and 80% Full16 with <=5 pp gross reset corruption required
before proposing further lens fits; no automatic confirmation. If
nonpositive retire this adaptive recipe; if below floor preserve and
diagnose. EvalMath strict report on four roots with two matched random
allocation contrasts; uncalibrated sham tail, no sealed confirmation.
Report root and task-family limitations. No GPU, remote inference,
downloads, merges or confirmation. Retain failed outcomes and raw hashes.
