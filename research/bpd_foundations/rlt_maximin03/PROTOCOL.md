# RLT-MAXIMIN-03: matched one-write H/L geometry

CPU-only privileged engineering/development diagnostic; separate from PR #318.
Parent MAXIMIN-02 head 21ffae75c65dd4ae7adb003b4201fe2c2e25ace4.
Read AGENTS.md and the pinned EvalMath skill. Four designated fresh
model/symbol seeds 1268301..1268304, one fixed unary algebra; global
seed-registry disjointness is not certified. Smoke 1268399, 8 teacher steps
and 2 solver steps, excluded. Source and protocol frozen after smoke
and before development. Native teacher as MAXIMIN-02, 128 AdamW updates.
All 128 length-three prefixes per root; 20 one/two-operation continuations.
Oracle target opposite bit; no deployable or shared policy is trained.
Each model/environment root is a unit; prefixes, words and restarts repeat it.

Let H=v+x be the row-space plus null-space split for the complete 11-way
head W, with r_H=||x|| per token and r_L=||L||. Numerical rank threshold
1e-8 times largest singular value. Preserve v, H and L radii. Compare
actual per-token combined Euclidean chord B=sqrt(d_H^2+d_L^2), with a
single pre-continuation write. Common B=1.5 min(r_H,r_L); common_H,
common_L and common_joint allocate all to H, all to L, or half squared
dose each. Larger B=1.5 r_L; large_L puts all in L, large_joint puts
q=min(B/sqrt(2),1.5 r_H) in H and sqrt(B^2-q^2) in L. Thus all chords
are <=1.5 of the corresponding sphere radius. Larger H-only is omitted
because its prescribed chord is frequently unattainable; do not compare
large_joint with common_H as if matched. The large split is an explicit
fixed allocation, not an optimized allocation across the entire sphere.
Float64 geometry, FP32 inference. Require full-head, radius, actual
individual and combined chord errors <=1e-4. Independent audit computes
these from stored states/head. H may change during subsequent recurrence.

Five modes, each signed train centroid, two paired random shams, two
privileged restarts (same centroid and random initial directions across
modes), and selected witness maximizing actual minimum reversible margin.
24 AdamW steps, lr .03, no wd. Softplus of negative minimum full-head
margin on II,IX,XI,XX plus .25 mean length-two reset CE, as MAXIMIN-02.
All optimize the same target; additional active parameters in joint arm
are inherent to the geometry and optimizer success is not a global bound.
Retain all 31 scored arms including clean. Score full length-two and
all-20 signatures, reset gross corruption, positive margins, per-mode
doses, every root and restart. Explicit successful states are witnesses,
not impossibility certificates or deployable policies.

Primary exploratory contrast: large_joint minus large_L all-four
success, same combined chord per recipient/token, mean root difference;
+10pp meaningful floor, +20pp hypothetical target, resolution 1/128.
Paired sham contrasts are joint minus L at large dose for each random
draw. Secondary common-dose allocation comparisons descriptive.
A budget worth a subsequent new trainable-lens experiment must witness
at least 80% all-four correctness, >=80% full length-two signature and
<=5pp gross reset corruption. Passing these gates motivates a separate
fresh protocol, not confirmation. Below the floor retire this specific
allocation comparison. Run pinned EvalMath preflight.py
bc45006d675378ab963aae42dd3270939e25e150 with --report --strict; four
roots cannot calibrate 95/95 sham tail; no sealed readout, no GPU, no
remote inference, downloads, or merge. Preserve all negative outcomes,
raw state and logits, manifests and replay commands.
