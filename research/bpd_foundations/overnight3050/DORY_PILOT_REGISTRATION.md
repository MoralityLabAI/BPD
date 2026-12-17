# Dory-conditioned one-write lens: development registration

This is a new intervention relative to the historical 32-to-32 input-token
return bridge: here Dory's frozen response conditions a shared 532-parameter
RLT direction before a single native L-state write. The historical one-model
true/wrong comparison was null (pinned strict EvalMath exit 2); it does not
establish power for this new contrast. This registration authorizes only a
bounded development pilot. No confirmation or joint Theta arm is authorized.

Fit model/symbol roots: 1261901--1261904. Development roots:
1261911--1261922. Engineering smoke roots 1261891--1261894 are excluded.
At each root, use 128 teacher AdamW updates and the existing native roster.
Each fit root contributes the length-one and length-two prefix states;
each development root contributes all 128 length-three prefix states.
The independent unit is the independently initialized native model/symbol
environment, conditional on the fixed unary algebra. Prefixes, continuations,
and random draws within it are repeated observations. This is not a
population-independent algebra test.

Capture on the one pre-intervention state only. A constant task prompt states
I and X semantics; the first-operation target is supplied to every lens arm.
Dory receives the same prompt for true and wrong states. The wrong state is
the opposite-initial-bit state with the same operation prefix in the same
teacher. Write the same normalized 5%-of-site-norm fixed projection of native
H/L into l_out-55, verify exact writeback, and read l_out-95. Fix input and
output orthonormal projections at seeds 71401 and 71402 respectively. A
baseline Dory response to the identical prompt is captured once; the runtime
clears its context for each forward. True and wrong features are generated
fresh for each native state and never reused after a recurrent edit. Dory is
frozen and outside autograd.

All arms start from the same 532-parameter Lens seed 1261890 and use the same
fit roots, 96 AdamW updates, learning rate .004, weight decay .01, losses and
one-write original-L-radius chord. A fixed input representation combines the
two 2x32 pre-write states as L + .25 H for every conditioned arm and for the
matched direct arm. Center/scale of the 32-dimensional Dory features is
estimated only from the pooled true/wrong fit features. A fixed orthonormal
32-to-64 map adds a normalized feature direction of magnitude .1 times the
native L norm to the common lens input; this changes the lens input, not the
physical write dose. The fixed no-feature arm sees the same H/L representation.
A separate original direct RLT arm sees native L alone, as in the historical
runner. Both direct arms retain exactly the same trainable parameter count.

The arms are true Dory features, wrong Dory features, four fixed-seed Gaussian
features matched per example to the normalized true-feature norm, the
matched-input direct arm, and original direct RLT. Gaussian seeds are
1261950--1261953. All methods receive the supplied target and same constant
task semantics; the true/wrong arms differ only in the state supplied to Dory.
The Qwen semantic comparator remains required by the overarching protocol.
It is unavailable unless the approved Qwen checkpoint is provisioned; if
missing, record it as NOT RUN and the component gate cannot pass regardless
of the other outcomes.

Primary contrast is true minus wrong state in simultaneous correctness on
II/IX/XI/XX, averaged at the independent-root level. The advance minimum is
+10 percentage points and true must exceed all random arms and original direct
RLT, with complete length-two signature at least direct, gross reset
corruption <=5 points, exact H/head parity, and L radius/chord error <=1e-4.
Four random controls are all reported; no winner selection. Report each root,
all failed arms, loss traces, logits and physical certificates. Fit and dev
roots are disjoint; there is no held-out sealed confirmation. Twelve roots
cannot calibrate a 95/95 sham tail; 59 independent sham worlds are required.
Pinned EvalMath --report --strict uses the observed root effects and matched
shams only if the complete pilot is available. A partial capture is retained
as engineering data and does not pass the gate.

Run the Q4 Dory model with zero GPU-offloaded layers and one CPU thread to
reduce thermal load. Require a genuine 3 GiB lease even for this staged run,
and hide CUDA from PyTorch. Keep a 6 GiB total process budget (4,750 MiB Linux
native RSS plus 768 MiB Windows runner, with the remainder for supervision),
>=2 GiB free host RAM, <=2 GiB staged
output, 82 C hard stop, and a 120-minute maximum for capture and analysis.
The external supervisor and native worker both enforce stops. No restart,
new seeds, automatic checkpoint download, cloud use, or other job takeover.
First repeat the already-registered three-forward delivery smoke with the
same seed and states in zero-offload mode; require its checks before capture.
