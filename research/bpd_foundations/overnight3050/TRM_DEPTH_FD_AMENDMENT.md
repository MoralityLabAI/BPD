# Supplemental FP64 local-derivative diagnostic

The fixed first-chunk audit failed at root 2273002: the absolute difference
between the saved FP32 gradient projection and the h=0.01 central difference
was 0.001315, above the registered 0.001 tolerance. All 12 teachers and
fidelity values reproduced. The objective contains a maximum over reversible
word losses; a central difference may cross a maximum's active branch.
That is a hypothesis, not an established explanation. Preserve both failed
audit invocations and all three original step sizes.

Before inspecting a new calculation, repeat the first-chunk diagnostic for
all 12 roots with regenerated teachers, FP64 model, state, lens and loss
arithmetic, and the same fixed random direction. Record the original FP32
gradient projection, the FP64 autograd projection, central differences at
fixed h values 0.01, 0.003, 0.001, 0.0003 and 0.0001, and the active
max-loss word for each of the eight examples at the base and both signs of
each step. Do not choose a root or direction based on the result.

For a supplemental local numerical check, require all 12 teacher hashes to
match, the original FP32 projection and FP64 autograd projection to differ
by at most 0.0001, and the FP64 h=0.0003 central difference to agree with
FP64 autograd within 0.0001 with unchanged active words at both endpoints.
If every condition passes, the fixed-gradient geometry may be reported as an
exploratory result under this post-failure amendment; the original h=0.01
audit remains failed and the alternate criterion is explicitly post hoc.
If any condition fails, retain the data and do not score those development
gradients. This is a numerical diagnostic, not a new scientific gate,
behavioral outcome, confirmation or causal claim.
