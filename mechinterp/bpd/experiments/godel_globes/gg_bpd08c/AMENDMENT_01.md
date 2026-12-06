# Offline geometry refinement, before fresh native runs

The first frozen calibration failed its all-root 0.05-dose gate (1/4 passed).
That result and its charts remain archived as `offline-v1` and `charts-v1`.
The implementation also initially failed one synthetic cosine test; checking
both nearest sign-side candidates corrected that error before v1.

This exploratory refinement was designed after inspecting the exposed 08B
geometry. It examines each nearest positive and negative BF16 state and their
immediate neighbors, choosing the closest exactly symmetric pair per
coordinate. For each sham candidate, the continuous radial projection is set
to the **delivered snapped component's** radial projection before snapping,
then the same 64 geometry-only candidates and fixed minimax mismatch rule are
used. The thresholds, 0.05 native dose, factor, roster, endpoints and required
all-root offline gate remain unchanged. The retained roots were used to refine
the method, so a passing replay is an engineering calibration, not held-out
evidence. Fresh native roots are still distinct from all calibration roots.
