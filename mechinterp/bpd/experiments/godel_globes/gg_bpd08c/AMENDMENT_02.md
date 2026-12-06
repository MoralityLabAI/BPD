# Geometry-only scale search, before fresh native runs

The first refinement also failed the all-root 0.05-dose gate (3/4 passed); its
complete `offline-v2` and chart receipts are retained. Both component and sham
cosines on the remaining root were just below 0.99.

This second exploratory refinement searches 21 fixed scalar multipliers from
0.95 through 1.05 for the symmetric component and chooses the largest cosine
among candidates within the already frozen dose band. It prioritizes sham
candidates that satisfy the existing cosine and dose thresholds before
minimizing radial and norm mismatch. Neither search sees model continuation
or task outcomes. All thresholds, the 0.05 native dose, 64-candidate sham
budget, selector, roster and endpoints remain unchanged. This method was
adapted after inspecting exposed calibration data; its calibration result is
therefore not independent scientific evidence.
