# Finite-difference sign rule

Before scoring the 64 training states, classify a plus-minus loss difference with absolute value at most 0.0002 as **indeterminate**; do not call it a literal zero or assign it a sign. Larger differences are compared with the sign that favors the known training target. This tolerance is a conservative engineering margin relative to the earlier sampled native full-logit errors; it is not a proven uniform numerical bound over all states and scales. The original parameter-space SPSA epsilon is not interchangeable with these activation-space offsets.
