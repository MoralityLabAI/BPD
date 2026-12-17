# Reversible max-loss branch switch diagnostic

Under the fixed multiplier-1 versus multiplier-8 lens comparison, the
highest-loss reversible length-two word changed for an equal-root average
of 0.088542 of the 128 prefixes per fresh root (136 of 1,536 total). Mean
top-two loss margins were 0.875137 and 0.873589, respectively.

Among switched prefixes, per-example R-upstream gradients had mean cosine
-0.037927, averaging only the nine roots with at least one switch. Among
unchanged prefixes, the corresponding mean was 0.799633 across all 12
roots. These are conditional descriptive means on repeated prefixes; they
are not a randomized comparison or proof that switching caused a gradient
change. The per-example norm-ratio averages, all counts and per-root values
are retained in `receipts/reversible_branch_switch/`.

Every recreated R input matched its saved upstream witness exactly. An
independent FP64 log-sum-exp replay reproduced all branch choices and root
metrics; its largest logit-derived or metric difference was 1.57e-6. The
check uses one exposed unary-algebra cohort, no failed original-cohort
counterfactual gradients and no new lens optimization. It is not a
behavioral repair result, statistical significance claim or new gate.
