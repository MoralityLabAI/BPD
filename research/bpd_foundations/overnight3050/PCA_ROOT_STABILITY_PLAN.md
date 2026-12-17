# Exploratory PCA fit-root stability

The overall rank-16 gradient capture result is already known. Before reading
this follow-up, fix a leave-one-fit-root-out sensitivity analysis on the
same existing 12 fit and 12 development model/symbol roots. For each fit
root, remove all its 16 correlated chunks, fit the same equal-root-weighted
uncentered unit-gradient PCA to the other 11 fit roots, and score the same
12 development roots at rank 16. Compare every fold with the already
reported full-fit PCA capture and fixed random-basis control. Record all
fold-by-development-root values and the minimum, maximum and mean fold
average. Do not select a rank, root, or hyperparameter using these values.

This is an exploratory sensitivity check on previously inspected development
data, not independent replication, a statistical confidence interval, a
behavioral repair, or permission for a causal pilot. All roots share the
registered unary algebra. Use the frozen CPU export and the normal resource
watchdog; no new model, roots, or protected data are needed.
