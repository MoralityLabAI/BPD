# Target-column subspace overlap

The four-dimensional coordinate subspace for the supplied target-bit column
had normalized overlap 0.782992 with the fit-only R-block PCA rank-4
subspace. Their principal cosines were 0.999372, 0.999233, 0.998667 and
0.370704: three directions aligned closely, while the fourth did not.
Thus similar gradient capture does not mean the subspaces are identical.

Whole-lens rank-16 PCA captured 0.635800 of the target-coordinate subspace;
the translated Theta rank-16 subspace captured 0.030827. The isotropic
references are 4/20 = 0.2 for an R-only random rank-4 basis and 16/532 =
0.030075 for a whole-lens random rank-16 basis. All four fixed random
controls and all Theta conditionings are reported in
`receipts/target_column_subspace/`.

These are post-result fixed-base geometry comparisons, not proof of a
behavioral mechanism or a causal effect. The mixed-device Theta-control
limitation remains. Independent FP64 Gram-eigenspace replay matched all
principal cosines and overlaps within 5.06e-15.
