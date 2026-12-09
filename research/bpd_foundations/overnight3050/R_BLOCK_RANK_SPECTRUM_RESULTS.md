# Exploratory R-block rank spectrum

The R-only PCA basis was fit once using the original fit roots. The table
reports within-R gradient-energy capture; random is the mean of four fixed
nested random bases. All roots and random controls are retained.

| Rank | Original PCA | Original random | Fresh PCA | Fresh random |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.228369 | 0.072823 | 0.232702 | 0.078770 |
| 2 | 0.552764 | 0.093531 | 0.611440 | 0.104035 |
| 4 | 0.966386 | 0.176063 | 0.966630 | 0.186409 |
| 8 | 0.980778 | 0.442910 | 0.981578 | 0.451491 |
| 16 | 0.999925 | 0.826863 | 0.999858 | 0.822339 |

At rank 4, the R-only PCA also captured 0.387152 and 0.254812 of total
gradient energy in the original and fresh cohorts, versus 0.070131 and
0.048152 for the random controls. The fit spectrum's entropy effective
rank was 3.242 and participation ratio 2.887. The full singular spectrum,
all nested ranks, root values, inputs and telemetry are in
`receipts/r_block_rank_spectrum/`. Independent FP64 Gram-eigenspace and
nested-random replay agreed within 1.88e-13.

These are correlated post-result geometry observations on one unary algebra,
not behavioral repair, a new statistical gate or a native Theta tangent.
The rank roster was fixed before this readout; no rank was selected for
advancement.
