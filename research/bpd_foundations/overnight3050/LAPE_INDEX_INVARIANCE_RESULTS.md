# Exploratory layer-index invariance

Across the six already exposed development classes, accepting any target
with the same normalized tensor role and shape increased translated
within-family top-1 retrieval from 0.338542 for exact identity to 0.489583.
The shuffled-correspondence values were 0.041667 and 0.062500. Numeric
dot-delimited components alone were normalized; no other name or shape
differences were discarded.

Five classes contained at least one same-role/different-index pair, with
69 such pairs in total. Their equal-family mean same-role cosine was
0.999392 for small-Qwen, 0.986044 for the 8B store, 0.999967 for the
translated vectors and 0.999996 for shuffled correspondence. For
different roles matched on shape in those same five classes, the respective
equal-family means were 0.870927, 0.846001, 0.957533 and 0.997235.
One class had no same-role pair and was excluded only from that paired
summary; all six were included in retrieval. Full family counts and values
are retained in `receipts/lape_index_invariance/`.

The patterns are consistent with a strong shared direction and high
similarity across index changes, especially after translation; the small
role-separation gap in the shuffled control also shows why raw cosine alone
is insufficient. The data are repeated tensor metadata within six classes,
already exposed to earlier scores. This is exploratory, not a significance
test, functional claim or behavioral outcome. An independently written
PyTorch FP64 replay matched family metrics within 6.67e-16.
