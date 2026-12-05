# Full-sequence coda plus BPD

**Retain the accepted incumbent.** Across two independent NDIF captures, L5 plus coda passed 29/72, L6 plus coda passed 28/72, and the matched coda alone passed 28/72. The fresh incumbent passed 25/72 and the historical full-sequence coda passed 32/72. Repeating all 72 roots in one request reproduced the outcomes of the three-request run for every root and method. It did not recover the historical 32 passes. The source and visit schedule were verified. The cause of the historical difference remains unknown. [Three-request run](scores.json) · [Single-request replication](replicate/split-vs-single-request.json)

| Hybrid | Against matched coda | Against historical coda | Against incumbent |
|---|---|---|---|
| L5, 29 passes | 1 gain, 0 losses, 71 ties | 0 gains, 3 losses, 69 ties | 8 gains, 4 losses, 60 ties |
| L6, 28 passes | 0 gains, 0 losses, 72 ties | 0 gains, 4 losses, 68 ties | 8 gains, 5 losses, 59 ties |

L5 recovered the multihop birthstone–emerald–month root in both runs. Its net gain of four roots against the incumbent equals 5.56 percentage points. Three of six families improved, below the required four, and the comparison is on development data. L6 changed the token rankings but preserved every matched-coda pass/fail decision. Both hybrids scored zero on arithmetic and chain intermediates. [Paired outcomes](paired.jsonl)

Each hybrid averaged the two full vocabulary distributions from the same visit and position at visits 17, 29 and 41. All seven other ordered readouts were held exactly constant on every root. Both methods changed all 216 blended token rankings in each run. Across runs the exact token rankings sometimes varied, including duplicated decoded strings already present in the unchanged native readouts. All emitted readouts passed the official local format checks. [GPU measurements](gpu-export.md) · [Fixed schedule](protocol.md) · [Competition clarification](https://ndif.us/looped-lens-challenge/#rule-clarifications)

NDIF executed the original full-sequence coda. The local RTX executed the frozen BPD transforms and computed the mixtures from the full same-visit score vectors. The source templates passed local package tests. End-to-end hosted execution of the fitted files would require an authorized Hugging Face location and verified release terms. This comparison used only the public development bank. [Source and weight hashes](../bpd-dev/hybrid-source/README.md)
