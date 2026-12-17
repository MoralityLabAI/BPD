# Paired coda and BPD development evaluation

Use the original coda's ten visit labels, 12, 17, 24, 29, 36, 41, 42, 44, 46 and 47. At the three visits to physical layer 17, compute the full-sequence coda readout and the fitted BPD readout independently from the same visit at the same designated position. Apply FP32 softmax to each vector over 200,058 text tokens, average the probabilities with equal weights, and take ten token IDs in descending order. Use BPD L5 in the first candidate and BPD L6 in the second. The original coda runs unchanged at visits 12, 24 and 36. Its native late readouts remain at 42, 44, 46 and 47. This schedule, mixture and choice of arms were fixed before scoring the hybrids.

Score the 72 registered public development roots with the organizer's local exact matcher. Compare each hybrid with the same-run coda, the archived 32/72 coda, and the most recent unchanged incumbent. Preserve every output and root outcome. The held-back bank stays closed.
