# Genuine Qwen-to-Theta LAPE alignment

The fixed `FAMILY_TRANSLATION_PLAN.md` selected 256 fit tensors from eight
published architecture classes and 128 development tensors from four
other classes. Their metadata was selected by exact key/shape membership in
the publisher-verified bundled index before reading target vectors. Repeated
canonical strings shared by candidate families were excluded before the
split. The held-out classes are MobileBERT, ConvNeXt, BEiT and Swin. This is
an architecture-class split, not a guarantee that the architectures or their
pretraining corpora are statistically unrelated.

Published configuration files were checked against their pinned Git blobs;
the installed Transformers architecture implementations matched the
immutable 4.57.6 release bytes. A second process re-instantiated the schemas,
reselected the eligible strings and checked source bytes. It used the same
Transformers implementation, so it is not an independent reimplementation
of those architectures. All 398 metadata prompts were 71–91 tokens.

The real 16-prompt CPU FP32/CUDA FP16 Qwen parity check passed, minimum
cosine 0.9999941. The first full CUDA collection stopped at the 87 C limit
before writing paired output. A separate CPU FP32 run then completed all
384 pairs and 14 native tensors in 287.78 seconds of inference; maximum
sampled temperature was 85 C and maximum sampled RSS 3.39 GB. No GPU lease
was active during that CPU run.

| Held-out family-average cosine | Value |
| --- | ---: |
| Direct small-Qwen | 0.057959 |
| Fit-family mean | 0.803169 |
| Shuffled correspondence | 0.803394 |
| Ridge translation | 0.868533 |

Ridge exceeds the strongest control by 0.065139, meeting the preregistered
0.05 observational alignment criterion. Per-family scores are preserved;
the average is over four classes, not 128 independent architectures. The
target-store audit compared all 384 saved target rows against exact 8B-store
rows with zero maximum difference and independently reproduced all reported
scores exactly. This establishes an alignment result on this fixed split,
not functional compatibility, pretraining-data separation, or behavioral
improvement.

The resulting FP32 direct, translated, shuffled-correspondence, shuffled-key
and mean dictionaries were cached for the exact three-tensor RLT lens and
the reconstructed 11-tensor native TRM state. Independent arithmetic
reconstruction differed by at most 7.44e-9. None of these 14 exact custom
metadata strings occurred in the bundled index, so no genuine 8B reference
vectors were fabricated. Cache vectors are generated embeddings, not model
weights. Raw paired data, lineage, family audit, controls, process telemetry
and failures are retained in `receipts/family_translation_output/` and
`receipts/family_translation_input/`; the native TRM weights remain local.
