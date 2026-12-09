# Additional frozen-translator architecture check

The unchanged ridge translator was evaluated on 32 metadata strings each
from the previously screened but previously unscored Wav2Vec2 and CLIP
architecture classes. Their selected strings were frozen before target or
small-Qwen embeddings were read, and did not overlap the original fit or
development strings. Publisher configuration blobs, official implementation
bytes, and meta-device schemas were verified.

| Additional development class | Ridge cosine | Fit-mean cosine | Shuffled cosine | Raw small-Qwen cosine |
| --- | ---: | ---: | ---: | ---: |
| Wav2Vec2 | 0.904765 | 0.849375 | 0.847504 | 0.095205 |
| CLIP | 0.886751 | 0.824770 | 0.824111 | 0.054210 |
| Equal-family mean | 0.895758 | 0.837072 | 0.835807 | 0.074707 |

Ridge exceeded the strongest mean control by 0.058686. This is a descriptive
extension to two more development classes, not a new gate or sealed
confirmation. Within-family top-1 retrieval was 21/64 for ridge, 2/64 for
shuffled correspondence and 2/64 for the mean control; centered residual
cosine averaged 0.619904 for ridge and 0.013194 for shuffled. Tensor rows
are repeated metadata observations within two architectures, not 64
independent architectures or behavioral trials. The store remains a teacher,
not independent evidence about Theta pretraining.

All 64 genuine target-store rows matched exactly; an independent PyTorch
FP64 metric replay agreed within 2.23e-16. The CPU FP32 Qwen run used the
same checkpoint and source-bound 16-prompt parity receipt as the original
fit, required 61.75 seconds including startup and input verification,
peaked at 78 C and sampled 3,975,561,216 bytes RSS. No GPU model was loaded.
Source-locked metadata and the full outputs, telemetry and audits are in
`receipts/additional_family_input/` and `receipts/additional_family_output/`.
