# LT-07U: fixed-request precision audit

Separate from Terra LT-08. LT-07T successfully replayed the original native
L archive and diagnosed simulated-null threshold drift; there is no new
operational monitoring claim. LT-07S recorded 0/240 ordinary local BF16
addition deliveries at 1% tolerance. LT-07I showed 21/21 successful
persistent deliveries with BF16-represented parameters promoted to FP32,
on one exposed board, with a change to clean compute semantics.

The present audit holds the benign requested delta fixed. On retained
clean FP32 inputs, compute the original FP32 requested local write.
Round the base to BF16. Separate request-cast and addition-storage
error, including their cross term. Compare ordinary BF16 addition to
the minimum elementwise distance from the exact target to the BF16
lattice and to ordinary FP32 accumulation on the represented base.
The lattice quantity is a diagnostic lower bound, not a new edit,
a recommended alternative request, or a native behavioral outcome.
No direction, dose, precision budget or monitor threshold is optimized.

CI reuses the admitted S architecture fixture and original L local
projection archives. Recheck hashes, delivery and score replay. Report
every arm, including representability failures. The L base is rounded
from saved FP32 outputs, not a native BF16 trajectory. No new roots.

Local follow-up: both SHA-locked cached checkpoints, exposed LT-07K seeds
761202 and 761205, pulse at visit 20 and persistent modes. Compare native
BF16 execution with the same BF16-represented weights promoted to FP32.
Keep exact zero-hook full-head/coupled parity separately in each path.
Record actual per-visit delivery and clean precision drift; no causal
behavior endpoint. Do not equate the promoted compute path with native
BF16. Run one arm per process using the 25-second/6-GiB sampled watchdog:

    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/resource.json python -m Manifold.gym.looptrace07_native.precision_native --model gaoxin492 --checkpoint PATH_TO_STEP_21700 --seed 761202 --mode pulse --out OUT/arm

Use a distinct output folder per model/seed/mode. No automatic checkpoint
download, new training, new independent data, or confirmation.
