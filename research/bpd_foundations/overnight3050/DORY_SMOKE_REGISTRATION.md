# Dory state-delivery engineering smoke

This registration precedes the smoke. It does not authorize a behavioral
readout, tuning, or any claim that the Dory component gate passed.

Use the historical Q4 checkpoint SHA-256
`7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`,
the historical native stream reader, two loops and four GPU-offloaded layers.
Reconstruct engineering-only native TRM seed 1261891 with eight teacher updates.
Select the first length-three pre-intervention state and the first state with
the opposite bit. Use identical fixed task text for both. Project the 128 H/L
coordinates to Dory's 2560-dimensional l_out-55 with seed 71401, normalize,
and write a displacement equal to 5% of the baseline site's norm. Compare
one unpatched forward with one true-state and one wrong-state forward. Check
exact writeback and finite l_out-95 response changes. The smoke passes only if
both perturbations change the downstream state by more than 1e-7. These are
engineering checks, not causal behavioral evidence.

Launch only under a real 3072 MiB VRAMorama lease. Torch is CPU-only in this
process (CUDA is hidden); Dory is the sole GPU model. An external watchdog
checks the lease, 82 C hard stop, 2 GiB host free-memory floor, 2 GiB output
cap and absolute deadline. The Linux worker independently stops its own
process group on the temperature limit, a 6 GiB native RSS cap, 2 GiB Linux
available-memory floor, a stop marker or a 180-second worker deadline.
All partial logs and stops are retained. The worker uses no cached Dory
feature as a substitute for a fresh forward.
