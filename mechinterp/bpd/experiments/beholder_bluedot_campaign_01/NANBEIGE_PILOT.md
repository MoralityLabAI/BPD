# Nanbeige pilot (campaign start, GPU)

Existing shards only (nb43_dev_sample_shard 336 records / 56 roots x 6 visits, 32-dim fp16
bibae codes; inky 288 / 48 roots loaded, unused in this run). Tiny SSE last-visit
transition-class prediction, root-disjoint 70/30 seed 0, 100 epochs.

Corrected run (first run had train/test leakage: evaluated on training split, test_acc 1.0
discarded): held-out acc cuda 0.6471, cpu 0.7059, clock majority baseline 0.5294 on 17 held-out
roots; train loss ~0.097 overfit. n too small for claims; REINFORCE_WRONG absent from
last-visit labels in this sample (4 classes present). GPU vs CPU mixed (cpu higher here);
device nondeterminism noted. Zero cryptanalytic content; sealed untouched.
