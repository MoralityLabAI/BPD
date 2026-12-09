# Direct small-Qwen lens conditioning

The verified Qwen3-Embedding-0.6B checkpoint generated normalized FP32
512-dimensional vectors for the exact native lens tensors `D.weight`,
`E.weight` and `R.weight`, using the pinned Theta metadata prompt. A fixed
cyclic key derangement was saved as a separate control. The base-state and
checkpoint hashes, source, key mapping and output hashes are in
`receipts/qwen_direct_lape/`.

The actual GPU run used an admitted 3,072 MiB lease, peaked at 1,255 MiB
sampled GPU use and 80 C, and exited 0 in 15.969 seconds including startup.
PyTorch reported 1,205,641,216 bytes peak allocated. The lease and GPU memory
were released. A separate CPU audit verified the FP32 shapes, finite unit
norms, hashes and exact key derangement without rerunning Qwen.

These are direct small-Qwen metadata vectors, not genuine 8B LAPE targets or
an aligned translation. They enable the separately registered pretrained
Theta engineering diagnostic; they do not satisfy the architecture-heldout
alignment gate or establish a behavioral effect.
