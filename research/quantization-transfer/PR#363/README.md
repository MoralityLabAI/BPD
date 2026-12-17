# CPU quantization transfer and training-overlap audit

[PR #363](https://github.com/MoralityLabAI/BPD/pull/363) · [`11964db205a6ceef47742e13dbfa61b83cae8061` source](https://github.com/MoralityLabAI/BPD/tree/11964db205a6ceef47742e13dbfa61b83cae8061)

Weighted rank-2 was +2.95 pp overall versus SVD; the gain missed the gate and tested affine tables overlapped training.

Each of the 10 PR files is preserved by original Git blob under [contents](contents/). Use the pinned original checkout for dependencies, relative paths, and replay. Research snapshot only; no experiment or confirmation is run by this archive.
