# CPU allocation and native clean/hidden/input restoration factorial

- [Original PR #267](https://github.com/MoralityLabAI/BPD/pull/267) · [pinned source `81fd9c2a3a4fc5203d1ecf18e0d398cf8089c402`](https://github.com/MoralityLabAI/BPD/tree/81fd9c2a3a4fc5203d1ecf18e0d398cf8089c402)
- Native CV-08 makes clean X restoration kind of effect measurable (+3.49 pp); state-only arms missed +2 pp. Privileged inputs and full tensors are diagnostics, not learned causal repair.
- Observed successful original-head checks: CodeQL, cpu-math-and-donor-contrast, Analyze (c-cpp), Analyze (python), Analyze (actions).
- 37 original changed files are preserved with their paths and Git blob IDs under [contents](contents/). Replay from the pinned checkout; workflows in this archive are inert.
