# Neon handoff: BPD-GDK-GYM-01

Repository: https://github.com/MoralityLabAI/BPD
Branch: research/goose-gdk-bpd-kit-20261201
PR: https://github.com/MoralityLabAI/BPD/pull/213
Gym: https://github.com/MoralityLabAI/BPD/blob/research/goose-gdk-bpd-kit-20261201/apps/goose-gdk/research_gym.py

Mission: establish whether native BPD causal sample selection helps a small tied recurrent model after charging its selection cost. Preserve null and negative results. Run CPU-only, one Torch thread, no GPU queue use. Never access ARG-03-N sealed tests.

1. Fetch branch, record exact HEAD, use a separate clean worktree, confirm CPU Torch and NumPy. Do not overwrite existing outputs. Run Python unit tests, then the five existing bridge profiles and curriculum replay; inspect previous CI and verify new Rust tests. Existing 17 curriculum records are candidate-only.
2. Execute the gym smoke at 0.5 CPU seconds/arm. Inspect cells.jsonl and summary.json. Confirm full source SHA binding, deterministic data digests, fixed update counts, dose and restoration tolerances, independent arm scoring and all evaluation depth results. Report zero-update arms and overruns.
3. Run the full development campaign under the fixed plan, first presentations, then CPU. Four task families, eight seeds, six selectors, 4/8/12-pass evaluation, identical warmup within each root/task. Use 2 CPU seconds/arm, one process at a time. Record actual CPU, wall time, selection cost and number of updates. No post-hoc budget retuning. Keep all receipts; if interrupted, record last completed cell and rerun in a new directory with the same plan.
4. Independently recompute accuracy/NLL differences from cells.jsonl. For each task and protocol compare BPD-net vs uniform, ordinary loss, exact final-head gradient norm, BPD raw, shuffled net. Root is the statistical unit; tasks within a root are correlated. Report paired root-level differences, median, sign counts, bootstrap confidence intervals by resampling whole root blocks, and all failures. Depth-4 NLL vs head-gradient under equal CPU is the primary exploratory endpoint; accuracy and OOD depths are secondary. Report selection time, completed presentations, and any sample-selection overlap or class imbalance if reconstructable from the frozen seeds. Do not invent resource measurements or treat a non-significant result as equivalence.
5. Review source for confounds: SVD factors rather than learned BPD, single-pass equal physical L2 but no sphere matching, one orthogonal sham direction per component, finite root count, toy recurrent width, selection from frozen warmup, CPU soft deadlines. Run two same-runtime fixed-presentation smoke repeats; compare deterministic fields, excluding timing fields. If parity/dose/restoration fails, stop and retain error; fix the harness before new outcomes. Freeze any redesign before collecting new development roots.
6. Add a report and raw receipts to a new evidence branch/PR or attach artifacts if too large; include exact command lines, runtime versions, git hashes and summary verification. Do not merge #213, train Baby Goblin, publish private data or unseal any split. Candidate pretraining exports must exclude these development/evaluation tasks and descendants until separately approved. No production RL/SFT claims.

Commands (PowerShell, from root of a clean BPD worktree):
```powershell
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python -B -m unittest discover -s apps/goose-gdk/tests -v
python -B apps/goose-gdk/research_gym.py --mode smoke --protocol both --cpu-s 0.5 --out ../bpd-gym-smoke
python -B apps/goose-gdk/research_gym.py --mode development --protocol presentations --out ../bpd-gym-presentations
python -B apps/goose-gdk/research_gym.py --mode development --protocol cpu --cpu-s 2 --out ../bpd-gym-cpu
cargo test --manifest-path apps/goose-gdk/Cargo.toml
```

Deliver a show-your-work appendix: hypothesis and competing explanations, frozen comparison table, exact treatment and dose match equations, source/fixture hashes, ledger by root, compute accounting, independently checked effect calculations, failure taxonomy, and the smallest next experiment that could change the conclusion. Recommend a fresh preregistered confirmation only if the development results justify it; never promote from this gym.