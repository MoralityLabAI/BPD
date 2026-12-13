# BPD-TRIAD-CL-01: Triadic Looping, Pulled-Back Latent KCCL, Frozen `Theta-200M`, and Verifier-Gated `Inkling-2-Mini` Teacher Dialogue

Research bundle on branch `research/bpd-triad-cl-01` (stacked cleanly on `BASIL-THETA-01` commit `a946d0e7`).

See [`RESULTS.md`](RESULTS.md) for the complete scientific report, exact mathematical witnesses, 64-root EvalMath (`bc45006d`) strict preflight verdicts, real frozen `Theta-200M` (216M, FP32 CPU) 8-root continual-learning witness, live `Inkling-2-Mini` (`$0.00` free tier) multi-turn verifier-gated teacher dialogue harvest (`120` items including 24 live Lean 4.34.1 compiler-in-the-loop dialogues), and the audited co-resident GPU contention blocker receipt for native `Rhine-AI/basil-1b` GPU execution.

## Contents

- `cpu_triadic_cl_gym.py`: Track 1 — 64-root CPU FP64 Triadic + Pulled-Back Latent KCCL + JESTA-02 + NAN-THETA-03 + TGB-02 continual-learning gym and EvalMath pilot generator.
- `track1_frontier_ablation.py`: Track 1.2 — 32-root aligned-vs-unaligned TGB-02 noncommuting fusion frame ablation (`r=52`) and 24-root KCCL $\lambda$ Pareto frontier.
- `theta200m_cpu_cl_witness.py`: Track 1.5 — Real SHA-256-verified frozen `weightspacelabs/theta-200M` (`216M` params, FP32 CPU) 8-root sequential continual-learning witness with bisection dose-matched sham.
- `teacher_dialogue_harvest.py`: Track 2 — Live free-tier `thinkingmachines/Inkling-2-Mini:peft:65536:free` multi-turn Student-Failure $\to$ Exact-Verifier $\to$ Teacher-Repair harvester (including live Lean 4.34.1 `lean.exe` compiler-in-the-loop repair; stores raw dialogues strictly outside Git).
- `basil_triadic_cl.py`: Track 3 core primitives — `TriadicLoopWriteWrapper` (`139,268` params on `backbone.loop_write`), `KCCLLatentProjector` (exact Woodbury), and `compute_basil_loop_gram` (`NAN-THETA-03`).
- `verify_triadic_bridge.py`, `train_basil_triadic_cl.py`, `eval_basil_triadic_cl.py`: Track 3 native `Rhine-AI/basil-1b` (`1.0B`) CUDA audit, 3-stage zero-replay sequential CL trainer, and exact same-checkpoint gate-ablation evaluator (ready to launch under VRAMorama once GPU clears below `75°C`).
- `make_plots.py`: Pure-stdlib vector SVG figure generator (`plots/fig1..fig3`).
- `test_triad_cl01.py`: 9-test CPU unit, receipt integrity, zero-secret, sealing, and SVG XML verification suite.
- `results/`: Sanitized JSON receipts and pinned EvalMath (`bc45006d`) strict preflight reports.
- `plots/`: Vector SVG figures (`fig1_cpu_64root_triadic_kccl.svg`, `fig2_teacher_dialogue_harvest.svg`, `fig3_real_theta200m_and_frontier.svg`).

## Quick Reproduction (CPU / Tests / Plots)

```bash
python -m unittest -v research.bpd_foundations.triad_cl01.test_triad_cl01
python -m research.bpd_foundations.triad_cl01.cpu_triadic_cl_gym --n-roots 64 --out-dir research/bpd_foundations/triad_cl01/results
python -m research.bpd_foundations.triad_cl01.track1_frontier_ablation
python -m research.bpd_foundations.triad_cl01.theta200m_cpu_cl_witness --n-roots 8
python -m research.bpd_foundations.triad_cl01.make_plots
```

## Native Basil-1B GPU Commands (Run Once RTX 3050 Clears Below `75°C`)

```bash
vramorama run --vram 3072M --guard-power 30 -- python -m research.bpd_foundations.triad_cl01.verify_triadic_bridge
vramorama run --vram 3072M --guard-power 30 -- python -m research.bpd_foundations.triad_cl01.train_basil_triadic_cl --arm seq_kccl_theta_triadic_teacher --out research/bpd_foundations/triad_cl01/results/track3_train_seq_kccl_theta_triadic_teacher.json
vramorama run --vram 3072M --guard-power 30 -- python -m research.bpd_foundations.triad_cl01.eval_basil_triadic_cl --label seq_kccl_theta_triadic_teacher --ckpt <triad-cl01-runs>/seq_kccl_theta_triadic_teacher/stage3_bool_ckpt.pt --gate-mode live --out research/bpd_foundations/triad_cl01/results/track3_eval_seq_kccl_theta_triadic_teacher.json
```

## Security & Custody Guarantees

- API credentials are never stored, logged, or committed anywhere in this repository.
- Raw teacher dialogues, model checkpoints (`.pt`), and raw telemetry JSONL logs remain strictly outside Git (`triad-cl01-runs/`).
- `BASIL-GAUNTLET-01` `confirmatory_reserved` (128 roots) remains 100% sealed (`confirmatory_reserved_touched = false`, `0` prompt collisions).
