# BPD-NR02: Numerical Perturbation Amplification Gym (Root 1262410)

Bounded RTX 3050 GPU diagnostic investigating the numerical conditioning of recurrent BPD interventions on exposed root `1262410`, branched from verified NR01 commit `047df32ec1b5b93a4a1e38a7316dfcb2c2e206da`.

## Key Finding

The historical `-50.78125 pp` cross-host swing on root `1262410` is **not** a GPU hardware effect, **not** a recurrent forward-pass instability, and **not** a chord-geometry failure:

- **Shared-checkpoint controls (Phase 1, 12 fits on RTX 3050)**: Running the 5080 CPU checkpoint (`coherent_A`) on the RTX 3050 reproduces the historical 5080 outcome to the exact integer on all 14 held arms (`+4.6875 pp`, `selected=grid4`, `adaptive=28/128`, `grid4=22/128`, `grid0=19/128`, 3/3 exact repeats). Running `coherent_B` reproduces the historical 3050 outcome (`-46.09375 pp`, `selected=grid0`, `adaptive=17/128`, `grid0=76/128`, `grid4=14/128`, `141/159/90` flips, 3/3 exact repeats).
- **Causal isolation**: Crossing only teacher weights (`crossed_B_teacher_A_prefix`, `||Δ||₂ = 7.34e-6`) causally reproduces the instability (`-50.78125 pp`, `selected=grid0`, `grid0=82/128`), whereas crossing only prefix states (`crossed_A_teacher_B_prefix`, `||Δ||₂ = 7.17e-4`, ~98× larger) remains in the `grid4` basin (`+2.34375 pp`).
- **Amplification mechanism (Phase 2 & 3, 90 perturbation fits)**: Under coherent A's frozen lens before refitting, **zero argmax flips** occur across all 102 fits (`pre_refit primary = +4.6875 pp` everywhere). The instability arises purely from a sharp **AdamW direction-lens bifurcation (steps 44–64)** that amplifies `7.34e-6` weight perturbations by `~1.3e5×` in lens weights (`~4.5e6–1.1e7×` in logits) into a second `grid0` attractor, magnified by the discrete `grid4 → grid0` train baseline switch. Norm-matched random directions also trigger the same `grid0` attractor at `1.0×–4.0×` (`12.5%–37.5%`).

Confirmation remains **SEALED** and the original RLT-GPU-04 scientific verdict (`PILOT_EFFECT_BELOW_FLOOR`, BLOCKED) remains unchanged.

## Deliverables

- [PROTOCOL.md](PROTOCOL.md) — 3-phase protocol, bounds, and safeguards.
- [gym.py](gym.py) — Executable perturbation gym preserving exact GPU-04 FP32 arithmetic, 96-step schedules, geometry, and 14 arms.
- [supervise.py](supervise.py) — RTX 3050 GPU watchdog supervisor (3 GiB VRAMorama lease, 2 GiB allocator, 4 GiB host, 2 GiB output, 71 °C cooldown / 82 °C hard stop, 120-min wall limit).
- [analyze.py](analyze.py) — Causal decomposition, transition detection, and dependency-free SVG plot generator.
- [test_nr02.py](test_nr02.py) — CPU regression test suite (also wired into `.github/workflows/bpd-rlt-gpu04-nr02.yml`).
- [results/RESULTS.md](results/RESULTS.md) — Full experimental report and mechanism decomposition.
- [results/SUMMARY.json](results/SUMMARY.json), [results/all_fits_table.csv](results/all_fits_table.csv), [results/all_fits_table.json](results/all_fits_table.json), [results/execution_summary.json](results/execution_summary.json) — Sanitized aggregate & per-fit data and watchdog summary.
- [plots/phase1_controls.svg](plots/phase1_controls.svg), [plots/perturbation_response_curves.svg](plots/perturbation_response_curves.svg), [plots/amplification_decomposition.svg](plots/amplification_decomposition.svg), [plots/optimizer_bifurcation_trajectory.svg](plots/optimizer_bifurcation_trajectory.svg), [plots/stage_amplification_ratios.svg](plots/stage_amplification_ratios.svg).
- [MANIFEST.json](MANIFEST.json) — SHA-256 reproducibility manifest.

## Commands

```powershell
# CPU regression tests
$env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
python -B -m unittest research.bpd_foundations.rlt_gpu04.nr02.test_nr02 research.bpd_foundations.rlt_gpu04.test_experiment -v

# Supervised RTX 3050 run (requires explicit authorization + live 3 GiB VRAMorama lease)
vramorama run --vram 3G -- python -B -u -m research.bpd_foundations.rlt_gpu04.nr02.supervise `
  <out_dir> `
  --ref-a research/bpd_foundations/rlt_gpu04/nr01/results/WIN_RTX5080_CPU_REF_20261210/transfer/cpu-reference/cpu-reference-1262410.npz `
  --ref-b <local_3050_cpu_ref_npz> --max-minutes 120

# Regenerate analysis & plots
python -B -m research.bpd_foundations.rlt_gpu04.nr02.analyze <out_dir>/nr02-full `
  --out-results research/bpd_foundations/rlt_gpu04/nr02/results `
  --out-plots research/bpd_foundations/rlt_gpu04/nr02/plots
```
