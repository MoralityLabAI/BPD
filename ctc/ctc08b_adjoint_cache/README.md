# CTC-08b-J: reusable joint-adjoint nonlinear equilibrium cache

This separate variant preserves the existing CTC-08 low-rank studies and tests amortizing a learned nonlinear observable subspace and task adjoint over novel right-hand sides. Synthetic CPU development only. No native transformer execution, physical CTC, complexity collapse or confirmation claim. Fixed A, U, gamma, w and J; varying b only. F and J0-vector calls have unequal wall cost. The structural auditor knows U, gamma and the global contraction bound. FP64 bounds with additive numerical margin, not interval-verified arithmetic.

CTC-08: 36 independent roots, 216 arm records. Learned rank recovered 36/36; max projection error 1.032e-9; max readout error 4.72e-11. Anderson and learned certify 36/36, at 305 and 2762 calls respectively. Privileged certifies 36/36 (1898 calls), forward 15/36 (6462), linearized 0/36 (1608), random 0/36 (3962). All bounds cover the reference error.

CTC-08b-J: 36 fresh independent roots, 64 novel b inputs/root. All six methods certify 2304/2304 at prefix 64, setup and failed candidates included. Linear-only control is post-hoc exposed-data analysis. The 64 inputs are repeated observations on a root.

| Method | Calls | Calls/answer | Mean us/answer | Median cache bytes |
|---|---:|---:|---:|---:|
| Learned | 5695 | 2.472 | 115 | 10452 |
| Anderson | 18182 | 7.891 | 347 | 0 |
| Warm Anderson | 19455 | 8.444 | 321 | 768 |
| Random | 13060 | 5.668 | 225 | 10452 |
| Dense | 8070 | 3.503 | 44 | 81920 |
| Linear-only | 10818 | 4.695 | 166 | 1536 |

Learned wins on query count on all 36 roots vs Anderson, dense and linear-only. 1505 predictions use only the cached linear adjoint and F(0); 799 need a further nonlinear evaluation. Random and linear-only fall back 799 times. Dense wins local wall time. No generic speedup claim. Changing the transition map invalidates the cache.

Run:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python experiment.py results.json
    python experiment.py replay.json
    python amortized.py amortized_results.json
    python amortized.py amortized_current_replay.json
    python linear_control.py linear_results.json
    python linear_control.py linear_replay.json

14,040 non-timing arm records matched replay; 7 local regression tests passed. Complete source/receipts/tests/preflight archive ctc08_low_rank_cpu.zip SHA-256 d3930c7812c70f80ca6b094c616823074f237aaccac0f3906b2ff633946535a3. Large raw archive pending Git import; reproducible runners and aggregate receipt tracked here. No CI receipt yet.

Post-hoc strict EvalMath cost diagnostic using pinned preflight blob 0ff062f76f5534d9f18425f986ae3e750397f50c returned REDESIGN_OR_PILOT_ONLY (exit 2): heldout_unsealed and sham_quantile_uncalibrated. Mean root-level cost reduction 0.66415; all observed paired random-cost sham differences zero; n=36 cannot establish the 95/95 sham floor. Diagnostic effect floor 20%; no physical intervention or native causal claim. No protected roots accessed, no API or GPU use.
