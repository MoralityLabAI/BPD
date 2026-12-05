# BPD-T03 development replay

The official CPU audit passed **50,526 checks** over **49,920 archived predictions** with **zero failed rows**. Six gyms each contributed two calibration roots and two comparison roots. The 13 arms each had 160 rows per root (eight cases, four signed edits, five horizons), for 24,960 comparison rows and 7,680 comparison rows across the four primary arms. All six ZIP digests matched their GitHub Actions metadata. The five source SHA-256 commitments matched files fetched at the run's source commit. [PR 249](https://github.com/MoralityLabAI/BPD/pull/249) · [Native development run 47494053060](https://github.com/MoralityLabAI/BPD/actions/runs/47494053060)

| Gym | Lowest primary MSE | Lowest control MSE | Lowest control MSE excluding privileged controls | Native exact at depth 64 |
|---|---:|---:|---:|---:|
| ARC-style | v1 · 1.20410e-9 | Native JVP · 6.60982e-13 | Random basis · 1.25639e-9 | 0/16 |
| BLC permutation | v2c · 2.68036e-5 | Random basis · 2.68409e-5 | Random basis · 2.68409e-5 | 5/16 |
| CTC absorption | v1 · 4.49493e-4 | Native JVP · 4.15156e-4 | Random basis · 4.49468e-4 | 9/16 |
| CTC periodic | v2c · 1.00863e-3 | Zero · 1.01158e-3 | Zero · 1.01158e-3 | 7/16 |
| Storyworld | v1 · 2.65295e-12 | Native JVP · 9.23766e-14 | Legacy v2 · 8.67357e-12 | 16/16 |
| Sudoku4 | v2c · 3.16723e-7 | Random basis · 3.04418e-7 | Random basis · 3.04418e-7 | 0/16 |

Means weight the two comparison roots equally. v1 and v2c each had the lowest primary error in three gyms. v2c beat the lowest-error control by 0.139% on BLC permutation and 0.292% on CTC periodic. On Storyworld, the only gym above 80% native exact at depth 64, the strongest control (privileged native JVP) had about 29 times lower MSE than v1, and both errors were below 3e-12. All 36 registered EvalMath comparisons returned `REDESIGN_OR_PILOT_ONLY`. These are descriptive results from the archived BPD native development pilot. They confer no scientific winner or Inkling contest score. [Registered results](https://github.com/MoralityLabAI/BPD/blob/5cf6e599e321166e84e2aaf7375bf1defb0d2255/tournament/T03_RESULTS.md)

The 13 archived arms include native v1, the covariance-weighted finite Krylov arm v2, the contextual first-response arm v2b, the paired multistep operator dictionary v2c, legacy v2/v2b/v2c, PCA, adjoint-only, random basis, full rank, zero, and native JVP. Native JVP and full rank have privileged access. Random signed edits are part of each arm's evaluation. The archive supplies no stand-alone shuffled-prediction arm. A missing prediction would count as MSE 4 and remain in its denominator. [Run registration and arm definitions](https://github.com/MoralityLabAI/BPD/blob/6c8dfebb981799abb0e231f16887b5d77c9b5c7b/tournament/trm_t03/README.md)

The [official audit](official-audit.json) preserves all aggregate arm losses, published preflight results, and the post hoc nominal-edit stability diagnostics. The fitted v2 transition had spectral radius above 1 on 10 of 12 comparison roots. Scaling the archived matrices in the audit's two fixed post hoc diagnostics usually brought error back near the zero-effect baseline. Those diagnostics reuse exposed targets. The original entrant scores come from archived predictions under the registered protocol. [Official audit routine](https://github.com/MoralityLabAI/BPD/blob/5cf6e599e321166e84e2aaf7375bf1defb0d2255/tools/audit_bpd_t03.py)

The [root and arm replay](root-arm-replay.json) records the independently recomputed losses and denominators by root, arm, action, and horizon, together with seeds, prediction and target commitments, archive provenance, and per-arm failure records. The replay used CPU only and read the six development archives. The official verifier hashed the archived teacher bytes for integrity. There was no separate checkpoint acquisition, model inference, new training, or access to protected historical cohorts.
