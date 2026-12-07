# TRMP-GYM-03B/C: single-forward heterogeneous backward windows

Executed on CPU with torch 2.10.0+cpu, Python 3.13.5, one thread, 1169 parameters, W=16, T=10. Reuse the independent graph fixture from torch_pilot.py. The committed fused_pilot.py and prefix_pilot.py have the same Git blob hashes as the locally executed files (see receipt_fused_compact.json). Full raw receipts supplied in downloadable archive; SHA256s retained in the compact receipt.

Run:
```sh
python fused_pilot.py > receipt_fused.json
python prefix_pilot.py > receipt_prefix.json
```

These are Python/PyTorch batched manual backward implementations, not compiled fused kernels. One full forward cache supplies trace and exact backward computation. At round t, retain adjoints only for examples whose suffix window reaches t. For a clamped source encoder, accumulate all retained source-write gradients plus initial state credit only for full horizon examples. Dense mask operates on the whole batch with zeroed inactive adjoints; compact gathers active rows; sorted prefix permutes cached states once and shrinks a contiguous view. Readout gradients remain available even at zero horizon. With vanilla clipped SGD, zero grads match disconnected grouped gradients; optimizer momentum/weight decay semantics for unused parameters need separate validation.

## 03B
84 dtype/seed/schedule/backend configurations, 98,196 scalar gradient comparisons; max abs 4.47e-8, forward logit error 0. 03C: 42 configurations, 49,098 gradient elements, max abs 5.96e-8. Counts are correlated parameter-level parity checks, not independent experimental units. Tested FP32/FP64, all-zero/full, fixed, random mixed including arbitrary windows, trace schedules. Peak process RSS 348.5 MiB (B) and 367.4 MiB (C), not per-backend memory comparison.

5 rotating timing blocks of 24 updates on one development root in B, warmup before blocks. CPU milliseconds/update: grouped fixed 1.936, grouped full 2.885, grouped random 3.099, dense mask random 2.076, compact fixed 2.130, compact full 3.266, compact random 2.326, compact trace 2.409, compact sham 2.327. Compact random ~25% faster than grouped random; dense mask ~33% faster. Dense mask executes B*max(k) row-rounds, compact/prefix execute sum(k); grouping performs one forward per partition, the total example-forward count is the same, but multiple batch executions create overhead. Manual cache retains all forward states, unlike ordinary truncated autograd. No causal attribution of timing difference to any one kernel without profiling.

Train under ~120 ms process CPU budget per run (stop after first update crossing cap; observed 120.007–126.168 ms), independently tune 7 families x 3 learning rates on three dev roots with IID loss only, randomized execution order. Eight fresh exploratory roots, 256 OOD examples/root. No stream exhausted. Data prep/model setup/evaluation and tuning excluded from timed training; learning rate choice and step count may vary on replay. Timed trial measures compute including all allocation and optimizer work, not end-to-end project cost.

| Arm | OOD acc | Avg updates |
|---|---:|---:|
| Grouped fixed | 94.43% | 60 |
| Compact random | 92.92% | 51.5 |
| Compact fixed | 92.68% | 56.75 |
| Grouped full | 91.31% | 40.625 |
| Compact full | 90.58% | 36.875 |
| Compact trace | 88.09% | 48 |
| Grouped random | 84.72% | 37.25 |

Trace vs compact fixed -4.59 pp; vs stronger grouped fixed -6.35 pp. 48-update equal exchange-dose diagnostic at trace LR: compact trace 88.92%, compact sham 87.84%, compact fixed 88.48%. Trace vs sham +1.07 pp (6/8), vs fixed +.44 pp (4/8, 2 ties); neither clears proposed 2pp floor. Fixed-step diagnostic not equal time; trace ~118ms, sham ~112ms, fixed ~102ms.

## 03C crossover and fresh roots
4 rotated blocks of 16 updates at each batch size on single development root. Dense mask fastest at all measured B for W=16; no evidence this extrapolates across widths/CPU/GPU. Timing (ms/update):
| Batch | Grouped random | Mask random | Compact random | Prefix random |
|---:|---:|---:|---:|---:|
| 16 | 3.258 | 2.181 | 2.426 | 2.298 |
| 64 | 5.253 | 5.226 | 5.655 | 5.411 |
| 128 | 7.484 | 6.659 | 8.119 | 8.793 |

Choose mask backend using development timing at batch 16. Independently tune each of 5 families x 3 LRs x 3 dev roots; IID loss selection. New eight roots, approximate 120ms process CPU budget (120.037–122.702ms), 256 OOD/root. All fit in pre-generated stream.

| Arm | OOD acc | Avg updates |
|---|---:|---:|
| Grouped fixed | 91.65% | 59 |
| Grouped full | 91.16% | 39.5 |
| Mask trace | 90.53% | 52.75 |
| Prefix random | 89.55% | 51.125 |
| Mask random | 89.26% | 55.375 |

Mask trace vs grouped fixed -1.12 pp (3/8); 48-update diagnostic at common trace LR: trace 88.77%, exact per-batch exchange-dose random sham 90.33%, grouped fixed 89.31%. Trace vs sham -1.56 pp (2/8). Mean CPU time 110.5 vs 108.1 vs 97.9ms. Equal logical round dose, dense mask charges actual max-window row-rounds. Sham copied trace's per-step exchange counts and used random donors/recipients on its own trajectory. Separate fixed-step and timed trials avoid implying both dose and CPU equality simultaneously.

## EvalMath gate
Independent unit teacher/data/model initialization root, n=8 per stage, 256 OOD cases per root. Proposed +2pp floor from earlier exploratory campaign. Matched sham floor unresolved, no confirmatory power computation; 8 roots insufficient for distribution-free high-confidence sham-tail estimation. All arms, timing blocks, tuning metrics, schedules, seeds and outcomes retained in raw receipt; compact receipt contains rounded timing and OOD counts. B primary trace vs strong fixed and exact dose sham; C followup compares alternative kernels and trace against fixed/sham after B result. B 21 LR candidates, 7 time-matched families, 3 dose-matched arms; C 15 LR candidates, 5 time-matched families, 3 dose-matched arms, 4 kernels x 3 batch sizes. Exposure exploratory throughout. Reserved 610000..610063 untouched; ARG-03-N seal unchanged. REDESIGN_OR_PILOT_ONLY. No actual BPD decomposition or upstream TRMP reproduction, no data promotion.

## Next stage
Keep grouped fixed as strong default for uniform horizons and dense mask for heterogeneous horizons at this fixture shape. Kernel crossover should be checked across model widths, graph sparsity, batch shapes, optimizer/precision and hardware, with longer repeated blocks and per-backend memory. Avoid repeatedly tuning trace-only policies on this same fixture. Next independent research question: compare verified task-repair or lookahead-loss signals from genuine native BPD components against equal-rank, norm-matched random subspaces, fixed-window training and optimized random routing. First establish independent PyTorch autograd parity and power/sham calibration on a new graph family or native constraint task. Test whether actual component interventions add task utility above optimizer and compute controls. Only open the reserved confirmation after a prospective effect floor and sham calibration are met. 
