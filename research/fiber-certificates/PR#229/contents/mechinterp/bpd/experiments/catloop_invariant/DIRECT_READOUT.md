# CATLOOP-13 direct latent readout

Upstream: [CATLOOP-13](https://github.com/MoralityLabAI/LoopedTransformers/blob/faeaec306c05a2fd5bd9cbb1abc5daab86c50bf4/research/catloop/QUOTIENT.md). Frozen six-dimensional recurrent weights; no additional model training. The upstream development selection recovered swap for all eighteen models. This audit reproduces the original lookahead signatures and metrics, then learns a ridge linear decoder from fit-only hidden states to predict the actual model's swap bit. A constrained version first removes the actual current scalar head direction. Controls use a calibrated random head-null feature and shuffled fit labels. The abstract state and transition tables are fitted independently for each variant on the fit bank. Direct readout uses zero extra recurrent steps.

The original ordinary and long readouts were already exposed by CATLOOP-13; these are post-hoc development diagnostics. Full-state oracle labels are used for fit-only semantic tables. Word splits are replayed and checked. Orthogonality only guarantees invariance of the scalar linear head under a perturbation; this audit does not establish native BPD mediation, global closure, or all-depth correctness. No historical confirmation roots accessed.

| Training | Readout | State accuracy | Closure | Long state accuracy | Long closure |
|---|---|---:|---:|---:|---:|
| terminal | lookahead | 100.00% | 100.00% | 100.00% | 100.00% |
| terminal | full_linear | 100.00% | 100.00% | 100.00% | 100.00% |
| terminal | head_null_linear | 100.00% | 100.00% | 100.00% | 100.00% |
| terminal | random_null | 90.94% | 91.79% | 91.46% | 92.22% |
| terminal | shuffled_null | 70.83% | 81.23% | 70.63% | 81.25% |
| random_prefix | lookahead | 99.06% | 99.67% | 98.44% | 99.50% |
| random_prefix | full_linear | 98.85% | 99.46% | 98.33% | 99.06% |
| random_prefix | head_null_linear | 98.96% | 99.31% | 98.44% | 99.03% |
| random_prefix | random_null | 83.13% | 88.45% | 82.60% | 88.21% |
| random_prefix | shuffled_null | 77.81% | 82.95% | 79.38% | 84.17% |
| dense_prefix | lookahead | 99.69% | 99.93% | 99.79% | 99.91% |
| dense_prefix | full_linear | 99.69% | 99.81% | 99.69% | 99.67% |
| dense_prefix | head_null_linear | 99.90% | 99.81% | 99.79% | 99.64% |
| dense_prefix | random_null | 89.69% | 92.05% | 89.27% | 91.86% |
| dense_prefix | shuffled_null | 72.29% | 82.59% | 72.29% | 82.52% |

Run `node mechinterp/bpd/experiments/catloop_invariant/direct_readout.mjs /path/to/LoopedTransformers/research/catloop/quotient_summary.json` for complete per-root receipts. The compact summary retains all model-level coefficients, fitted tables and metrics; the CI artifact preserves per-root results. Zero native runs and model API calls.
