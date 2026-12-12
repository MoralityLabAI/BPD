# Native dose-matched intervention pilot

Both predeclared evaluation recipients, roots 0000 and 0001 at E1, completed all seven native arms. The edit was applied once to the final prompt token entering visit 12. The fitted SAE, PCA and donor directions were frozen from SQUID observations and transferred into the same checkpoint's packed-offload PyTorch runtime. This cross-backend test uses the actual native logits and downstream layer-input states from the edited forwards.

Each root included a clean forward, a zero-write identity, an SAE donor edit, isotropic noise, PCA donor, random-projected donor and residual transfer. Both identity forwards exactly reproduced every captured native state and the full final logits. All ten nonzero edits were eligible under the registered 10% delivered-dose tolerance. The requested L2 was 1.0 for each, with observed delivered L2 between 1.01475 and 1.05313. The SAE–isotropic delivered-dose mismatch was 0.64% on root 0000 and 0.36% on root 0001. Writes were rounded to the model's native activation dtype. The ledger preserves the requested and realized magnitudes plus the vector precision error.

| Root | Arm | Delivered L2 | Visit 36 residual L2 change | Clean-token Δ log probability | Final distribution TV |
|---|---|---:|---:|---:|---:|
| 0000 | SAE donor | 1.02123 | 11.68074 | +0.016356 | 0.008349 |
| 0000 | Isotropic | 1.01475 | 12.39874 | +0.020224 | 0.009411 |
| 0000 | PCA donor | 1.05313 | 12.05934 | +0.017093 | 0.010276 |
| 0000 | Random-projected donor | 1.02741 | 12.60023 | +0.034368 | 0.015985 |
| 0000 | Residual transfer | 1.01867 | 12.02824 | +0.017808 | 0.009734 |
| 0001 | SAE donor | 1.02563 | 1.57104 | −0.008768 | 0.009889 |
| 0001 | Isotropic | 1.02192 | 1.71403 | +0.003823 | 0.003859 |
| 0001 | PCA donor | 1.03599 | 2.25777 | −0.003637 | 0.006122 |
| 0001 | Random-projected donor | 1.02729 | 1.94596 | −0.008076 | 0.009498 |
| 0001 | Residual transfer | 1.01673 | 1.90339 | −0.002873 | 0.003372 |

The isotropic control produced a larger visit-36 state change than the SAE edit on both roots. The SAE edit had lower full-distribution TV than isotropic on root 0000 and higher TV on root 0001. Every arm kept the greedy first token, ID 198, which decodes to a newline. A completed-action score would require a continuation through the action choice. This two-case pilot leaves SAE-specific causal attribution unresolved.

All 14 forwards and their per-arm archives completed in 192.812 seconds from launcher start, before the 19:44 Manila forward-start deadline. The per-arm archives preserve the full vocabulary logits and log probabilities, the eight actual down-path residuals, and their changes against the same root's clean trajectory. The receipt checks each archive against the ledger digest and reconciles all recorded effects. [Launch plan](launch-plan.json) · [Memory gate](gate.json) · [Per-arm ledger](ledger.jsonl) · [Verified effects](effects.json)

Replay after the resident SQUID processes have exited with the local CUDA Python environment using `python -B work/swl-local/causal_only.py . <old-workspace>` and an explicitly applicable forward-start deadline. Recheck the saved arrays with `python -B work/swl-local/summarize_native.py`.
