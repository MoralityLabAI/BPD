# Q4 finite-difference signal diagnostic

The fixed A-minus-B head ray was tested at symmetric activation-space offsets on 64 captured training states from eight input-balanced roots, all at `l_out-55`. The expected loss-difference sign uses each known training label. Differences of magnitude at most 0.0002 are classified as indeterminate, not as proven zeros.

| Offset magnitude | Full-loss sign agrees / disagrees / indeterminate | Conditional-loss sign agrees / disagrees / indeterminate | Lower-full-loss endpoint gives correct A/B | States with changed reconstructed input |
| ---: | ---: | ---: | ---: | ---: |
| 0.0005 | 64 / 0 / 0 | 64 / 0 / 0 | 32/64 (50.0%) | 64/64 |
| 0.002 | 64 / 0 / 0 | 64 / 0 / 0 | 32/64 (50.0%) | 64/64 |
| 0.01 | 64 / 0 / 0 | 64 / 0 / 0 | 62/64 (96.9%) | 64/64 |
| 0.05 | 64 / 0 / 0 | 64 / 0 / 0 | 64/64 (100.0%) | 64/64 |
| 0.2 | 64 / 0 / 0 | 64 / 0 / 0 | 64/64 (100.0%) | 64/64 |

The lower-loss endpoint is selected using the true label and is an oracle diagnostic, not an inference rule. The input-change column compares reconstructed dequantized Q8_K values, not integer quantization codes. Activation-space offsets here cannot be equated with the original 0.015 parameter-space SPSA perturbation.

The native Q4 full-head gate passed six ±0.01 receipts on three fixed training states; maximum logit error was 8.58e-06. The earlier gate covered zero and ±0.2 on those states. Neither establishes an error bound at every state or scale. The independent score audit reconciled all 320 rows and the prior zero-offset A/B predictions.

The eight roots and both option orders are repeated training observations. This diagnostic makes no claim of generalization, causality, BF16 transfer, or a successful trained lens. Development and reserved fresh roots were not scored.

Full native receipts and supervisor logs remain at `D:\Codex\q4-boolean-finite-difference-20261208`. [Protocol](PLAN.md) · [Sign rule](SIGN_RULE.md) · [Native gate](native-gate.json) · [Score audit](result-audit.json)
