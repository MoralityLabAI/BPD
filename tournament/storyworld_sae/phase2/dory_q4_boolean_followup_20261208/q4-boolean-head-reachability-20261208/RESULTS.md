# Bounded Boolean head-direction diagnostic

The earlier lens could write only in the span of two normalized A/B head vectors with residual norm at most 0.2. This check used the feasible A-minus-B direction in that span, at zero and endpoints ±0.2000, on the already captured input-balanced states. A label-informed oracle chose whichever of those three points was correct for each case. The oracle is not a deployable lens.

| Split | Baseline A/B correct | Endpoint oracle correct | Baseline both orders correct | Endpoint oracle both orders correct | Cases where an endpoint changed the letter |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 192/384 (50.0%) | 384/384 (100.0%) | 0/192 (0.0%) | 192/192 (100.0%) | 384/384 (100.0%) |
| Development | 96/192 (50.0%) | 192/192 (100.0%) | 0/96 (0.0%) | 96/96 (100.0%) | 192/192 (100.0%) |

The endpoint oracle chooses separately for every option order and knows the correct label. It is an optimistic diagnostic for these three tested points, not evidence that the model or a learned lens can make those choices. It is also not a mathematical upper bound over the full residual ball: the Q8_K head is nonlinear and other directions or interior points can behave differently.

| Split / site | Baseline correct | Endpoint oracle correct | Letter changed at an endpoint |
| --- | ---: | ---: | ---: |
| Training / l_out-25 | 32/64 (50.0%) | 64/64 (100.0%) | 64/64 (100.0%) |
| Training / l_out-45 | 32/64 (50.0%) | 64/64 (100.0%) | 64/64 (100.0%) |
| Training / l_out-55 | 32/64 (50.0%) | 64/64 (100.0%) | 64/64 (100.0%) |
| Training / l_out-65 | 32/64 (50.0%) | 64/64 (100.0%) | 64/64 (100.0%) |
| Training / l_out-85 | 32/64 (50.0%) | 64/64 (100.0%) | 64/64 (100.0%) |
| Training / l_out-95 | 32/64 (50.0%) | 64/64 (100.0%) | 64/64 (100.0%) |
| Development / l_out-25 | 16/32 (50.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Development / l_out-45 | 16/32 (50.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Development / l_out-55 | 16/32 (50.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Development / l_out-65 | 16/32 (50.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Development / l_out-85 | 16/32 (50.0%) | 32/32 (100.0%) | 32/32 (100.0%) |
| Development / l_out-95 | 16/32 (50.0%) | 32/32 (100.0%) | 32/32 (100.0%) |

The native CPU head check passed all 9 zero/endpoint receipts on three fixed training states; maximum full-vocabulary logit error was 1.05e-05. The score audit matched all 192 development zero-endpoint decisions to the earlier same-site baseline. The reserved fresh roots were not captured.

Eight training and four development roots generated the captured states. Six sites and option variants repeat within each root. This teacher-forced Q4 diagnostic does not establish causal behavior, BF16 transfer, cross-gym transfer, or the absence of a better intervention.

Full native head receipts and supervisor logs remain at `D:\Codex\q4-boolean-head-reachability-20261208`. [Protocol](PLAN.md) · [Native gate](native-gate.json) · [Score audit](result-audit.json)
