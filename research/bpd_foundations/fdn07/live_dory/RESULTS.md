# Live Dory component inside a unary TRM: engineering pilot

## What runs inside the model

The composite [model](scripts/live_dory_model.py) invokes the **actual Q4 Dory runtime for every continuation step**. Dory stays loaded in a separate native process; every request runs a new forward after clearing its inference context. Its live `l_out-95` activation is randomly projected from 2560 to 32 dimensions, centered, normalized and injected into the TRM's input-token vector at 10% of the unmodified input norm. This is an external frozen inference module in the composite forward pass: it is not an end-to-end differentiable PyTorch model, and neither Dory weights nor the projection were trained. No cached Dory activation is substituted for a forward call.

The prototype supplied Dory with the initial bit, operation history, the instruction that the intermediate state was inverted, and the continuation so far. The correct output bit was not supplied, but the task semantics and intervention were explicit privileged inputs. Four contexts from **one freshly trained TRM** were tested on six reversible continuations each, all starting from the same training-fitted Maximin6 edited state within each context. The unmodified model, a wrong-history live-Dory control, and random directions with the same input-residual norm were evaluated on identical cases.

## Result

| Arm | Correct continuations /24 | All six correct /4 contexts |
| --- | ---: | ---: |
| baseline | 12/24 | 2/4 |
| dory | 12/24 | 2/4 |
| wrong_history | 12/24 | 2/4 |
| random | 12/24 | 2/4 |

The predicted token was unchanged on all 24 cases in every arm. Live Dory nevertheless changed the native TRM H or L state on **24/24 endpoints**; all 40 true/wrong-history Dory state pairs also differed. This establishes that the live interface participates in the computation, but this small test found no behavioral improvement and does not establish that Dory's context was decoded or used correctly. These four cases are correlated observations of one model, not independent roots; no cross-model, causal-mechanistic or general-purpose claim follows.

## Verification and limits

- Dory ran **81 actual forwards**: 80 for the live and wrong-history arms, plus one repeated request. The repeat activation matched exactly and its full-head fingerprint matched. The Q4 model used SHA-256 `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`, two loops and four GPU-offloaded layers on the RTX 3050; sampled GPU peak was 1497 MiB and 86 °C. The cgroup reported no OOM.
- The independently audited delivered input-residual norm differed from the target by at most 4.77e-07. The restored native policy's logits matched its training receipt within 3.34e-06. Unit tests passed with a fake backend, verifying live calls, repeat behavior and norm matching. The [outcome audit](audit.json) independently checked the live request roster, labels, saved logits, GPU log and recorded norms; it did not rerun either model.
- The strict [EvalMath preflight](preflight-report.json) was run retrospectively as a planning check with one model root and a hypothetical comparison, **exit 2** and `NO_POSITIVE_PILOT_SIGNAL`. Its 1/4 within-root all-six resolution and uncalibrated sham tail preclude confirmation. The prior registered [FDN-07 results](../RESULTS.md) are unchanged.

The live runtime uses the existing Q4 model; no pretrained model was downloaded. The native TRM was trained on CPU with seed 1261501 and the FDN-07 budgets before the composite inference. Dory receives task text rather than the TRM hidden state, and its forward is outside the TRM autograd graph. A next version would need a defined bidirectional state interface or trainable adapter, multiple independently fitted model roots, independent prompt paraphrases and stronger matched controls before interpreting behavioral effects. Stay within the unary algebra and preserve the prior no-confirmation decision.

Raw native model output, the locally fitted checkpoint, GPU log and full receipts remain at `D:\Codex\fdn07-live-dory-20261208`; the [SHA-256 manifest](raw-manifest.json) records them but is not a backup. [Protocol](PLAN.md) · [Receipt](live-results.json) · [Audit](audit.json) · [Dory sensitivity audit](sensitivity-audit.json) · [Test](unit-v2.log) · [Preflight](preflight-report.json).

The [scripts](scripts/) preserve the bridge, streaming reader, tests and local launch setup. They use machine-specific paths; replay requires the same model SHA, pinned native reader dependencies and a local GPU, with paths adjusted for the host. Same-host repeatability was checked for a repeated Dory forward, not a full run replay; hosted execution and cross-host replay remain unverified. No remote inference, sealed data or merge was used.
