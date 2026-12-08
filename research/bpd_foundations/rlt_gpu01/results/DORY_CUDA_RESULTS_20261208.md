# CUDA engineering smoke and thermal stop

Source and prospective instrumentation: 48c463e (registration at cfd1bfdce1e5a4e546becee4cad9db5836f29fff). Local RTX 3050 Laptop GPU, NVIDIA driver 610.62; Python 3.12.5, PyTorch 2.10.0+cu128, CUDA build 12.8, NumPy 2.3.5. Environment was installed in a workspace-local virtual environment after explicit user authorization. No cloud expenditure, protected cohorts or other jobs touched.

## Engineering gates

Three full-checkout gym unit tests passed in the CUDA-enabled environment; CPU smoke and audit passed, 33,280 endpoints. Actual 3,072 MiB VRAMorama lease bc1e8599 admitted. CUDA smoke and independent raw-label/score/L-geometry/restart-selection audit passed (33,280 endpoints, max geometry error 1.430511474609375e-6; H/head invariance checked by runner). CPU/CUDA FP32 logits max absolute difference 9.5367431640625e-7, lens-gradient max difference 2.7939677238464355e-9, exact argmax agreement; tolerance rtol/atol 2e-4.

Synchronized five-iteration forward/backward smoke batch: CPU 0.07643008 s, CUDA 0.04162418 s, 1.836x speedup. CUDA warmup 0.5376282 s, CPU warmup 0.0884631 s. This specific 128-recipient/20-word smoke batch measured 24.02 batches/s or approximately 61,503 scored word endpoints/s, not end-to-end training throughput. CUDA smoke peak allocated 95,413,760 bytes (90.99 MiB), reserved 104,857,600 bytes (100 MiB). Development peak cannot be inferred from smoke.

## Registered stop

Development began only after both smoke gates passed. The external supervisor stopped its own development child at 82 C, 29.219 s after supervisor start, per the registered thermal limit; exit 15. No root completed and no development result was written. The interrupted root's in-memory partial training history was not persisted. This is an incomplete run, not a negative scientific result. Telemetry and stop status are retained. The lease released; post-stop VRAMorama showed no leases and nvidia-smi no GPU processes. No replay was run.

The registered 12-root comparison, four-restart diagnostic, all scientific-arm outcomes, +10 pp threshold, vetoes and root-level uncertainty remain unevaluated. EvalMath --report --strict requires independent development pilot effects and matched shams and was not run on smoke. Prime Muon contrast remains unregistered and unrun because the primary experiment did not pass its complete engineering/execution gates. Hosted CI unverified.

## Reproducibility and next decision

Transfer archive `rlt-gpu01-cuda-thermal-stop.zip`, SHA-256 `e2f38fd60cc0251bdf51caa282e04c1d509c9180b2393fda2614200e63417355`, includes raw smoke logits, states and loss histories, receipt, per-file SHA-256 manifest, audit, lease, environment, telemetry and stop logs. Archive is local transfer storage, not a durable remote backup. Refer to README and AMENDMENT_LOSS_LOGGING for commands and pre-run changes. The 45-minute budget included all work under the lease; it stopped after roughly 29 seconds. Further GPU work requires resolving the thermal condition and a fresh real lease; do not raise the 82 C limit or reclassify incomplete roots. No confirmation access is authorized.
