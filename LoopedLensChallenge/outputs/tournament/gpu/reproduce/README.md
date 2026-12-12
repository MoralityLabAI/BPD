# Local replay sources

The scripts use the adjacent sprint workspace, its original SQUID batch capture, and the archived Inkling checkpoint and factors. The run receipt stores the exact SQUID invocation and input hashes. The packed CUDA visit runner uses the existing `dg-rv2-torch` interpreter and the archived local Transformers package.

To reproduce from these copies, place the Python files under `work/gpu-contenders/` in the sprint workspace. The scripts resolve the existing checkpoint, input batch and captures relative to that original layout. To verify the packaged receipts without rerunning the GPU, run `python work/tournament_manifest.py` from the sprint root.

| Source | Role |
|---|---|
| `prepare.py` | Export frozen component weights and construct the signed-permutation direction controls |
| `run.py` | Run resident SQUID arms and sample device memory |
| `analyze.py` | Validate paired traces and mirror the query operators on the frozen dense inputs |
| `native_visit29.py` | Replay final-position deletion at visits 29, 17 and 41 on one loaded CUDA checkpoint |
| `render.py`, `render_visits.py` | Build the human-readable report and per-prompt visit contrasts |
| `verify.py` | Check completeness, source hashes, bitwise parity and paired controls |
