# BPD-ROT-JEPA-01: Cross-Visit Causal Edit Transport on Frozen Unary TRMs

Self-contained CPU-only PyTorch reproduction bundle for **BPD-ROT-JEPA-01**. See [PROTOCOL.md](PROTOCOL.md) for the frozen preregistration and [RESULTS.md](RESULTS.md) for the full negative-result report, diagnostics, and pinned EvalMath strict preflight verdict.

## Environment

- Verified on Windows CPU: Python `3.12.10`, PyTorch `2.15.0+cpu`, NumPy `2.5.4`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`.
- No GPU, QPU, paid APIs, external downloads, or sealed confirmation cohorts.

## Exact Reproduction Commands (from repository root)

```sh
# 1. Unit tests (8/8 pass, ~11s)
python -m unittest research.bpd_foundations.rot_jepa01.test_rot_jepa01 -v

# 2. Excluded engineering smoke seed 1261399 (~39s) + independent NumPy audit
python -m research.bpd_foundations.rot_jepa01.experiment --smoke --out runs/rot_jepa01-smoke
python -m research.bpd_foundations.rot_jepa01.audit runs/rot_jepa01-smoke

# 3. Full 24-root development run (~22 min CPU) + independent NumPy audit
python -m research.bpd_foundations.rot_jepa01.experiment --out runs/rot_jepa01-main
python -m research.bpd_foundations.rot_jepa01.audit runs/rot_jepa01-main --out runs/rot_jepa01-main/audit.json

# 4. Same-host bit-exact determinism replay verification (~14 min CPU)
python -m research.bpd_foundations.rot_jepa01.replay_verify runs/rot_jepa01-main --out runs/rot_jepa01-replay.json

# 5. Pinned EvalMath strict preflight (blob bc45006d675378ab963aae42dd3270939e25e150; retains exit 2)
python research/bpd_foundations/rot_jepa01/vendor/evalmath_preflight.py \
  --pilot runs/rot_jepa01-main/pilot.json --report --strict --out runs/rot_jepa01-main/preflight-report.json

# 6. Independent audit of the committed replay bundle directly
python -m research.bpd_foundations.rot_jepa01.audit research/bpd_foundations/rot_jepa01/results/main
```

## Immutable Commit Trail

1. Starting commit: `1c6ee94a5a8f8faade7f488fb8cbe68046910681`
2. Preregistration freeze: `0c4a5d4bbe1a2d465ba0a5bbafa293b5dbfd6577`
3. Frozen source, unit tests (8/8), and excluded smoke receipt: `ad3e75e80d3996deb2235c2e3d5df617178c2491`
4. Full results, scrubbed replay bundle, independent audit, same-host replay receipt, pinned EvalMath strict report, and `SHA256SUMS.json` manifest (HEAD of `research/bpd-rot-jepa-01`).
