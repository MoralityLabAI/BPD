# BPD-CYBORG-SCALE-01

Scale-up stress test stacked strictly on `BPD-CYBORG-03` (`#431`, `027cdb3c6185498ea0b33b4b11b318d3e3804eec`), testing unlabeled per-visit persistent-bundle I/O calibration across:
- **`A1_depth5_d8`:** Tied `Z_4`, `depth = 5`, `d_model = 8` (`24D` bundle, `4/5` visits replaced)
- **`A2_depth3_d16`:** Tied `Z_4`, `depth = 3`, `d_model = 16` (`48D` bundle, 2× width)
- **`A3_depth5_d16`:** Tied `Z_4`, `depth = 5`, `d_model = 16` (`48D` bundle, deeper + wider)
- **`B_S3_depth3_d16`:** Minimal non-abelian **`S_3`** (`6` states), `depth = 3`, `d_model = 16` (`48D` bundle, tested against abelian `Z_6`, reversed-order right-action `g·a`, and `swap_ops`)

All `160` models (`32` disjoint fit + `128` disjoint fresh dev roots) are verified for `0`-mismatch exact-integer parity and zero oracle/label/head leakage during calibration. Evidence status: `fresh_development_evidence_only` (`heldout_sealed = false`, `confirmation_authorized = false`).

See [PROTOCOL.md](PROTOCOL.md) for the frozen pre-readout preregistration and [RESULTS.md](RESULTS.md) for complete results and failure-boundary diagnostics.

## Reproducibility
```powershell
python -m unittest discover -s research/bpd-cyborg-scale-01/tests -v
python research/bpd-cyborg-scale-01/verify_bundle.py --verify-manifest --replay
python research/bpd-cyborg-scale-01/run_preflight.py
```
