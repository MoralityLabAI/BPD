# BPD-CYBORG-SCALE-CONF-01

Separate sealed confirmation cohort (`n = 64` per regime, **`128` independent exact-integer tied `Z_4` models**, zero refitting of `#435`'s frozen `c_v1`/`P_shared`/`T`) for the two wider cyclic regimes that passed `5/5` in `BPD-CYBORG-SCALE-01` (`#435`, commit `4c65caea40faffeec5a7a97c7c7275066df6ca82`):

- **`A2_depth3_d16`** (`Z_4, D = 3, d_model = 16, d_ff = 48`, `48D` bundle, seeds `[3101..3164]`): **`CONFIRMED_ALL_SC1_SC5` (`5/5`)**.
- **`A3_depth5_d16`** (`Z_4, D = 5, d_model = 16, d_ff = 48`, `48D` bundle, seeds `[3201..3264]`): **`PARTIAL_OR_FAIL_SEE_GATES` (`4/5`)** — `SC1–SC4` all pass near ceiling (`intact = 100.00%`, `V5 = 99.56%`, `64/64 >= 90%`, `max_wrong = 0.00%`, `all_replaced = 99.61%` with `4/5 = 80%` visits replaced); frozen `SC5` missed solely on single-run unpinned CPU timing (`v2 = 1.012×`, `v5 = 1.021×`, `all_replaced = 2.884×`; post-hoc uncontended CPU recheck: `1.442× / 1.211× / 4.914×`; RTX 5080 GPU single-step speedup: `2.100×`).

**Exclusions:** `BPD-CYBORG-04` (`#434`) is banked separately as-is. `A1_depth5_d8` (`2/5` in `#435`) and non-abelian `B_S3_depth3_d16` (`4/5` in `#435`, unconfirmed fresh development evidence only) are excluded from this sealed confirmation.

See [`PROTOCOL.md`](PROTOCOL.md), [`REGISTRATION.json`](REGISTRATION.json), and [`RESULTS.md`](RESULTS.md).

## Reproducing

```bash
python -m unittest discover -s research/bpd-cyborg-scale-conf-01/tests -v
python -u research/bpd-cyborg-scale-conf-01/verify_bundle.py --verify-manifest --replay --eval-workers 8
python -u research/bpd-cyborg-scale-conf-01/run_preflight.py
```

Note: `run_preflight.py` runs pinned `EvalMath@64108859 --report --strict` and preserves raw strict exit code `2` verbatim (`development_pilot_unverified`).
