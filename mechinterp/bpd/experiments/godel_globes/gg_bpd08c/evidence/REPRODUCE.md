# Replay and provenance

Run `python -m unittest -v test_lattice test_native_contract` from the parent
`gg_bpd08c` directory. The `gg_bpd08/audit_residual_receipts.py` script replays
the 48 original delivery failures without changing 08B. Replay this study's
full-vocabulary endpoints and geometry using
`python audit_native.py evidence/native-first evidence/native-replay`.
`manifest.json` binds every receipt and chart byte; `.gitattributes` preserves
those bytes across checkouts. The pinned model-derived factor and its license
remain in the unchanged GG-BPD-08B evidence.

`calibrate.py` rebuilds exposed-root lattice plans and charts from the 08B
capture and factor files. The numbered protocols and amendments record the
ordered adaptations, gates, and fresh-root conditions. `native_pilot.py`
requires explicit paths to local pinned checkpoint, snapshot, tokenizer,
Transformers source, native loader, direct reader, EvalMath and the frozen
offline-v4 gate. Its source hashes these inputs and prohibits downloading.
Run it only under the documented RAM supervisor, with a new output directory.
The preceding GG-BPD-08A evidence includes the exact loader, direct reader and
supervisor source bundle. Native replay depends on the documented PyTorch
2.11.0+cu128, Transformers 5.24.0, and compatible model hardware; parity or
quantization failure in another environment must remain a failure.

EvalMath's exact preflight bytes and license are retained in GG-BPD-08B
evidence. The fixed-input, three-root EvalMath receipt here is a development
planning calculation with an unadmitted fourth root, not a calibrated
confirmation or an empirical 59-root sham tail.
