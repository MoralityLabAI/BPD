# Reproduction notes

From the parent `gg_bpd08` directory, run `python -m unittest -v
test_residual_math` and `python audit_residual_receipts.py gg08b_evidence`.
The latter uses only committed receipts, the pinned adapter, NumPy and PyTorch;
it does not run the model. `manifest.json` hashes all retained evidence bytes.

For native reproduction, follow `RESIDUAL_PROBE_PROTOCOL.md` and
`RESIDUAL_DEV_PROTOCOL.md`. The local runner accepts explicit file paths for
the pinned checkpoint, snapshot, tokenizer, pinned Transformers installation,
LoopedTransformers loader and direct-reader BPD checkout. It refuses downloads
and checks all relevant source and checkpoint hashes. The preceding GG-BPD-08A
evidence contains the exact loader, direct reader and supervisor source bytes.
Run `residual_probe.py` under that supervisor, then run
`residual_development.py --stage fit` with a new output directory. Only after
freezing the resulting factor file should `--stage develop --factors FILE` be
run under the supervisor with a different output directory. Pass `--evalmath`
as the path to the EvalMath checkout. The registered resource guards and
timeout are in the protocols. No checkpoint weights are included.

The original GPU environment used PyTorch 2.11.0+cu128 and Transformers
5.24.0 with the reference causal convolution. GPU kernels, low-precision
arithmetic and runtime versions may affect equality and cast admission; do not
alter the tolerance to force a replay to pass. Use fresh output directories so
existing failures and receipts are not overwritten. The retained factor file
is a model-derived artifact and is accompanied by the checkpoint license.
