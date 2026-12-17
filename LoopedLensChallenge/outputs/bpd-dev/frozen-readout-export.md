# Frozen GPU readout export

All 23 frozen readouts scored the same 72 Phase 1 development roots at visits 11, 17, 23, 29, 35 and 41 on the local RTX 5080. The export contains 9,936 finite vocabulary rankings and records no label inputs.

The input is the single 2,304-wide residual at the designated prompt position entering each physical layer. It matches the residual coordinate used to fit the research readouts. The GPU replay applies the original frozen FP32 hidden-state formulas, casts each corrected residual to BF16, and applies the checkpoint's final RMS norm and BF16 vocabulary head. Rankings use the 200,058 unpadded token IDs. The official-style primary ranking calls `scores.float().topk(10)` with PyTorch's native tie behavior. The CUDA export took 5.48 seconds after opening the preflight receipt, including input and weight validation, device transfer, scoring and output writes.

The prior control scores the live residual plus the frozen pass-specific mean training correction, computed from target vectors minus the training residuals. This arm uses the actual activation, and its saved intercept came from the separate research training corpus. A prior-only scorer would omit the activation and is excluded. The original L1 singleton coda requires native continuation and has no frozen residual-readout weights in this export.

## Token banks and tie audit

Both NPZ banks contain a Unicode `ids` array with 72 IDs, an integer `visits` array with six visits, and one `int32[72,6,10]` array per named arm. An independently checked stable alternate breaks exact score ties by ascending token ID. This changed token ordering in 5,324 rows. Top-ten membership agreed on every row, including all 3,229 rows where more tokens shared the cutoff score than there were remaining slots. The tied-candidate file records which token IDs shared the boundary on each such row. This result describes the observed device and kernel behavior, since PyTorch does not guarantee tied-index stability.

- Primary runner-style token IDs and stable alternate. [Primary NPZ](token-ids.npz) · [Stable NPZ](token-ids-stable.npz)
- Cutoff candidates, source and capture hashes, arm list, finiteness checks, CUDA timing and output hashes. [Cutoff tie rows](topk-cutoff-ties.jsonl) · [Export receipt](token-ids-receipt.json)

The scorer is `work/bpd-readout/export.py` in the sprint Git workspace. Its `--prepare` step verifies the local shard and both locked fit manifests before scoring. Inputs are the development-only `work/bpd-dev/captures.npz` and its neighboring capture receipt. Use the local CUDA-capable Python environment with `python -B work/bpd-readout/export.py . <old-workspace> --device cuda` after preparing the hashes. Scores are from local GPU replay of NDIF activations. Live remote finalist parity is a separate check.
