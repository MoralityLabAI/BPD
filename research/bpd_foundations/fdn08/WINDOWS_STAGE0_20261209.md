# FDN-08 Windows Stage 0 stopped at input verification

**BLOCKED_RAW_AND_NATIVE_REPLAY.** On 2026-12-09 the registered FDN-06
saved-logit audit ran from a full Windows checkout of
`research/bpd-foundations-fdn08` at `9ef2befde4ef3ee57afe96047f352426a13731aa`.
It exited 1 at the first manifest check because
`D:\Codex\fdn06-20261208\fdn06\receipt.json` was absent. The manifest expects
136,160 bytes. No original or replay NPZ was opened and the audit wrote no
JSON report. The registered FDN-07 path was also absent on this host. The
sequence stopped before invoking the FDN-07 audit. [Execution receipt and
input hashes](WINDOWS_STAGE0_20261209.json) · [Retained log](windows-stage0-20261209.log)

All four synthetic tests passed on Windows 11 with Python 3.12.10 and NumPy
2.5.4. Both tested Python files exactly matched their pinned Git blobs and
the prior SHA-256 values. The audit used the README command with a fresh
scratch output path because the registered output directory was absent.
The pinned registration and the earlier isolated test receipt are preserved.
[Registered protocol](PROTOCOL.md) · [Previous validation](VALIDATION.json)

## Native inputs and root accounting

Filename searches in local BPD workspaces, logs, and the visible archive and
offload directories found no relocated copy of the named historical inputs.
The original FDN-06 and FDN-07 exporters save weight digests, logits, labels,
and geometry-related arrays. Neither writes a model checkpoint or the full
H/L donor library. No provenance-bound weights or states for the registered
roots were located. The separate Live Dory checkpoint is registered to seed
1261501, outside both rosters. An earlier FDN-07 native audit reconstructed
teacher weights and checked Mean6 and Maximin6. Its published receipt does
not provide reusable weights or certify full-swap donor continuation.
[FDN-06 exporter](../fdn06/transport.py) · [FDN-07 exporter](../fdn07/consistency.py)
· [Live Dory registration](../fdn07/live_dory/PLAN.md) · [Earlier native audit](https://github.com/MoralityLabAI/BPD/blob/e738b09ec2862f085e8b0ea93ca10c4df8860cba/research/bpd_foundations/overnight3050/FDN07_NATIVE_AUDIT_RESULTS.md)

The 24 historical roots remain in their original receipts. No root reached
the current per-root audit, no donor was reassigned, and all historical misses
are retained. The archived whole-algebra counts are 1,038/1,536 for FDN-06
and 1,055/1,536 for FDN-07. Actual donor-output fidelity was unmeasured.
The prior study-level gates remain `NO_POSITIVE_PILOT_SIGNAL` and
`PILOT_EFFECT_BELOW_FLOOR`, respectively. [Historical root counts](RESULTS.md)

| Check | Status |
| --- | --- |
| Windows synthetic audit tests | 4/4 passed, exit 0 |
| FDN-06 saved-logit audit | Exit 1 before per-root scoring, missing first receipt |
| FDN-07 saved-logit audit | Skipped after the FDN-06 stop |
| Native donor continuation and full-swap positive control | Never run in FDN-08 |
| H/L cuts, matched shams, add-back and candidate selection | Never run |
| Fresh-root inventory and frozen candidate readout | Never reached |
| FDN-08 numerical EvalMath preflight | Never run, no development effects or matched sham observations |

Resume Stage 0 when the original FDN-06 and FDN-07 run and replay trees are
available in approved local storage. Verify them against the pinned manifests,
then bind the original root checkpoints or states and weights to their weight
digests before the native gate. The registered CPU replay, fixed donor IDs,
and separate donor-fidelity and algebra targets remain the next scientific
checks. [Windows commands](README.md) · [Protocol](PROTOCOL.md)
