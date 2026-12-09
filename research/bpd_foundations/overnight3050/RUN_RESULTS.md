# Local run: partial engineering and thermal stop

This is a historical snapshot. Later provisioned-checkpoint results are
listed in [README.md](README.md); status statements below describe this
earlier run and are not the current Qwen or Theta status.

For later CPU gradient baselines and a tiny random-model Theta CUDA smoke,
see [CONTINUATION_RESULTS.md](CONTINUATION_RESULTS.md). Those checks do not
change the pretrained Theta or Dory behavioral status described below.

No new behavioral or Theta geometry conclusion was obtained. The Dory
development capture stopped at its registered 82 C limit before the first
fit root completed. The Qwen and Theta checkpoints and Theta LAPE store were
not found in the searched local caches, and their actual model integrations
were not run. The Qwen index, family-heldout bridge, translated vectors,
Theta tangent gate, Dory behavioral gate and joint experiment remain NOT RUN.
The Dory stop is incomplete work, not a negative causal result.

## Native gradient preparation

On the local RTX 3050 workstation, the CPU exporter completed 12 fit and 12
development model/symbol roots, 16 eight-recipient gradient chunks per root,
with the fixed 532-parameter base. The process finished in 54.094 s; sampled
peak RSS was 598,896,640 bytes and minimum available host RAM was
13,492,662,272 bytes. The development export is a preparation artifact for
observational geometry, not an intervention or Theta model run.

An independent reconstruction regenerated all 24 teachers and checked the
first gradient chunk of each root against a fixed central-difference
direction. All teacher hashes matched; the maximum absolute derivative
discrepancy at h=.01 was 3.18699e-5. This does not independently validate
all chunks or directions. The preliminary seed search found no collision
in the checked current BPD foundations sources and the pinned FDN-07 and
RLT-MAXIMIN-02 workstreams; it was not an exhaustive audit of every BPD
branch or historic seed registry. Treat cross-workstream root independence as
unverified until that broader audit is completed.

The smoke export and the same sampled audit passed on four engineering roots.
The first smoke-audit invocation failed because the local module search path
was absent; its trace is preserved. The corrected invocation passed. The
exported base and gradients, all root hashes, supervisor logs and audit
results are in [receipts/cpu_export](receipts/cpu_export).
The exporter used the original `probe.py` at the starting commit
`11be59edb429dc2e98458f30a6c4d402a4748820` (Git blob
`74cbc061a9dcd565d7591693ace8466feca1c6f2`); the later CUDA amendment
changed that file only after the CPU export and audit.

## Dory state-delivery and capture

The locally provisioned Q4 checkpoint was SHA-256 verified as
`7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab`.
The same pre-intervention native H/L states and constant prompt were used
for true and opposite-bit engineering writes. Three-forward delivery smokes
passed both with four GPU-offloaded layers and with zero offloaded layers.
Exact l_out-55 writeback was independently reconstructed from saved output;
the true/wrong downstream l_out-95 changes were respectively 0.0007582 and
0.0008458 with GPU offload, and 0.0006865 and 0.0007255 with CPU offload.
This establishes delivery in those smokes, not state-specific repair or
CPU/CUDA numerical parity. Dory was not rerun by the independent audits.

Each smoke had a real 3,072 MiB VRAMorama lease and released it. The GPU
smoke's maximum sampled temperature was 78 C and maximum GPU use was
1,497 MiB; the CPU-offload smoke's sampled GPU use was zero and maximum
temperature was 78 C. Minimum sampled free host memory was 7,845,666,816
and 6,736,617,472 bytes respectively. CPU-offloaded patched forwards were
about eight seconds apart; the prospective prefix amendment records why
the planned roster was reduced before capture.

The registered CPU-offloaded pilot obtained 13 complete true/wrong pairs and
one additional true-state response on fit root 1261901. The supervisor
sampled 82 C at 321.391 s, wrote the stop marker and terminated its own native
worker. No fit root finished, no lens was fitted and no development root was
scored. The worker exited 241 after termination. Maximum sampled GPU memory
use was zero and minimum sampled available host RAM was 6,466,777,088 bytes.
Afterward VRAMorama reported no active leases and nvidia-smi reported zero
GPU memory in use. The independently reconstructed 27 saved responses matched
the recorded write vectors and projected features exactly; this audit does
not rerun Dory or score behavior. Detailed telemetry, failures, audit and local
raw hashes are in [receipts](receipts/LOCAL_RAW_MANIFEST.json). Raw activations
remain on this authorized local workspace; the manifest is not a backup.

## Theta and Qwen engineering

The pinned upstream Theta source at
[`4c77ccff`](https://github.com/weightspacelabs/theta/tree/4c77ccff3332889664bd60f9fd81ff9ac7562998)
was inspected. The CUDA amendment checks the live lease and exact checkpoint
file hashes, freezes the model, disables TF32, compares CPU and CUDA FP32
latent and two decoder outputs, and retains finite-difference and VJP gates.
Its actual Theta model path, GPU parity, decoder gradients, effective rank,
singular spectrum and throughput have **not** been exercised.

A separate synthetic test passed through the actual pinned upstream
tokenizer/window reconstruction on CPU. It verified exact residual
initialization and got half-step and VJP relative discrepancies 4.95e-5 and
3.06e-5. This is a tokenizer engineering test with synthetic tokens; it is
not a Theta decoder, checkpoint or CUDA test.

The Qwen collector now checks a real lease, SHA-locked local inventories,
the expected final EOS token, and a source- and input-bound 16-prompt
CPU-FP32/CUDA-FP16 parity receipt. The parity and collection code were
compiled and guard-tested but never run on Qwen. Exact 8B target extraction,
architecture-family provenance and split, translator comparisons, FP32
custom caches and the semantic index therefore remain unavailable.

Seven local guard/design tests and the collector, translator and geometry
synthetic self-tests passed; compilation passed. They are engineering tests,
not native causal evidence. The pinned EvalMath preflight was rerun with
`--report --strict` on the **historical** one-model Dory pilot and returned
`NO_POSITIVE_PILOT_SIGNAL`, strict exit 2, statistical gate blocked. It is
not an evaluation of this incomplete capture. A new preflight was NOT RUN
because no independent behavioral effects or matched shams exist.

## Research roadmap

The strongest measured basis for the next repair experiment remains the
historical FDN-07 Maximin6 comparison: 1217/1536 versus 1125/1536, +5.99 pp
across 12 model/symbol roots in one unary algebra. It was positive but below
its +10 pp advancement threshold, and its sham tail remained uncalibrated.
The RLT tied-repeat result was -3.52 pp against one write, the historical
trained Dory true and wrong controls tied, and no actual Theta result exists.
These outcomes have different physical interventions and cannot be pooled.

The next decision should resolve physical delivery first: prospectively
compare matched-dose L-only, head-null H-only and joint H/L interventions on
fresh roots, using the full signature, head parity, radius/chord and reset
accounting. Provision approved SHA-locked Qwen/Theta files and the pinned
runtime before attempting LAPE and Theta parity. Resolve the observed thermal
condition and make a new bounded Dory restart registration before recapturing;
do not raise the 82 C limit. Complete the Qwen control and both component
gates before registering any joint Dory-Theta comparison.

Local GPU and CPU activity are described above. Hosted execution, CI,
cross-host replay, confirmation and cloud compute were not performed.
