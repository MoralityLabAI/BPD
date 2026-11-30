# DG-SASS-01: SM120 kernel-discovery gym

**Status: implemented development harness; GPU qualification pending.**
No native Baby Goblin speedup, mechanistic BPD effect or hardware timings
are claimed. No existing sealed cohort is accessed.

## A. Reproduce exact-shape GEMV

Source: [GoedelMachines/last-kernel at 74867c2](https://github.com/GoedelMachines/last-kernel/tree/74867c26eebf965d3fdf2d7705084e85aca278d2).
The upstream FP32 4096x4096 GEMV reports 56.0 us vs 62.3 us MAGMA on a
different SM120 GPU, cold cache, minimum of five; warm-cache GEMV loses.
Its cubin entry is mm, (y,A,x), grid 512x1, block 128.
The benchmark has no upstream executable harness. We pin the cubin hash,
and never fetch or load it automatically. Apache-2.0 upstream attribution;
no external binaries vendored. Review the listing and binary in an isolated
local environment before enabling execution; a digest proves identity only.

From the repository root:

    python -m pytest mechinterp/bpd/tests/test_dg_sass01.py -q
    mkdir -p runs/dg_sass01
    python -m mechinterp.bpd.experiments.dg_sass01.bench --ptx --out runs/dg_sass01/a.json

Optional Triton (local CUDA/Triton installation required):

    python -m mechinterp.bpd.experiments.dg_sass01.bench --ptx --triton --out runs/dg_sass01/a_triton.json

Only after human review of the external cubin, on a local SM120 session with
an exclusive GPU lease, no secrets or unrelated GPU work, and an explicitly
supplied file:

    python -m mechinterp.bpd.experiments.dg_sass01.bench --ptx --triton --cubin /reviewed/gemv4096.cubin --allow-reviewed-external-cubin --out runs/dg_sass01/a_sass.json

Do not run on TPU, shared production GPU, or a machine with a conflicting
lease. No download, network call, paid call or driver installation by the
runner. CUDA compatibility is an empirical gate, even with matching compute
capability. The PTX arm is independently authored and JIT-compiled by the
local driver; it is not a direct-SASS emitter.

### Arms and correctness

| Arm | Implementation | Status |
| --- | --- | --- |
| A | torch.mv (local CUDA library path) | implemented |
| A-sham | identical torch.mv, independent timing slots | implemented |
| B | one-row Triton GEMV | optional implemented |
| C | one-warp-per-row PTX | optional implemented |
| D | exact upstream SASS cubin | optional, review + hash required |
| E | persistent tied recurrence | separate matched workload, below |

Exact bounded-integer inputs: every product and partial sum is exactly
representable in FP32; require equality to independently computed FP64
reference. Real-valued inputs: require elementwise atol 2e-3, rtol 1e-4
against FP64. Repeat each output and require deterministic values. These
checks do not reproduce the upstream per-instruction FP32 summation tree.
All arms use the same inputs and preallocated outputs; TF32 disabled.
Randomize arm order per trial with fixed seed. Keep warm and eviction-proxy
cache results separate; the 256 MiB streaming buffer is not proof of cold L2.
Archive host and CUDA-event timing, minimum, median and p95; event/host
overhead differs from upstream synchronization timing. Do not compare the
5080 directly to PRO 6000 raw latency as a causal speedup. MAGMA, CUTLASS,
and autotuned Triton are follow-up strong baselines; current torch and
single-config Triton arms are engineering controls only.

## B. Persistent recurrence (synthetic first)

    python -m mechinterp.bpd.experiments.dg_sass01.recurrent --out runs/dg_sass01/b.json

Sweep block width 16/32 (64 optional), loop depth 1/4/8 (2/12 optional),
dense and fixed-half masks, 2048 independent state blocks per invocation.
For each block, h[t+1] = clip(W h[t]+b,-1,1) if mask[t] is true,
otherwise h[t+1]=h[t]. Weight infinity norm is bounded by .8.
The same weights, masks, loop counts and states are shared by all arms.
An independent FP64 oracle verifies final states against all arms.
Torch eager is a broad baseline. Triton split vs persistent uses the
same kernel arithmetic and changes only the launch/fusion boundary.
A split-vs-identical-split sham measures timing variation. Depth one is
the fusion-negative control. Fixed-half masks are externally supplied,
not a learned BPD selector. No claim about actual transformer attention
or dense cross-block synchronization follows from this toy.

## Registered development protocol / EvalMath gate

- Primary engineering endpoint A: median GPU-event latency at 4096x4096
  warm-cache GEMV, each candidate vs torch.mv. Report evicted cache and
  host latency separately. Actual best-library claim needs matched MAGMA,
  cuBLAS and tuned Triton on the same device; do not select only wins.
- Primary engineering endpoint B: persistent vs split, dense width 32,
  depth 8; identical work and output semantics. Other widths, depths and
  masks are development diagnostics. Include all attempted arms and failures.
- Effect = (median baseline - median candidate) / max(median baseline,
  median candidate). Positive favors candidate. Minimum meaningful effect
  .10; target .20; provisional resolution .01 (raise it if observed
  timing resolution is worse). No inference from single-launch minima.
- Independent hardware unit: independently initialized, exclusive,
  controlled benchmark session. Seeds, blocks, repeated launches and
  cache modes in one session are repeated measurements, not independent
  units. Keep GPU, driver, OS, power limit, clocks, temperature, lease,
  software versions and exact source hashes in operator metadata.
- Physical dose: identical shape, datatype, inputs and work (B uses
  identical masks and loop count); fusion boundaries differ. Matched
  sham: repeated identical baseline in randomized slots in each session.
  BPD policy changes require an independently matched control including
  selector cost, task fidelity and actual active computation.
- Planned comparison family: A's three optional candidates vs A, plus
  B's persistent vs split, total four; alpha .05. Other exploration
  disclosed. Before a held-out engineering or native causal claim,
  gather at least 59 genuinely independent development-session sham
  magnitudes for nonparametric 95/95 calibration, measure independent
  paired effects, pin all candidates and use separately sealed held-out
  sessions. 64 provisional confirmation sessions per registered comparison,
  subject to preflight and actual independence; none authorized.
- Run the pinned [EvalMath skill](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power)
  preflight on actual independent development-session rows (never fabricate
  rows or count launches as roots). Use its schema v1, signed decimal-string
  paired_effect and sham_effects, alpha .05, scientific_min_effect .10,
  target_effect .20, measurement_resolution >=.01, sham_quantile .95,
  sham_confidence .95, planned_comparisons 4. Set independence, sealed
  and development-only flags only after independent operator audit.
  Run --strict and preserve the input, script SHA and output.
- Current n_units=0 hardware sessions; n_cases=0 measured; sham floor,
  resolution and power unmeasured. Verdict DEVELOPMENT_ONLY/BLOCKED
  pending hardware. No confirmation release or native causal claim.

## C. Native Baby Goblin extension (not implemented)

Inventory actual checkpoint shapes, precisions, KV layout, pass count,
active-block granularity and GPU lease. Trace batch-one decode at context
128/512/2048, then profile projection, quantized GEMV, normalization,
attention, loop control and launch overhead. Freeze matched prompts
and sampling; compare logits, greedy token equality and verified task
success. Test CUDA Graphs as a strong launch baseline before claiming
persistent fusion. Profile exact bytes moved and register/shared-memory
occupancy; full dense weights do not fit on-chip.

Search PTX/Triton schedules (warp tile, vectors, prefetch, unroll, CTA
shape, register budget), quantized dequant+GEMV fusion, block-local
persistent execution, then BPD active-set dispatch. For a learned mask,
compare same-dose random, fixed and dense controls and report cost of
selection. Export every proposal, accepted/rejected parity receipt,
paired timings, hardware identity, source hash, exposure and rationale
as research candidates, not automatically admitted pretraining data.

Reward for parity-qualified candidates = log(baseline median / candidate
median); invalid candidates receive rejection, never a timing score.
Budget each search arm equally in compilation attempts and exclusive
GPU seconds. Hold out workloads and seeds from candidate selection;
archive failures and freeze the winning code before held-out evaluation.
No direct-SASS generator or native quantized fused kernel is included yet.


## C1. Aleph-shaped Q4 projection discovery (implemented)

Source geometry: [DataGoblin PR #129, engine.py at 7017ba3](https://github.com/MoralityLabAI/DataGoblin/blob/7017ba397f8f4ab04581fb4023a23094f35fcb09/Agonist/cpu_runner/engine.py)
and [CPU-LOOP-03](https://github.com/MoralityLabAI/DataGoblin/blob/7017ba397f8f4ab04581fb4023a23094f35fcb09/Agonist/cpu_runner/CPU_LOOP_03_REPORT.md).
The Aleph 1B checkpoint uses width 2048, 16 Q heads, four KV heads,
core FF width 8960, shell FF width 8192 and tied 49152-token embedding/head.
The reported 14 physical blocks are visited 24 times in the default schedule.
This pilot derives its matrix dimensions from those sources; weights remain
synthetic and no real checkpoint is loaded.

    python -m mechinterp.bpd.experiments.dg_sass01.q4_projection \
      --out runs/dg_sass01/c1.json

Default q/o, core gate/up, core down; optional k/v, shell gate/up,
shell down and lm_head via --shapes. The group-64 format stores adjacent
Q4 nibbles and FP16 scales, and is deliberately a new, documented layout.
It is not interchangeable with the CPU engine's packed checkpoint or GGUF.
The FP64 CPU oracle scores only the representable quantized weights;
end-to-end accuracy against original weights is a separate future gate.

- Resident FP32 torch.mv baseline over the same represented weights.
- Identical baseline sham and explicit materialize-Q4-plus-torch.mv baseline.
- Six fused Triton candidates: tile 256/512/1024 by 4/8 warps.
- Warm-cache event latency, randomized within-trial order, parity before
  timing, repeatability, all attempted schedule failures retained on
  successful receipt. Fatal failures emit a separate blocked/error receipt.
- Schedule search is exposed development; the four-comparison A/B
  registration does not cover C1. No confirmation claim without freezing
  schedules and an independent session-level registration, including strong
  quantized library baselines (llama.cpp CUDA / equivalent format).

C1 supplies the first geometry-matched quantized kernel work, not a native
decode runner. Next: pack a SHA-verified local checkpoint into an explicit
compatible layout, profile real projections and end-to-end decode, compare
to CUDA Graphs and existing quantized CUDA kernels, and only then integrate
a selected schedule. Do not reinterpret CPU tok/s as a GPU measurement.
The CPU contract workflow is GPU-free and installs CPU-only Torch, NumPy, safetensors and pytest.


## C2. Real local checkpoint projection and eager native reference (implemented)

The local checkpoint must be an original native FP32 safetensors export.
The exact key set, dtype and tensor dimensions of the 128 tensors are
checked against the registered Aleph geometry (999,352,320 elements).
Supply the trusted SHA-256 independently; the known CPU-LOOP-03 100M
checkpoint digest is
1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991.
The operator must select the correct digest for newer exports. Never use
the freshly observed digest of an untrusted file as its authorization.
The path must remain immutable during the experiment. No model download.

    python -m mechinterp.bpd.experiments.dg_sass01.q4_projection \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --out runs/dg_sass01/c2_real_projection.json

This packs representative real core/shell projections in bounded row
chunks; deterministic synthetic activation vectors remain the workload.
For each projection, report quantization loss against the original
FP32 weights separately from execution parity against the represented
Q4 weights. The new format does not claim .alephp/GGUF compatibility.

    python -m mechinterp.bpd.experiments.dg_sass01.native_decode \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --dtype fp32 --contexts 128 512 2040 --steps 8 \
      --out runs/dg_sass01/c2_decode_fp32.json

Repeat with --dtype bf16 and a new receipt path. The maximum registered
context is 2048 inclusive of decode steps. Eager PyTorch decoder retains
the exact default cyclic visit order, one tensor per physical weight
and separate KV caches per logical visit, FP32 residuals/norms, tied
embedding/head, interleaved RoPE and GQA. Full causal recompute vs cached
logits are checked at prefill and first two teacher-forced steps.
FP32 relative L2 <=.002 and cosine >=.99999; BF16 metrics descriptive.
Top-1 equality is reported. Synthetic token IDs and greedy smoke outputs
are not task quality evidence. Separate GPU event and synchronized host
latency are reported, with per-token synchronization; these are not
production asynchronous-server throughput. CPU-only tiny fixtures test
full versus cached parity at every position and distinguish changed
schedules. CPU and GPU cross-device parity against the independent
DataGoblin runner, CUDA Graphs and matched llama.cpp CUDA comparison
remain open. Quantized full decode is not implemented. No claim of
persistent whole-transformer fusion or GPU speedup.

The isolated CI workflow runs both fixture files with CPU-only torch,
NumPy, safetensors and pytest, avoiding the parent conftest. Preserve the
failed collection runs 46267676367 (parent conftest requires torch) and
46269927660 (package-level import also requires torch). Neither produced
actual test outcomes. GPU work is still local lease-gated.


## D. Real-weight tied Q4 decode and CUDA Graph window (implemented; unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.q4_decode \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --contexts 128 512 --steps 8 --graph --compare-original \
      --out runs/dg_sass01/d_q4.json

The exact native FP32 export is packed using the documented group-64
Q4 code and FP16 scale. Embedding lookup decodes only selected rows;
the same packed matrix supplies the tied output head. Each projection
during batch-one single-token decode reads packed bytes directly using
a new Triton kernel: one load of a byte contributes two adjacent input
coordinates, with a multi-row tile and FP32 accumulation. The default
schedule is 4 output rows, 256 packed bytes per reduction tile, 4 warps;
it is a preregistered engineering default, not a measured winner.
The CLI permits rows 1/2/4/8, tile bytes 128/256/512, warps 4/8 for
exposed development searches. It does not select the best result silently.

All physical matrices are packed once; all 24 logical visits retain
independent FP32 KV. The model's multi-token prefill uses per-projection
materialization to FP32, not a native quantized prefill GEMM. The
independent NumPy dequantization builds a resident dense representation
of the same Q4 weights, one row chunk at a time. The dense model uses
the same tied schedule and full causal recompute at every decode prefix.
Compare each cached logit vector to this full reference. Gate relative L2
<= .002 and cosine >= .99999; report top-1 equality for every position.
An optional original FP32 model gives descriptive logit drift/top-1
agreement attributable to quantization, not a task benchmark. These
references are held alongside the packed model, so total peak allocator
memory is a harness footprint, not the standalone production footprint.
Report exact packed and reference weight bytes separately.

Arms:
- resident dense same-Q4 reference, cached;
- fused packed eager decode;
- optional CUDA Graph captured fixed teacher-forced multi-token window,
  using the same packed decoder, cache offsets, static token buffer,
  output semantics, and a separate per-visit cache.

The graph is captured after warmup and replays an entire fixed window
of decode calls, with prefill/reset outside capture. Capture time is
reported separately. One host synchronization per window for every
arm. This isolates launch/dispatch overhead, but a fixed teacher-forced
graph is not a dynamic autoregressive serving graph. No greedy
throughput or graph-serving claim. Graph capture or parity failures
are recorded; a failed arm receives no timing score. CUDA runtime
failure may invalidate the session and block the whole run.

The CPU tests check the packed embedding/head tie, independent dequant,
same-Q4 full and cached logits, and the single-token fused dispatch API
via an independent CPU stand-in. They cannot qualify Triton machine code.
Actual CUDA qualification, same-checkpoint matched-format llama.cpp CUDA,
dynamic CUDA Graph decoding, optimized quantized prefill, and a standalone
VRAM/throughput benchmark remain open. This is development-only;
C/D schedules are outside the frozen A/B comparison family and require
separate prospective independent-session registration before confirmation.


Before full-model D benchmarking, qualify the same byte-paired kernel
against the independent FP64 projection oracle:

    python -m mechinterp.bpd.experiments.dg_sass01.q4_projection \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --byte-paired --out runs/dg_sass01/d_projection.json

This adds nine byte-paired schedules (rows 2/4/8, byte tiles 128/256/512,
four warps) to the existing projection baseline arms. All schedule
outcomes are development-exposed; freeze a selected schedule before
a separate held-out full-model evaluation. No measured winner yet.


## E. Packed-only greedy autoregressive CUDA Graph (implemented; unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.graph_decode \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --contexts 128 512 1984 --steps 64 --graph \
      --out runs/dg_sass01/e_greedy.json

This is a separate packed-only process: no resident dense Q4 or original
FP32 model. Stage D numerical qualification against the independent dense
Q4 oracle remains a prerequisite for interpreting E. Stage E uses the
same packed representation and kernel schedule, tied embedding/head,
24 logical visits and separate FP32 KV per visit.

Arms are existing sliced greedy eager, fixed-capacity masked greedy eager,
and a one-token CUDA Graph replay of that fixed-capacity operation.
Greedy argmax, generated-token recording, cache writes, position increment
and the feedback token buffer stay on-device. The graph captures
one step, not a teacher-forced token list; every replay consumes its own
previous prediction. RoPE and mask are selected by device position.
A host loop launches one replay per generated token and synchronizes once
per measured window. No end-of-sequence policy or multi-request server
is included: fixed prompt and generation length, batch one. Cache capacity
and capture state are fixed for each case. No graph across different prompts
or context geometries is claimed.

The fixed-capacity attention path scans the full allocated KV capacity
on every step and masks future positions. The capacity defaults to the
prompt length plus generation steps; use --capacity 2048 to expose the
cost of a long reservation even at small contexts. Compare against sliced
eager as well as fixed eager: graph replay can reduce dispatch cost while
the fixed-size attention work can negate it. CUDA Graph warmup/capture
is outside measured decoding and reported separately.

Every arm must agree with the packed sliced greedy reference on the
complete generated token trajectory, next-token argmax, and each logit
vector (the D-stage FP32 arithmetic tolerance). Verify every timed
trajectory as well. CPU fixtures exercise stale finite masked tails,
position advancement, resets, per-visit cache identity, and packed-only
loader parity. CUDA kernel, graph capture and GPU parity still need
local hardware execution. A failed graph arm is retained with no speed
score. A failed eager arm blocks the run.

Report per-arm allocator peaks after freeing prior arms' caches, with
one packed model resident. Setup/qualification/prefill/capture allocations
are included in peaks; allocator values exclude CUDA driver/runtime
allocations and other processes. Multi-token prefill still materializes
each projection into FP32. Report packed weight bytes independently.
For this exact group-64 format, expected unique parameter storage is
531,111,936 bytes (including FP32 norms); FP32 per-visit K and V at
capacity 2048 add 201,326,592 bytes, before activation, prefill,
workspace, graph-pool, allocator and driver memory. Verify actual
allocation receipts on the device rather than presenting this lower
bound as observed VRAM.

Randomize arm order within each context/seed but run arms serially
to avoid resident duplicate caches distorting memory. Trial repeats
share a session, are not independent statistical units, and cannot
establish a causal mechanism. Record the GPU lease, temperature,
clocks, power, OS and driver independently. No production speedup
or comparison to llama.cpp CUDA has been measured.


## F. Tiled Q4 prefill (implemented, GPU qualification pending)

Stage F removes whole-matrix FP32 materialization from multi-token
linear projections. The packed Q4 GEMM reads nibble codes and FP16
scales per output/reduction tile, forms represented FP32 weights locally,
then accumulates in FP32. It uses explicit Triton dot precision
(tf32x3 default; ieee optional). No plain TF32 or FP16 truncation,
no automatic precision fallback. Availability and arithmetic accuracy
on SM120 must be tested; tensor-core lowering and speed are not assumed.

First qualify individual projections using the actual local weights:

    python -m mechinterp.bpd.experiments.dg_sass01.prefill \
      --mode projection --checkpoint /local/native/model.safetensors \
      --sha256 <trusted-sha> --contexts 16 128 512 \
      --tiles m16n32k32w4 m32n32k32w4 m32n64k32w4 m32n64k64w4 m64n64k32w4 m64n64k64w8 \
      --out runs/dg_sass01/f_projection.json

Omit checkpoint and SHA only for the synthetic projection smoke.
Each tile is compared with resident same-Q4 FP32 GEMM, its identical
sham, and per-invocation materialization plus GEMM. Inputs are identical.
A full matrix relative L2 gate of .0002 and a deterministic sample of
up to 8 token rows x 16 output rows against independent NumPy FP64
(dot tolerance rtol .0002, atol .00003) precede timing. The candidate
also must reproduce its output on a repeated launch. Report every
attempted tile, precision, failure and randomized timing trial.
The optional ieee precision is a distinct arm, not an implicit repair.

Then qualify end-to-end prefill (default tile below is an unmeasured
engineering default, choose a tile based on exposed development data):

    python -m mechinterp.bpd.experiments.dg_sass01.prefill \
      --mode model --checkpoint /local/native/model.safetensors \
      --sha256 <trusted-sha> --contexts 128 512 2040 --steps 8 \
      --tiles m32n64k32w4 --out runs/dg_sass01/f_model.json

One packed-only model is resident. Sequential arms share the same
physical weight storage, exact cyclic visit order and FP32 KV semantics;
the multi-token projection path is the sole intended change.
The baseline materializes one full FP32 matrix at a time; tiled arms
do not. Single-token projection uses the existing qualified Stage D
GEMV, including the last-token tied head. Store the baseline prefill
logits, written K/V prefix per logical visit and subsequent teacher-forced
decode logits on the host. Gate all candidate logits with D's relative
L2 <= .002 and cosine >= .99999 and require equal top-1; compare each
written KV tensor with relative L2 <= .002. The cache tail is excluded.
All timed prefill outputs are checked again. Failed arms receive no
aggregate latency score. Report per-arm peak CUDA allocator memory,
including qualification, prefill and decode allocations, not total
process VRAM. Model parity here is relative to materialized same-Q4
weights, not original FP32 task accuracy. Stage D remains a prerequisite
to interpreting the shared single-token GEMV.

After the default tile passes model qualification, the Stage E greedy
runner can use the fused prefill path:

    python -m mechinterp.bpd.experiments.dg_sass01.graph_decode \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --contexts 128 512 --steps 32 --graph --tiled-prefill \
      --out runs/dg_sass01/f_greedy.json

Run the same E command without --tiled-prefill in a separate process
to compare standalone peak allocation and prefill throughput. Stage E
checks its own greedy baseline; F provides the independent cross-prefill
parity gate. The integration option selects only the frozen default
m32n64k32w4/tf32x3. Other tile schedules remain exposed development arms.
A CPU contract verifies that the dispatcher cannot materialize a full
matrix in its multi-token tiled branch, and tests sampled arithmetic
and written-cache checks. It uses a stand-in, not compiled GPU code.
No hardware speed, memory reduction, llama.cpp CUDA or native task
quality is claimed. Stage F is outside A/B's frozen comparison family.


## G. Shared-storage QKV and SwiGLU projection fusion (implemented, unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.fusion \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --contexts 128 512 --steps 16 --graph --tiled-prefill \
      --out runs/dg_sass01/g_fusion.json

Run initially without --graph and --tiled-prefill if E/F have not passed
local GPU qualification. Stage D same-Q4 arithmetic qualification
remains a prerequisite. The input checkpoint and packed representation
are unchanged. Each physical block's packed Q/K/V matrices and gate/up
matrices are concatenated along their output-row dimension once at
startup. Individual split projections become contiguous views into
the same backing buffers, so both arms use identical weight bytes.
The runner checks unique storage by backing-buffer identity, including
the group views, against the original packed storage. Temporary
concatenation memory and preparation time are reported separately.

The cumulative development arms are:

| Arm | QKV | Gate/up | Decode activation |
| --- | --- | --- | --- |
| split | separate | separate | torch SiLU and multiply |
| split_sham | separate | separate | identical |
| qkv | grouped | separate | torch |
| grouped | grouped | grouped | torch |
| swiglu | grouped | paired | fused kernel epilogue |

QKV grouping is row concatenation and one projection dispatch; RoPE,
GQA attention and output projection remain unchanged. It does not prove
activation load sharing across different CTAs. Gate/up grouping in the
prefill path is also concatenation, followed by separate SiLU/multiply.
The single-token SwiGLU kernel loads each activation pair once for the
matching gate/up row pair, accumulates both FP32 reductions and writes
only the post-activation result. This increases per-program register
pressure and may reduce occupancy; the default row/tile/warp schedule
is an unmeasured starting point. The fused exponential may differ
numerically from Torch SiLU. All candidate logits and next-token choices
must pass the registered same-Q4 numerical and greedy trajectory gates.
The split and fused arms retain the exact same 24 logical visits and
distinct per-visit KV buffers.

The source-level projection count per generated token is 169 for split,
121 for QKV-only, and 97 for grouped or fused SwiGLU (including the tied
head, excluding embedding). The paired epilogue also removes two
explicit activation operations per visit in the single-token path.
These are expected dispatch/operation counts, not profiler measurements
or an end-to-end latency claim. Multi-token prefill still uses separate
SiLU/multiply even in the swiglu arm.

All arms compare prefill logits, written logical KV and the complete
greedy trace against the split packed reference. The same-Q4 tolerance
is inherited from D/E/F; strict next-token equality is required.
If --graph is requested, also run fixed-capacity eager (the matched
graph control) and sliced eager (actual-length attention control).
Jobs are shuffled within context/seed and run serially. Record
qualified timings and allocator peaks, and every failure. A failed
baseline blocks the run; candidate failures yield a nonzero exit code
and retain their receipts. No candidate timing is admitted after
failed full-trace qualification. CPU fixtures cover regrouping, exact
represented-weight identity, storage aliasing, and dynamic greedy parity
with an independent CPU stand-in for the paired epilogue. They do not
compile or qualify the Triton kernel. GPU sessions and CUDA Graph
capture remain unmeasured.

The five projection arms and optional execution modes are exposed
engineering development, outside the frozen A/B comparison family.
Do not promote a selected schedule without fresh session-level
registration and the independent EvalMath gate.


## H. Conditional Q4 FFN group execution (implemented, unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.conditional \
      --checkpoint /local/native/model.safetensors --sha256 <trusted-sha> \
      --contexts 128 512 --steps 8 --fractions .5 .75 .875 \
      --out runs/dg_sass01/h_conditional.json

Stage G is the dense execution baseline. Stage D and G must pass
hardware arithmetic qualification first; optional --tiled-prefill
requires Stage F qualification. This stage uses eager, teacher-forced
single-token decode to hold the token history and physical intervention
dose fixed; multi-token prefill, QKV/attention and all 24 logical
visits remain unchanged. CUDA Graph capture is not supported here.

The FFN is partitioned into contiguous 64-neuron groups, aligned to
the Q4 down-projection scale groups. An active group computes its
gate/up rows, paired FP32 SwiGLU and corresponding down-projection
columns. The compact GPU kernels read only selected group weights;
they reduce into the full residual dimension. Retention is rounded
to an integer number of groups per physical block, with the exact
active counts and logical-visit work recorded.

Selectors:
- all: full group retention, mandatory same-function positive control;
- certified: eliminate a group only if every channel has a zero
  represented gate row, up row, or down column. This is an algebraic
  zero-contribution certificate for finite activations; numerical
  floating-point agreement must still pass. Zero entire FFNs use a
  zero residual update. Record the certified group count per block;
  trained dense weights may have no certified zeros at all;
- random: fixed, seeded per-block group ordering, same retention;
- static: rank groups by summed product of gate-row, up-row and
  down-column L2 norms; a structural proxy, not a causal bound;
- sketch: choose representatives with large down-column norms,
  estimate their gate/up activations from a fixed seeded subset of
  input coordinates, and rank group contributions by absolute
  estimated SwiGLU times down-column norm. Default two
  representatives per group, 64 coordinates. Top-k selection is
  included in timed execution. The proxy is untrained.

Each policy/fraction gets a dense masked reference (compute every
gate/up row, zero excluded activations, compute full down projection)
and compact execution using the same selected mask. First freeze the
dense masked reference's complete per-visit group decisions and replay
them through the compact path, gate logits against the reference, and
require equal top-1. Then run the compact policy live; retain the
complete live decisions, mask matches, and logit drift both from
the masked reference and from the unrestricted dense model. Live
dynamic selections can diverge after arithmetic perturbations.
The all and certified arms must also pass unrestricted dense parity;
random/static/sketch at partial retention are approximate, with
unrestricted model fidelity reported descriptively rather than
silently gated into an exact-equivalence claim.

Timing uses live selection, never the frozen trace. For every job
shuffle dense, dense sham, masked dense and compact arms within each
trial. Timing includes selector, index construction, active FFN kernels
and the rest of each decode step. Prefill is outside decode timing.
Each timed final logit must reproduce its respective qualified live
trace. No timing score is admitted if the job fails. Save every
failure; a failure of all or certified blocks the run. GPU allocator
peaks include qualification buffers and selector storage; report
preparation time and selector storage separately. Work counts refer to
the gate/up/down matrix elements selected across logical visits;
these are analytical counts, not measured bandwidth or FLOPs.

The CPU fixtures use independent dense compact-row/column arithmetic
to test structural zeros, sorted equal-dose group selection, frozen
mask replay and full tied-model logit parity. They do not compile
the GPU kernels. The dynamic sketch is BPD-inspired, not the learned
BPD factorization in mechinterp/bpd/components.py: there is no
factor-to-neuron-group alignment, trained selector, certified
approximate group, or task-quality evidence yet. Synthetic token
histories support arithmetic and latency diagnostics only. Before
learning a true BPD selector or claiming preserved reasoning, register
disjoint calibration/development/held-out task roots, a matched
selection and physical compute budget (including selector FLOPs),
random/static/shuffled controls, task accuracy/NLL and latency
noninferiority targets, and the EvalMath independent-unit preflight.
Keep the complete search exposure and failed outcomes. H is outside
the frozen A/B comparison family and remains development-only.


## I. Learned pass-conditional group routing (implemented, GPU unqualified)

This stage learns a structural FFN-group selector from actual local Aleph
activation traces. It does **not** fit the BPD component factorization in
mechinterp/bpd/components.py, certify the safety of approximate removal,
or show that local residual contribution predicts global reasoning quality.

Inputs are two separately frozen local JSONL manifests, with trusted SHA-256
digests, and the SHA-256 of the tokenizer identity used to produce the token
IDs. Every line is one choice task:

    {"split":"calibration","root_id":"example-root","family_id":"example-family","prompt_ids":[1,2,3],"choice_ids":[6,7],"answer_id":6,"verification_ref":"local-independent-oracle-receipt","tokenizer_sha256":"<64-hex-digit-digest>"}

The development manifest uses split "development" and distinct root,
family and prompt identities. Token IDs above illustrate the schema only,
not an actual task. The loader checks SHA-256, tokenizer identity, distinct
choice IDs, valid vocabulary, bounded lengths, exactly one row per root,
and no exact tokenized prompt duplicates. Require at least eight distinct
families per manifest for a small engineering pilot; use substantially
more for inference. A family may contain multiple roots, but cannot cross
the split. External provenance must establish family independence,
tokenizer correctness and the independently verified answers; a
verification_ref string is not proof that these have been audited.
Never place sealed BPD/EvalMath task roots in either exposed manifest.
The runner cannot read a confirmation split.

    python -m mechinterp.bpd.experiments.dg_sass01.learned_routing \
      --checkpoint /local/native/model.safetensors --sha256 <checkpoint-sha> \
      --calibration /local/calibration.jsonl --calibration-sha <calibration-sha> \
      --development /local/development.jsonl --development-sha <development-sha> \
      --tokenizer-sha <tokenizer-sha> --fractions .5 .75 .875 \
      --policy-out runs/dg_sass01/i_policy.safetensors \
      --out runs/dg_sass01/i_routing.json

Stage D/G/H hardware parity must precede interpretation; use optional
--tiled-prefill only after F GPU qualification. Stage I runs the full
dense prefix, then routes the final prompt token across the unchanged
logical visits. Single-token answer choice is scored from the resulting
logits. It is a bounded multiple-choice probe, not multi-token generation,
tool use or a general reasoning benchmark. The dense baseline's prefix
cache is shared across dev arms; each logical visit overwrites only the
final slot before consuming it. CPU fixtures check prefix immutability.
Prefill is outside the matched final-token timing.

Calibration computes each represented Q4 down-projection group's
Gram matrix G = W_group^T W_group once, in FP32. For the dense SwiGLU
activation a, energy a^T G a estimates the squared L2 norm of that group's
local residual contribution. This is the isolated removal effect at that
FFN state in real arithmetic, not a bound on joint removal or downstream
logits. FP32 Gram and activation reductions introduce numerical error.
Targets are centered log1p of group norms normalized by their mean.
Features concatenate signed and absolute values of fixed seeded hidden
coordinates. Defaults: 32 coordinates (64 features), ridge lambda .1,
two representatives per group for the separate untrained sketch control.
Each calibration family has equal total fitting weight. The ridge fit uses
an FP64 centered weighted solve on CPU, then freezes FP32 coefficients.

The calibration targets never use correct-answer labels. A fit per
logical visit is compared to a fit pooled by physical block, an
intercept-only per-visit policy, and a shuffled-family per-visit fit.
The latter uses a seeded bijection of family mean targets from different
families, preserving equal-family target means and the visit structure,
but smoothing within-family variation. It is a negative control, not
an identical empirical target distribution if families have >1 root.
The policy file is saved before development is opened. This freezes
the fitted parameters; a later split-validation failure can leave the
calibration-only artifact but blocks the campaign. Both outputs are
create-only. Record file and dependency hashes, fit root order, and
shuffled donor map. No automatic policy selection or release.

At each of 50/75/87.5% retention, compare fixed random, static weight norms,
untrained sketch, learned per-visit, learned per-physical-block, learned
intercept, and shuffled-family per-visit (21 jobs). Dense, dense sham,
all-active compact and structurally certified-zero compact add four
mandatory controls. Retain actual rounded group budgets and masks.
Every compact live prediction is replayed with its exact masks through
the full masked-dense reference. Require same-mask logit parity and top-1
agreement. Full-retention and structural-zero controls also require
unrestricted dense parity. Approximate live-vs-dense drift is descriptive.
Charge live feature extraction, prediction, selection and indexed kernel
work in the timed final-token call. No frozen-mask timing. Record each
root, all timing repeats, externally supplied verification reference,
answer choice, full-vocabulary and choice NLL, dense drift, work count,
and every failure. Jobs are randomized per root; timing repeats on one
GPU session do not create independent hardware units.

Report equal-family-weighted accuracy, choice NLL, full-vocabulary NLL,
paired deltas against dense, and paired learned-vs-control contrasts
at identical retention. Show a descriptive Pareto set over accuracy,
choice NLL and host latency; no incomplete arm aggregate or frontier
if mandatory controls fail. No p-value, confirmation or promotion.
Future work must reserve fresh externally verified task families, a
scientifically meaningful accuracy loss margin and matched-dose
selector benefit, collect independent-session timing data and run
the EvalMath preflight on actual development effects and shams.
No confirmation release is authorized. The CPU suite checks weighted
fit, repeated-visit versus pooled behavior, Gram arithmetic, split
separation, mask replay and shared prefix identity. It uses dense
stand-ins, so CUDA compilation, task fidelity and speed remain unknown.


## J. Downstream task-loss learned group routing (implemented, GPU unqualified)

Use the same independently verified, hash-locked tokenized choice-task
manifest schema as Stage I. Calibration and development must be distinct
families, roots and tokenized prompts. Confirmation data is forbidden.
Run D/G/H GPU arithmetic qualification before interpreting these results.
No automatic checkpoint download, paid teacher or external SASS execution.

    python -m mechinterp.bpd.experiments.dg_sass01.task_loss_routing \
      --checkpoint /local/native/model.safetensors --sha256 <checkpoint-sha> \
      --calibration /local/calibration.jsonl --calibration-sha <calibration-sha> \
      --development /local/development.jsonl --development-sha <development-sha> \
      --tokenizer-sha <tokenizer-sha> --pairs 4 --drop-groups 1 --dev-pairs 1 \
      --policy-out runs/dg_sass01/j_policy.safetensors \
      --out runs/dg_sass01/j_task_loss.json

The default uses four paired interventions per logical visit per
calibration root (96 pairs, 192 isolated suffix forwards, plus audits).
For each pair sample disjoint groups A and B uniformly, with equal
drop count d; no selection from their measured losses. Hold the dense
prefix and all other visit computations fixed. At the target visit,
zero the selected 64-neuron group(s) **after** SwiGLU and before the
down projection; later visits execute normally with the intervened
residual. Observe the externally verified answer's choice NLL L_A,
L_B and unrestricted dense loss L_0. Store both individual deltas
and the signed training label (L_A-L_B)/d. Default d=1; larger
d estimates a bundle contrast and assumes additivity only in the fit.

Calibration captures the residual after attention and the dense
SwiGLU activation at each logical visit. Suffix execution recomputes
the target FFN output, then reruns every subsequent logical visit
and the tied head. Previously written prefix KV is immutable; each
subsequent visit overwrites its current-token KV before reading.
No earlier visit needs to be rerun. For three cyclic audit visits
per root, compare no-drop suffix to unrestricted dense and both
first-pair suffix interventions to complete intervened forwards.
Every logical visit must be audited at least once. Require the
Stage H numerical/top-1 gate and choice NLL absolute error <=1e-4.
Store audits and numerical discrepancies; a failed audit blocks the
campaign. The CPU fixture audits every visit including a tied block.
This is a deterministic intervention on the represented Q4 model,
not evidence of a generally transferable mechanism.

Fit a family-weighted paired ridge model for a group's removal cost:
score = group bias + shared coefficient dot four cheap group features.
Features are centered log-normalized static salience and live sketch
salience, squared sketch and the static/sketch interaction. Use the
difference of average feature vectors for the two equally sized
dropped sets, and the difference of their group-indicator vectors.
Separate positive ridge penalties regularize group biases (.01) and
feature coefficients (.1). No intercept for the difference design.
A group never sampled has zero fitted bias; shared features still
score it. Record family coverage per group and all paired labels/
design feature differences; sparse coverage limits interpretation.

On the same calibration roots collect Stage I local residual-energy
targets and fit its per-visit, physical-pooled and intercept-only
predictors. Compare those with task-loss per-visit, physical-pooled,
intercept-only and a balanced family sign-flip sham (one sign per
family, shared across all logical visits). The sign sham preserves
target magnitudes and intervention/feature design, not necessarily
the marginal distribution of signed labels. All fits are frozen in
a single create-only safetensors artifact before the development
manifest is opened. No development update or policy selection.

Default development diagnostic: one fresh matched pair per visit
per root, with a distinct seed; predict the signed loss contrast from
the untouched dense state using frozen energy and task-loss policies,
static/sketch, and the expensive local-energy oracle. Report
family-weighted sign accuracy on pairs outside the provisional
1e-4 numerical tie region, with unresolved pairs/families explicitly
counted. This threshold is a numerical screen, not a calibrated
scientific effect floor. Disable with --dev-pairs 0. No diagnostic
prediction is used to fit the policy or choose a winner.

Development evaluation compares 10 partial-retention policies at
50/75/87.5% retained FFN groups (30 jobs), plus dense, dense sham,
all-active compact and exact-zero compact (four controls). The
dense prefix is shared for all final-token decisions. Compare live
compact masks to an exact-mask full-computation replay; require
same-function numerical/top-1 parity. Full controls additionally
require dense parity. Compare approximate candidates at identical
rounded budgets against energy, random, static and sketch controls.
Measure synchronized GPU and host latency including live selector
overhead, excluding dense prefill, fit and scoring. Keep all
failures, complete-family paired task accuracy and NLL deltas,
raw timing, group masks, analytical work, and descriptive Pareto
frontier only when mandatory controls are complete. This is a
one-token choice benchmark, not multi-token reasoning generation.

The local contribution energy is not a sufficient statistic for
task loss. Neither a high paired-sign score nor a lower development
NLL establishes safe pruning or learned BPD factorization.
Single-group ablations do not identify interaction terms among
groups or visits, so large retention changes extrapolate beyond
the calibration intervention dose. Future experiments should
measure bundle interactions, match selector time, use independent
verified task families and pre-register noninferiority margins
and meaningful effects. The EvalMath preflight requires actual
development effects and independent sham variation; no
confirmation is authorized or performed. Hardware execution and
scientific effect estimates remain pending.


## K. Joint-ablation interaction-aware routing (implemented, GPU unqualified)

Use Stage J's local SHA-locked checkpoint and independently verified
tokenized choice-task manifests. Calibration and development families
must be disjoint. No confirmation manifest is accepted. D/G/H arithmetic
qualification is required before interpreting any GPU results.

    python -m mechinterp.bpd.experiments.dg_sass01.interaction_routing \
      --checkpoint /local/native/model.safetensors --sha256 <checkpoint-sha> \
      --calibration /local/calibration.jsonl --calibration-sha <calibration-sha> \
      --development /local/development.jsonl --development-sha <development-sha> \
      --tokenizer-sha <tokenizer-sha> --pairs 3 --drop-groups 1 \
      --diagnostic-doses 1 4 --dev-pairs 1 --rounds 2 \
      --policy-out runs/dg_sass01/k_policy.safetensors \
      --out runs/dg_sass01/k_interaction.json

At a single logical visit, sample two disjoint, uniformly random
equal-sized groups/bundles A and B, each of d FFN groups. Measure the
dense choice loss L0 and the three isolated suffix losses L_A, L_B,
L_AB. The interaction contrast is

    I(A,B) = L_AB - L_A - L_B + L0.

Record all four losses, masks and feature designs. The additive model
is refit on the same paired single-bundle measurements, target
(L_A-L_B)/d. Fit the interaction model to I(A,B)/d^2. Default d=1
identifies a pairwise finite difference at the particular dense state.
For d>1 the normalized contrast is a cross-bundle average, which can
contain higher-order effects; the additive bundle label can also
include within-bundle interactions.

Reuse Stage J's snapshot/suffix replay. For three cyclic audit visits
per calibration root, compare no-drop suffix to dense and each of A,
B and their union to full intervened forwards. Gate numerical parity
and choice-NLL absolute error <=1e-4; require audit coverage of all 24
logical visits. Default calibration uses 72 pairs and 216 non-audit
suffix calls per root, plus three no-drop suffix and ten full-forward
audits. Reserve an explicit suffix-call cap before loading the model,
using the maximum possible development root count (default 64).
Full-forward audits are reported separately. This is a call count,
not GPU seconds or a guarantee of total runtime.

Augment the four Stage J group features with a constant, yielding
five-dimensional vectors psi_g. Fit a symmetric 5x5 bilinear matrix
B (15 distinct coefficients) with family-weighted ridge, using the
cross-feature average over A x B. Compare a per-logical-visit B, a
physical-block pooled B, a zero B and a family-sign-shuffled B.
The four arms all hold the *same* additive per-visit fit fixed. They
use the same feature/optimizer structure and retention dose; timings
include all selector work. The zero-B arm executes the interaction
optimizer rather than a special shortcut and should reproduce the
additive keep set, including its initial tie decisions.

For the dropped set D at a fixed visit, approximate removal cost:

    C(D) = sum_{g in D} c_g + sum_{g<h in D} psi_g^T B psi_h.

Use the exact algebraic identity for the predicted pair sum:

    S = sum_{g in D} psi_g
    pair_sum = (S^T B S - sum_{g in D} psi_g^T B psi_g)/2.

No dense G x G interaction matrix is materialized. Starting at the
additive keep-top-k solution, propose a new fixed-cardinality drop set
using the current interaction-adjusted marginals, subtracting the
self-interaction for members of D. Accept only a strictly smaller
predicted C(D). Default two rounds, on-device; no dynamic-shape
nonzero or tensor scalar extraction in the selection path.
This is a bounded heuristic, not a globally optimal solution or
guarantee of actual task-loss improvement. CPU tests recover a planted
bilinear model, compare the low-rank objective to explicit unordered
pairs, check fixed dose and monotone predicted cost, and audit union
suffix replay and compact-mask parity on a tiny tied model.

Freeze all fit parameters in one create-only safetensors artifact
before reading development. By default diagnose one fresh matched
pair per visit at doses one and four on every development root,
record all predictions, and summarize family-weighted MSE/MAE and
sign accuracy per dose. The raw interaction tie screen is 4e-4 NLL
units (not a calibrated scientific effect floor). Zero-B is the
zero-prediction comparator; report unresolved families and pairs.
No development update or automatic selection. The larger diagnostic
dose examines extrapolation but does not validate aggressive pruning.

End-to-end development evaluation uses 11 approximate policies at
50/75/87.5% retention (33 jobs) plus four full-budget controls.
Report paired interaction-vs-additive, zero-optimizer, pooled,
sign-sham, energy, static, sketch and random contrasts with the same
physical budget. Preserve same-mask replay, full control parity,
complete family reporting, selector-inclusive synchronized latency
and the descriptive accuracy/NLL/latency frontier from Stage J.
All work remains in the final-token choice setting, not multistep
reasoning. Interaction terms across different logical visits and
higher-order within-visit interactions are not modeled. Large drop
sets are extrapolation from the small calibration dose, with no
safe-removal certificate. GPU qualification and real-task results
remain outstanding; independent held-out scientific confirmation
requires separate prospective registration and EvalMath preflight.


## L. Directed cross-visit interaction learning (implemented, GPU unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.cross_visit_routing \
      --checkpoint /local/native/model.safetensors --sha256 <checkpoint-sha> \
      --calibration /local/calibration.jsonl --calibration-sha <calibration-sha> \
      --development /local/development.jsonl --development-sha <development-sha> \
      --tokenizer-sha <tokenizer-sha> --cross-pairs 2 --cross-dose 1 \
      --diagnostic-doses 1 4 --dev-cross-pairs 1 \
      --policy-out runs/dg_sass01/l_policy.safetensors \
      --out runs/dg_sass01/l_cross_visit.json

The ten directed edges are logical visits (1,11), ..., (10,20), each
joining two visits to the same physical block. No arbitrary cross-block
edges or multi-token sparse generation. Preserve all original logical
visits and the dense prefix. D/G/H hardware qualification and verified,
disjoint calibration/development task families remain prerequisites.

For each edge, sample a dropped set A at its earlier visit and equal-sized
late sets B=A (same physical group identities) and B disjoint from A.
Measure L0, L_A, L_B and L_AB, where losses are choice NLL on the same
verified task. Record I = L_AB - L_A - L_B + L0. After applying A, capture
the late FFN boundary before removing B, including the changed group
features. Compute joint loss by replay from this conditional snapshot.
All suffix replays retain the exact prefix KV; each subsequent logical
visit overwrites its final-token slot. At two cyclic edges per calibration
root, audit early-only, conditional no-drop, same-group joint and
disjoint-group joint against full forwards or the appropriate early-only
reference. Gate on Stage J's numerical parity and NLL tolerance.
Require coverage of every edge for all four audit kinds.

Refit the Stage K additive and within-visit predictors on the same
calibration roots. For each late B, evaluate the frozen within-visit
objective on the original dense state and the state after A, using
the same group IDs. Call that change S. Fit the residualized normalized
target (I-S)/d^2, where d=|A|=|B|. This subtraction is a model-based
attempt to avoid double-counting the changed live hidden state, not a
causal mediation identity. The raw-interaction comparator fits I/d^2
without subtracting S.

For each repeated-block edge fit a directed 5x5 matrix M (25 coefficients)
and one same-group overlap coefficient gamma. The design uses the
outer product of the early and conditional-late mean augmented features,
plus |A intersect B|/d^2. Family-weighted ridge regularizes every
coefficient. Directional matrices need not be symmetric. Default
calibration dose one estimates local finite differences; larger bundles
can include higher-order effects. At the live late visit add to each
candidate group's removal cost:

    correction_g = (sum_{a in earlier_drops} psi_a)^T M psi_g
                   + gamma * 1[g in earlier_drops].

The five-feature sum and earlier drop indicator are computed when the
earlier mask is chosen, retained only within the current final-token
forward, and cleared at the first logical visit. The late policy uses
the actual live state and bounded Stage K within-visit optimizer.
All later masks are fixed-cardinality and all selection work is timed.
This is a forward greedy history correction, not a joint optimization
over past and future decisions. No guarantee of task loss reduction.

Six history arms: edge-specific residualized fit, pooled residualized
fit, zero matrix/overlap with the same history overhead, family-sign
sham, wrong-history (cyclically shifted earlier group IDs), and raw fit.
The zero control must reproduce the within-visit Stage K arm's masks,
answer predictions and NLL at every matched root/retention; otherwise
block the reported frontier. Compare also the within-visit interaction,
additive loss, local-energy, random, static and sketch policies.
Default: 12 approximate policies times three retention levels plus
four full-budget controls = 40 jobs. All use the same prefix, group
geometry and rounded physical budget. Same-mask numerical replay,
complete roots and mandatory controls are required; no survivor-only
aggregate. The wrong-history arm is evaluated end-to-end rather than
on the pair diagnostic, whose stored features are for the actual mask.

Default calibration uses 216 Stage K suffix calls plus three no-drop
audits per root, and 100 cross-visit suffix calls plus two conditional
no-drop audits per root. Reserve the conservative suffix-call budget
before model loading using the maximum development root count, report
full-forward audits separately, and stop if the cap is exceeded.
Freeze all fits in one create-only safetensors before opening development.
On development, measure fresh pairs at doses 1 and 4, separated by dose
and relation; report family-weighted MSE/MAE and resolved sign accuracy
of the extra correction, alongside raw interaction and state-shift
magnitudes. The 4e-4 residual NLL screen is only numerical, not an
independent scientific effect floor. Preserve every label and audit.
No automatic selection or confirmation access.

CPU contracts cover directional coefficient recovery, family weighting,
residualization, direct versus compact history correction, joint suffix
replay, zero-history equivalence, history reset and exact-mask replay.
They do not exercise GPU code. Calibration removes groups at isolated
edges while live routing drops groups throughout the model. Consequently
large drop sets and multi-visit histories are extrapolation; neither
cross-block interactions nor higher-order terms are identified. Task
fidelity and GPU speed remain unmeasured; EvalMath preflight and separate
confirmation authorization are required before scientific claims.


## M. Globally budgeted logical-visit allocation (implemented, GPU unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.global_budget \
      --checkpoint /local/native/model.safetensors --sha256 <checkpoint-sha> \
      --calibration /local/calibration.jsonl --calibration-sha <calibration-sha> \
      --development /local/development.jsonl --development-sha <development-sha> \
      --tokenizer-sha <tokenizer-sha> --fractions .5 .75 .875 \
      --count-step 4 --min-fraction .25 \
      --policy-out runs/dg_sass01/m_policy.safetensors \
      --out runs/dg_sass01/m_global_budget.json

Use disjoint verified local calibration/development families and the exact
native checkpoint. No confirmation input is accepted. Stages D/G/H GPU
arithmetic qualification is required before interpreting results. This
stage refits the Stage K within-visit predictors, not Stage L's cross-visit
history correction.

### Absolute calibration and cost curves

Stage J's paired contrast fits identify costs only up to a visit-specific
constant. Such an offset has no effect on a within-visit top-k selection,
but affects the relative value of spending a group at different visits.
For every singleton intervention measure the loss delta against the
unrestricted dense forward. Fit the relative singleton predictor as in J,
then add a visit-specific offset equal to the family-weighted mean residual
of the absolute singleton labels. The calibration uses exactly the same
three intervention losses per pair as K (A, B, and their union).
Record the absolute feature vectors and check their differences against
the original fitted pair design. The extra dense capture must agree with
the original dense choice loss. Audit every logical visit's union replay.

For visit v with n_v groups, estimate a removal-cost curve C_v(k) for
keeping k groups by dropping the n_v-k lowest additive-cost groups.
The quadratic curve uses the same nested additive-ranked drop sets,
including the fitted within-visit pair interaction. Compute their pair
sums by the five-dimensional prefix identity rather than constructing
a dense group interaction matrix. The quadratic curve is a feasible
surrogate, not the exact minimum over subsets. At the selected count,
the Stage K bounded optimizer can refine the within-visit mask. Average
each cost curve over calibration roots, giving each task family equal
weight. Freeze all fits, absolute anchors, curves, schedules and future
value tables before opening development.

### Exact physical group budget

Every group has 64 FFN channels. Verify that gate/up/down projected
weight elements per group are the same across all logical visits
(64 * (2 * input_width + output_width)); otherwise stop. Attention,
embedding/head and all 24 visits remain intact. For fraction f define
uniform counts u_v = round(n_v*f), using the existing bounded rounding.
The global target B is the sum of those integer counts. Each allowed
count belongs to a lattice congruent to u_v modulo count_step (default 4),
with a minimum-retention floor (default .25) and upper bound n_v.
Uniform allocation is always feasible. This lattice reduces the number
of distinct variable-sized kernel configurations.

Solve the frozen separable cost by backward integer DP:
V_v(b) = min over allowed k of C_v(k) + V_(v+1)(b-k),
with V_end(0)=0 and infeasible states infinite. Choose a deterministic
minimum, using smaller k for a tie. This is exact for the frozen curves
and lattice, not globally optimal routing in the nonlinear model.
The static-shuffled control permutes counts only between visits with
identical allowed-count lattices, preserving total work and the count
multiset in those strata.

Online allocation observes the live pre-FFN state, forms the corresponding
live curve, and chooses k minimizing that curve plus the frozen expected
future value at the remaining budget. It cannot read later live states.
It must spend exactly B by the last visit. The count is copied to the
host for the variable-sized compact kernel launch; this synchronization,
cost-curve formation, DP lookup and all group selection are timed.
The online-expected control forms the same live curve but uses the
frozen expected curve for the allocation. Its masks and task predictions
must agree with the static allocation using the same within-visit selector.
If any required comparison fails, block the descriptive frontier.

### Arms and audit

At each of the three default fractions compare 11 policies:
uniform random, uniform additive, uniform quadratic; static and
stratum-shuffled static allocation with additive or quadratic selection;
online expected-only and live online allocation with additive or
quadratic selection. Four mandatory full-budget controls give 37 jobs.
The allocation-only paired comparisons keep the within-visit selector
fixed. All partial arms execute the same exact total number of FFN
groups. Report actual masks, counts per visit, total group count,
weight-element work, task choice and full-vocabulary NLL, and measured
GPU/host latency. Group count is a physical FFN work proxy, not a claim
of identical bytes transferred, total FLOPs or elapsed time.

Reuse the same dense prefix across arms. Every compact mask has a
masked-dense replay; require numerical and top-1 parity. Qualify each
live execution before its repeated timings (variable counts can require
new kernel compilation during qualification). Reject a timed run if
its count history differs from the qualified run. Keep incomplete arms
visible as failures; do not infer a survivor-only frontier. The expected-
only versus static control tests matching masks and answer predictions
and checks both NLLs to 1e-4. Report actual wall and event time, including
online host synchronization. Calibration setup, kernel compilation and
dense prefix preparation are outside that warmed final-token timing.

CPU contracts cover absolute offset recovery, explicit versus compact
quadratic prefix costs, exhaustive small integer allocations, exact
online budget expenditure, tied-model calibration and variable-count
mask replay. Actual GPU compilation/throughput and task-quality effects
are still unmeasured. Singleton and pair labels do not certify
large-dose removal or quality noninferiority; frozen future curves
ignore changes to future states and cross-visit interactions. This is
an exposed final-token development experiment, not a scientific
confirmation or a global-optimality claim about the full model.


## N. History-conditioned global allocation (implemented, GPU unqualified)

    python -m mechinterp.bpd.experiments.dg_sass01.history_budget \
      --checkpoint /local/native/model.safetensors --sha256 <checkpoint-sha> \
      --calibration /local/calibration.jsonl --calibration-sha <calibration-sha> \
      --development /local/development.jsonl --development-sha <development-sha> \
      --tokenizer-sha <tokenizer-sha> --fractions .5 .75 .875 \
      --count-step 4 --min-fraction .25 --cross-pairs 2 --cross-dose 1 \
      --policy-out runs/dg_sass01/n_policy.safetensors \
      --out runs/dg_sass01/n_history_budget.json

Use the same disjoint verified task manifest contract and D/G/H GPU
qualification as L/M. Only final-token choice is evaluated. No held-out
confirmation data, factor decomposition, or sparse multi-token generation.
Refit absolute singleton offsets, additive and within-visit quadratic
costs (M), and directed residualized cross-visit terms (L) on the same
calibration roots. Audit all logical visit unions and all ten repeated
block edges. The absolute offsets cancel in the equal-dose state-shift
subtraction used for L's residualized fit. Freeze the complete policy,
cost curves, count lattice and expected moments before reading development.

For an earlier committed drop set A at visit u, the later visit v's
per-group removal cost is shifted by

    h_g = (sum_{a in A} psi_a)^T M_(u,v) psi_g
          + gamma_(u,v) 1[g in A].

The history-online arm applies this correction both to the live cost
curve used for count allocation and to the within-visit mask optimizer.
History-uniform and history-static retain the original fixed count
schedules and change only mask selection. All use the same absolute
anchor, nested-curve approximation and bounded Stage K mask refinement
as M. History resets on the first visit of each final-token decision.

For forecast allocation, precompute calibration-family-weighted moments
at every retained count k of each future repeated visit. These are
E[sum_{g in D(k)} psi_g] and E[1[g in D(k)]], for the uncorrected
additive-ranked nested drop sets D(k). Given an earlier actual history,
the expected correction to a future curve is

    Delta C_v(k) = (sum_{a in A} psi_a)^T M_(u,v) E[sum_{g in D(k)} psi_g]
                   + gamma_(u,v) sum_{g in A} Pr[g in D(k)].

Recompute the Bellman suffix over the affected future visits, starting
from the original frozen future value after the last pending edge.
Only histories committed strictly before the current visit can enter
that forecast. In particular it does not evaluate hypothetical current
or future masks, use future live activations, or model changes to
future mask ordering. The Bellman minimum is exact for the modified
separable expected curves and count lattice; the history-conditioned
expectations and the full-network objective remain approximations.
This is a receding-horizon heuristic, not a joint trajectory optimizer.

Vectorized torch transitions precompute allowed-count indices and
feasibility on the GPU. The forecast includes the memory and
latency of these tables and Bellman updates; report transition and
moment storage separately from packed weights. Count readback to the
host for the variable-sized compact kernel launch remains inside
timed execution. Forecast overhead may dominate any savings. No
CUDA Graph capture or speedup claim.

Compare six M reference policies (uniform random/loss/quadratic,
static quadratic, online expected quadratic and online quadratic)
with eight history arms (uniform, static, online, online zero,
forecast, forecast zero, forecast wrong history, forecast family
sign sham). All history arms use the same fitted additive/within
models, with the same retention dose and lattice. Default 14 partial
policies times three fractions, plus four full-budget controls: 46
jobs. The online-zero arm and forecast-zero arm must reproduce the
M online quadratic masks, answer predictions and NLL on every root.
Expected-only online must reproduce static quadratic. All three
control comparisons gate the frontier. The zero forecast still
executes history and the affected Bellman updates; the wrong-history
arm uses shifted earlier IDs as in L. Report matched allocation and
history contrasts, actual per-visit counts, complete same-mask replay,
timed count parity and exact total active FFN weight-element work.
Require every planned arm/root before reporting the descriptive
frontier; keep failures and individual receipts.

CPU fixtures compare expected moments with direct averaged group
corrections, the modified Bellman suffix with exhaustive enumeration,
zero-history values with the original future table, and compact
variable-count live routing with frozen-mask replay on a tiny tied
model. The local real-checkpoint campaign, independent GPU timing
sessions, and scientific noninferiority evaluation remain pending.
Forecast terms extrapolate from isolated single/small group
interventions to jointly pruned trajectories, so a lower predicted
cost does not establish preserved task quality. No confirmation
authorization is included.


## Local C–N qualification handoff

Stages M and N passed the CPU contract and source regression workflows at
commits `9848d3c5` and `94e3e4ec`, respectively. This is not GPU evidence.
The authoring environment has no accessible CUDA device or native checkpoint.

From a clean checkout of this branch in Linux/WSL, with the existing
SM120-compatible Python/CUDA/Triton environment, select a local native
Aleph checkpoint and its independently verified SHA-256. Obtain the GPU
lease separately. The runner neither downloads weights nor acquires or
releases leases. Preview the commands without touching GPU or files:

    python -m mechinterp.bpd.experiments.dg_sass01.qualify \
      --checkpoint "$CHECKPOINT" --sha256 "$SHA256" \
      --session-dir runs/dg_sass01/qualification_01 --through H --graph --plan-only

Execute only once the operator has exclusive GPU access:

    python -m mechinterp.bpd.experiments.dg_sass01.qualify \
      --checkpoint "$CHECKPOINT" --sha256 "$SHA256" \
      --session-dir runs/dg_sass01/qualification_01 \
      --lease-id "$LEASE_ID" --through H --graph

The initial smoke fixes the C kernel to four output rows, 256-byte tile,
four warps, plus the dense and materialized controls. It covers all
registered projection keys. Defaults are context 128, two decode steps,
one seed, and 75% retention. This is deliberately a bounded smoke, not a
kernel sweep or scientific trial. Omit `--graph` only for eager-only
qualification; add `--compare-original` to include D's original-weight
comparison. Each stage is a fresh child process with a default 3600-second
timeout; the complete chain may take substantially longer. Keep the
session directory outside the tracked experiment source directory.
The final `qualification.json`, per-stage logs, receipts, and gate
records include failures and hashes. A failed or missing required
receipt blocks all later stages. A local advisory lock prevents two
instances of this wrapper on one host; it is not a GPU lease.

For I–N, supply two distinct, independently verified local manifest
files with the correct tokenizer identity. An explicitly **exposed
procedural smoke fixture** is available when independent data are not
yet ready:

    python -m mechinterp.bpd.experiments.dg_sass01.smoke_tasks \
      --tokenizer "$TOKENIZER" --tokenizer-sha "$TOKENIZER_SHA" \
      --out-dir runs/dg_sass01/smoke_manifests

This requires an existing local `tokenizers` installation and the exact
49152-vocabulary native tokenizer JSON. The sixteen manually specified
templates have mechanically checked answers, eight calibration and
eight development roots. Every choice continuation must encode as one
distinct token without changing the prefix. The builder emits both JSONL
manifests and their SHA-256 values in `manifest_receipt.json`. These
templates are not independent scientific evidence.

Using verified manifest paths and the printed hashes, run the full
chain in a **different, new** session directory:

    python -m mechinterp.bpd.experiments.dg_sass01.qualify \
      --checkpoint "$CHECKPOINT" --sha256 "$SHA256" \
      --session-dir runs/dg_sass01/qualification_02 \
      --lease-id "$LEASE_ID" --through N --graph \
      --calibration "$CAL" --calibration-sha "$CAL_SHA" \
      --development "$DEV" --development-sha "$DEV_SHA" \
      --tokenizer-sha "$TOKENIZER_SHA"

The minimal routing campaign uses one retention fraction, eight roots
per split by default, one pair per visit, one cross pair, and omits
optional development pair diagnostics. Every required arm and every
manifest root must still be present, with required zero/allocation
controls passing and policy hashes matching. I–N refit on the same
calibration input and reuse the same exposed development roots, so
stage-to-stage outcomes are not independent confirmations.
Actual per-stage and independent-session effect measurements, sham
variance, and the EvalMath preflight remain prerequisites for any
scientific noninferiority or speedup claim. No confirmation is authorized.
