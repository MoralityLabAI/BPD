# BEHOLDER-RIVER-01 scaling model: 20-50B serialized observation tokens vs independent causal examples

Anchors from roadmap receipts (commit 4da8076d, receipts/data_economics_and_codec_audit.json,
beholder_arch_sizing.json) and PR #461 VERDICT; CPU-only measured numbers cited with provenance.

## 1. Units and the raw-token / causal-example distinction

- Serialized observation evidence tokens T_ser: everything on disk for the corpus (raw BF16
  patches at 512 B/patch, 64 B codec wire at 8x, 24 B/patch columnar metadata with shard-header
  interning, 5% stratified raw audit reserve, coda text). Raw tokens are bytes/patches, NOT
  examples.
- Observer patches P: the compressed state records (256 B raw -> 64 B code).
- Independent causal examples n_causal: transitions counted only over independent roots
  (root_id, seed, task_family, split, independent_unit disjoint); effective_n_rule =
  independent_roots_only. Multiple visits/transitions inside one root are correlated; the
  independence divisor d = roots / (root-transition pairs) must be measured per bank from
  receipt binding fields (child strandA manifest).
- Ratio rho = T_ser_tokens / n_causal (tokens per independent causal example) is the unit that
  converts the task's "20-50B tokens" into training-example counts.

Roadmap anchors (measured): M1 100M patches -> 6.40 GB code (64 B x 8x) + 24 B meta + 5% raw
reserve = 11.36 GB total for 100M patches; raw 512 B SI would be 0.0512 TB. CPU codec rates
measured: PCA encode 459,641 patches/s; BiBAE 137,880 patches/s encode, 252,010 decode; BAE
139,336/100,465; SAE_topk 21,807/22,149 (provenance roadmap codec table). BiBAE encodes all
100M M1 patches in ~0.05 CPU core-hours.

## 2. Ladder extrapolation to 20-50B serialized tokens

Let T_ser = 20e9 .. 50e9 serialized tokens (bytes-equivalent at 1 token ~ 4 bytes text-normalized;
for observation evidence use wire bytes). Using M1 measured density: 100M patches = 11.36 GB
compressed+reserve => 113.6 B per patch all-in. Then:
  P(T_ser) = T_ser_bytes / 113.6 B per patch.
  20e9 tokens x 4 B = 80 GB -> ~0.70e9 patches; at 64 B codec-only 6.4 GB/100M -> 80 GB code
  => 1.25e9 patches (codec-only view). Bounds: [0.7e9, 1.25e9] patches for 20B tokens;
  50e9 tokens -> [1.75e9, 3.125e9] patches. Storage all-in: 20B tok ~ 80 GB -> ladder M4-lo
  20B patches 2.272 TB equivalent factor ~28.4x patches-per-token assumptions must be
  re-measured; present as range not point estimate (negative-finding discipline).
- Independent causal examples: n_causal = P x (transitions per patch) / d. Without receipt
  counts assume per-bank measured d from strandA; placeholder formula
  n_causal = P * f_trans / d with f_trans transitions per patch record and d root-divisor.
- Compute: training observer at 98.67M params M1 = 28.07 H100-h for 100M patches; per-example
  cost c_ex = 28.07 h / (100e6 x f_trans / d). Scale n_causal linearly; report CPU-core-hour
  equivalents using measured CPU rates where H100 anchors unavailable (CPU-only policy).

## 3. Gates before 20-50B commitment (roadmap primary recommendation preserved)

M1 100M patches first ($400-$1,200 grant envelope, 28.1 H100-h core); M3 5B mandatory H2H
before M4; 20-50B only conditional. Anti-Theta gate mandatory at every scale. Negative
findings: 350K toy CPU qualification FAIL_ANTI_THETA_GATE preserved; SAE_topk causal
destruction preserved; pass0_unverified_when_terminal_ok = 0.5450 preserved (never infer
intermediate state from terminal correctness).
