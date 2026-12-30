# BEHOLDER-RIVER-01 strandB3 — compact trajectory embedding: EMBED receipt report

Strand B3 finishes the strandB embed deliverables on branch `research/beholder-river-01-strandB3`
(base commit `49b6bfd15e2154b70ea6a045ccee424a820428a1`, separate worktree; the shared clone stays on
`research/nk-river-01`, untouched). All numbers below come from the existing embed receipt
`receipts/strandB_embed_receipt.json` (schema `beholder_river_01.strandB.embed.v1`, experiment id
`BEHOLDER-RIVER-01-STRANDB-EMBED`, generated `2026-12-30T02:18:06Z`), copied here scrubbed from the previous
strandB run: the two `execution_envelope.input_files[].path` Windows-local absolute paths are replaced with
repo-relative paths, input SHA-256 values and every measurement are byte-identical to the source receipt.
Companion deliverables: `BASELINES.md`, `COMPARE.md`, `NEGATIVES.md`.

Execution envelope (verbatim from the receipt): device `cpu`, `gpu_vram_mib 0.0`,
`torch_cuda_initialized false`, `paid_compute_usd 0.0`, `protected_sealed_reserves_reads 0`,
`total_wall_seconds 8.030668099992909`. CPU-only, existing committed hive shard banks, read-only; no GPU run,
no paid compute, no sealed-reserve reads. CPU results are the baseline throughout (GPU RTX 5080 is allowed for
some other experiments per user, but no GPU numbers are used or needed here).

## 1. Objective and readout contract

Compact trajectory embedding, Theta-representation-layer analog: predict, per visit, the binary transition
class `y* in {RESOLVE, PRESERVE_VALID}` from a fixed readout `[Z(trajectory embedding), visit onehot, visit
delta code] -> per-visit binary P(y* in {RESOLVE, PRESERVE_VALID})`. Positive classes `POS_CLASSES =
{"RESOLVE", "PRESERVE_VALID"}`; other verifier labels (`REINFORCE_WRONG`, `REGRESS`, `UNKNOWN`) count as
negative. `T_VISITS = 6`, state code width `D_STATE = 32`, delta code width `D_DELTA = 8`, visit PCA rank
`K_PCA = 8`, seed `20261230`. Readout is fixed across methods so method differences isolate the
trajectory embedding `Z` (SSE_E2E trains its readout head jointly; `SSE_Z_RIDGE` isolates the encoder `Z`
under the fixed ridge readout).

## 2. Protocol (verbatim receipt fields)

* `protocol.seed = 20261230`, `protocol.n_splits = 4`, `protocol.sse_epochs = 300`, `protocol.k_pca_visit = 8`.
* Cross-validation: 4-fold KFold over independent units (14 units nb43 / 12 units inky), shuffled with
  `random_state = 20261230`; per-fold standardization / PCA / SSE fit strictly on train units, out-of-fold
  predictions on test units; metrics pooled over folds and visits.
* SSE: small shared sequence encoder over `(visit, state code, delta code)` triples (46 inputs -> hidden 32 ->
  zdim 16, mean over visits), Adam lr 1e-3, weight_decay 1e-4, 300 epochs, `torch.manual_seed(20261230)`,
  1 thread; readout head `zdim + 14 -> 16 -> 1`. `sse_params = 2545` (verbatim).
* Ridge readout `LogisticRegression(C=1.0, max_iter=500)` on `[Z, onehot(visit), visit delta code]` for every method except SSE_E2E, whose encoder head is trained end-to-end (SSE_Z_RIDGE is the ridge-readout variant of the same encoder).
* Metrics: AUROC, accuracy at threshold 0.5 (`acc05`), Brier score, per-visit AUROC with n per visit.

## 3. Banks (existing committed hive shards, read-only)

| bank | checkpoint (intern_table) | records | trajectories | independent units | strata (records each) |
|---|---|---|---|---|---|
| `nb43_dev_sample_shard` | Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d, sha256 f7dfdb90353ecc5428df59c29b7948305beb48bad4535ecb0c75724fdd520403, weights_unchanged true | 336 | 56 | 14 | orig/flip/rewrite/flip_rewrite x 84 |
| `inky_dev_sample_shard` | thinkingmachines/inkling-2-mini@af1bc52525befd5f9c1ffbb593944d2d3b7f1ede, sha256 aa82beec9bf697f83f954d9e217d3bf568f008d516f14cff31e9f6c7dbed7e98, weights_unchanged true | 288 | 48 | 12 | orig/flip/rewrite/flip_rewrite x 72 |

Input binding (verbatim `execution_envelope.input_files`, scrubbed paths): nb43 records.jsonl sha256
`9b1448e489548ace0145eb6e5a68b6fd1a8a58377887742167bc48f31a86d693`, inky records.jsonl sha256
`6b24593208386c63eda8b4fb51bf1b1b0a892a73ecb128c525939e493487c383`; both verified: each file is tracked at
`49b6bfd1`, the base-commit worktree is clean, and `sha256sum` of the checked-out `records.jsonl` equals the receipt value. Positive-label rate per visit (recomputed read-only from the
same shards for context): nb43 v0..v5 0.4286/0.4464/0.3750/0.4464/0.4821/0.7143 (overall 0.4821); inky
0.3750/0.3750/0.4167/0.3958/0.3333/0.6458 (overall 0.4236).

## 4. Methods compared (fixed readout, trajectory-embedding variants)

| method | embedding Z | class |
|---|---|---|
| VC_PCA_RIDGE | visit-calibrated: per-visit standardization + per-visit PCA(rank 8) of state codes | baseline |
| BIBAE_BANK | existing BiBAE_Positron 64B codec latents straight from the bank, frozen codec (raw state-code trajectory, 6x32 flattened) | frozen-codec bank baseline |
| SSE_E2E | small shared sequence encoder, end-to-end readout head (encoder + head trained jointly) | learned compact encoder |
| SSE_Z_RIDGE | same SSE encoder Z, ridge readout (readout head discarded) | learned compact encoder |
| CHEAP_SPECTRAL | 15 permutation-invariant stats per trajectory from visit state codes, no test-time logits | anti-Theta control |
| CHEAP_PCA_RIDGE_POOLED | pooled uncalibrated PCA(16)/ridge analog of CTRL_cheap_pca_ridge | anti-Theta control |

Anti-Theta controls get zero test-time logits/margins; the SSE and baseline readouts also receive only the
fixed readout fields (no gt_label, no test-time logits).

## 5. Cross-validation results (out-of-fold, pooled over 4 folds and 6 visits)

nb43_dev_sample_shard (336 records, 56 trajectories):

| method | AUROC | acc05 | Brier |
|---|---|---|---|
| SSE_E2E | 0.7263 | 0.6518 | 0.2340 |
| BIBAE_BANK | 0.6818 | 0.6071 | 0.2573 |
| CHEAP_PCA_RIDGE_POOLED | 0.6809 | 0.6071 | 0.2398 |
| VC_PCA_RIDGE | 0.6719 | 0.6310 | 0.2523 |
| SSE_Z_RIDGE | 0.6643 | 0.6190 | 0.2532 |
| CHEAP_SPECTRAL | 0.6285 | 0.6220 | 0.2440 |

inky_dev_sample_shard (288 records, 48 trajectories):

| method | AUROC | acc05 | Brier |
|---|---|---|---|
| CHEAP_PCA_RIDGE_POOLED | 0.7444 | 0.6910 | 0.2269 |
| BIBAE_BANK | 0.7418 | 0.6701 | 0.2237 |
| SSE_E2E | 0.6561 | 0.6215 | 0.2891 |
| SSE_Z_RIDGE | 0.6544 | 0.6111 | 0.2797 |
| VC_PCA_RIDGE | 0.6273 | 0.6007 | 0.2781 |
| CHEAP_SPECTRAL | 0.4893 | 0.5382 | 0.2701 |

Per-visit AUROC tables are in `BASELINES.md` (baselines) and `COMPARE.md` (all methods side by side).
Full-precision values are in the receipt; tables here are rounded to 4 decimal places.

## 6. Cautionary audits (arXiv:2612.32780 style, verbatim receipt blocks)

Channel-permutation canonicalization (`perm_audit`, fixed permutation seed 261232780, fitted transforms
unchanged): CHEAP_SPECTRAL cosine 0.9999999999999718 / rel_l2 2.07e-16 canonicalized true;
CHEAP_FINGERPRINT_SPECTRAL_GRAM cosine 0.9999999999995001 / rel_l2 1.67e-16 canonicalized true;
SSE cosine 0.9239602897848401 / rel_l2 0.39109174720942974 canonicalized false;
VC_PCA_RIDGE cosine 0.0682744535899558 / rel_l2 1.2212652483951156 canonicalized false;
CHEAP_PCA_RIDGE_POOLED cosine 0.04957168397062789 / rel_l2 1.3212464375722421 canonicalized false;
BIBAE_BANK cosine 0.03020526272081033 / rel_l2 1.3916697479820332 canonicalized false.

Midpoint-interpolation readout barriers (`interp_audit`, nb43, fit on first 10 units, audit on held-out units,
stratum `orig` pairs, capped 24 same / 24 cross, realized n_pairs 3 per cell) and cost audit
(`cost_audit`, 5 reps) and cross-family transfer (`transfer_nb43_to_inky`) are tabulated in `COMPARE.md`;
negative cells are preserved verbatim in `NEGATIVES.md`.

## 7. Replay

Source: `run_strandB_embed.py` in this folder (CPU-only; sets `CUDA_VISIBLE_DEVICES=""`, single BLAS
threads, asserts `not torch.cuda.is_initialized()`; sealed-reserve token block raises before any read).
Command: `python run_strandB_embed.py --out receipts/strandB_embed_receipt.json` from this folder; the script
resolves the two shards repo-relatively and rewrites the receipt with repo-relative input paths
(`_scrub_local_paths`). Two repairs were needed to make the left-behind script replayable end to end: the
receipt writer called `_scrub_local_paths(receipt)` which was undefined (NameError before `json.dump`), and
`REPO_ROOT = Path(__file__).resolve().parents[4]` resolved one directory above the repository root (off-by-one
at this file depth), which broke repo-relative path resolution; both are fixed in this copy, no measurement
code touched. Wall time of the recorded run: 8.03 s CPU. The committed receipt copy is the scrubbed artifact
of the previous strandB run; regenerating reproduces the same protocol but the input-file records may carry
`file`/`rel`/`sha256` keys instead of `path`/`sha256`.
