# LENS-CAT local run report

## December 9 completion

Inkling finished at 6:23 p.m. Singapore time on December 9, 2026. All seven saved traces reached native EOS and passed the oracle. The final Boolean affine inverse trace matched all 2,742 saved tokens on replay, then added 1,728 tokens through EOS. Its 4,470-token trace passed the oracle.

| Gym | Reached EOS | Oracle passes | Generated tokens retained |
|---|---:|---:|---:|
| Permutation | 3 | 3 | 1,420 |
| Boolean affine | 2 | 2 | 5,722 |
| Relay Audit | 2 | 2 | 1,271 |
| **Total** | **7** | **7** | **8,413** |

The completed journal contains 25,239 finite BF16 tensors with all three visit captures aligned to every generated token. The final continuation used a 5 GiB PyTorch allocator limit and peaked at 4.28 GiB of sampled reservations. Local verification checked the token prefixes, visit coverage, finite values and oracle answers. The receipt records the pinned execution bundles and SHA-256 hashes of the retained local artifacts. [Final execution receipt](native_stage0_evidence/rtx5080-trace-continuation-20261209T073259Z.json)

To reproduce the continuation, use the pinned runner and local model inputs in the receipt. Supply the frozen plan, capture registration, and a copy of the activation journal at the 2,742-token pause. Register the saved inverse case with `phase2.native_trace_collection register-resume --continue-case CASE_ID --min-free-vram-gib 6 --max-cuda-reserved-mib 5120`. Run `phase2.native_trace_collection run` with that registration under `phase2.trn08_supervisor --timeout 1200 --reserve-vram-mib 768`. Use a fresh attempt directory for the supervisor and worker receipts.

The six-case native competence rerun, frozen lens, gradient utility, retention and weight updates remain pending.

## December 8 pause

The native Inkling run was paused at 11:23 a.m. Taipei time on December 8, 2026, at the user's request. Six of seven saved Inkling traces reached EOS and passed the oracle. The remaining Boolean affine inverse trace has 2,069 tokens saved and is unscored. The supervisor has exited and the journal can resume from the last committed token.

## Inkling-2-Mini on the RTX 5080

This run used the original packed NVFP4/MXFP8 expert checkpoint and the Stage 0 dense staging weights. The restored 19.53 GB shard matched the pinned SHA-256. Replay matched the previously committed token IDs before extending either trace. The December 8 run added 176 forward tokens and 997 inverse tokens. The forward case reached EOS at 1,252 tokens and passed. The inverse case was generating when paused. [Original checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/model-00001-of-00001.safetensors)

| Gym | Traces saved | Reached EOS | Oracle passes | Generated tokens retained |
|---|---:|---:|---:|---:|
| Permutation | 3 | 3 | 3 | 1,420 |
| Boolean affine | 2 | 1 | 1 | 3,321 |
| Relay Audit | 2 | 2 | 2 | 1,271 |
| **Total** | **7** | **6** | **6** | **6,012** |

Of the five cases selected for continuation, four finished and passed. The other two finished traces in the table predate that selection. The seven traces represent three independent roots, one per gym. They are engineering evidence on those roots.

The activation journal contains 18,036 verified BF16 tensors. Every output ordinal has the residual input to physical layer 17 at visits 17, 29, and 41. The first ordinal includes the full prompt. Later ordinals capture the preceding generated token as the model consumes it. The final export was rebuilt from the durable SQLite journal after the pause. The check matched every token ID, decoded text and capture position, verified the BF16 values were finite, and independently rescored every completed answer.

The December 8 supervisor ran for about 2 hours 20 minutes. The largest sampled PyTorch reservation was 4.40 GiB and peak worker RSS was 2.02 GiB. Earlier attempts stopped on a telemetry timeout, progress timeouts or host RAM pressure. The continuation kept the host RAM reserve and ran without a completion-token cap.

## Dory control run

The same two Boolean affine prompts were also run from scratch on Dory 1.0 4B BF16 with two loops and per-loop KV caches. The forward trace passed in 6,624 tokens and the inverse passed in 14,479. Across both traces, 63,309 activation tensors were verified. Dory's visits 17, 29, and 41 capture its first-traversal pre-MLP residual inputs at decoder layers 8, 14, and 20. Inkling's captures are 2,304-wide and Dory's are 2,560-wide, with separate journals and model identities. [Dory checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)

A concurrent verification read held a SQLite lock during the first Dory inverse attempt. The journal preserved 146 tokens. After enabling WAL and restoring the same SHA-256-verified checkpoint, the worker replayed all 146 saved tokens before continuing to EOS.

## Lens training status

| Gate | Evidence at pause |
|---|---|
| Native backward, Stage 0 | Qualified on one engineering prompt. Expert replay matched device-resident full-tape shared-adapter gradients and visit cotangents with zero measured relative L2 error. The finite secant at radius 0.08 passed with 4.6% relative error and rollback verified. |
| Native competence | Pending. The older attempt ended each of six generations at 128 tokens, leaving all six oracle results unresolved. The registered six-case EOS runner is committed at `5f7d4d4`. Its local checks passed and its GPU run is pending. |
| Frozen semantic lenses and gradient utility | Pending. These gates require qualified competence, independent roots, matched controls and finite native update tests. |
| Lens-guided weight updates and retention | Pending. The held-out retention set remains sealed and optimizer updates await qualification. |

The traces show behavior on three engineering roots. The next qualification run uses the registered six engineering cases and scores only responses that reach native EOS. Causal, gradient-utility, and retention results await later gates. The EvalMath preflight for a causal claim requires independent paired effects and matched shams. Those inputs are pending. [Native Stage 0](NATIVE_STAGE0.md) · [LENS Native Gym](LENS_NATIVE_GYM.md)

## Local receipts

Paths below are relative to the chat workspace. The checkpoint itself is at `D:/models/inkling-2-mini/model-00001-of-00001.safetensors`.

| Evidence | Location |
|---|---|
| Inkling full token traces, activations and paused status | `outputs/LENS-CAT-overnight-20261207/` |
| Inkling supervisor log and user-pause receipt | `work/lens-cat-native/runs/overnight-traces-20261206T155727Z/attempt-20261208T010319Z/` |
| Inkling restoration log | `work/lens-cat-native/inkling-download-20261208T005335Z/download.stdout` |
| Dory full token traces and activation journal | `outputs/Dory-Boolean-affine-20261207T115201Z/` |
| Stage 0 GPU qualification | `work/lens-cat-native/runs/device-reference-20261206T130957Z/worker/stage0.json` |
| Earlier native competence attempt | `work/lens-cat-native/runs/semantic-competence-20261206T145803Z/worker/competence.json` |

Inkling shard SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.
December 8 Inkling trace export SHA-256 `fe57a00b6116a4769b2f48428ca9917e921994af891594746a5b56447b186a79`.
Completed Inkling trace export SHA-256 `d8692c7b38a58dc4505bfbcdbcc18543f8cf16897a8c0e6e756c5a092e91f9b0`.
Dory trace export SHA-256 `3fe52a594f2b95ebd070b884c2e4cb719bd8d2ebb13b9bf4d153323aad18f1a9`.
Original code bundles [BPD `e1df5497`](https://github.com/MoralityLabAI/BPD/archive/e1df5497cb27b09ead8ecc4b7f67660b50a02716.zip) and [LoopedTransformers `4b9c9fb2`](https://github.com/MoralityLabAI/LoopedTransformers/archive/4b9c9fb2d794bab095363721c57690a23fab3d10.zip).
