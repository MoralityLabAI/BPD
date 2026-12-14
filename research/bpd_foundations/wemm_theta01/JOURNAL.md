# Journal

## 2026-12-14 — G0, partial

Located BPD checkout at e738b09ec2862f085e8b0ea93ca10c4df8860cba and read its AGENTS.md. Created an isolated sparse clone and branch research/wemm-theta-01. Inspected prior Theta and native Qwen LAPE work. Resolved upstream source and model revision IDs. Measured initial GPU, WSL and disk availability. Q8 download was deliberately not started because the physical backing volume had less free space than the language file alone. No checkpoint inference, throughput sweep, functional experiment or four-hour compute campaign was run.

At user request, ran `wsl -d Ubuntu-24.04 -u root -- fstrim -v /`; it printed `/: 411.2 GiB (441552433152 bytes) trimmed`. D: remained at 37,153,198,080 free bytes and the sparse VHD allocation remained approximately 663,875,878,912 bytes. Windows DiskPart was attempted from a non-administrator session but produced no verifiable compaction; no success is claimed. The user was given the administrator offline compaction procedure. Recheck actual space and filesystem before proceeding.

## 2026-12-14 — storage follow-up and new stop

User authorized deletion of a local Harrier model after a private upload. Recomputed its local SHA-256, verified it against the remote committed object, then removed only that exact file. D: free space rose to 53,650,239,488 bytes. Resolved official Q8 and mmproj size and SHA-256 from the pinned model metadata; inspected official native and hybrid source paths and existing CUDA tooling. A guarded download was attempted but stopped before creating the destination or starting any transfer because Ubuntu returned EROFS. Kernel logs show an ext4 directory checksum error, aborted journal and read-only remount; Windows D: reports NTFS Scan Needed. An unprivileged online `chkdsk D: /scan` failed with access denied. No filesystem repair or model transfer has been run. Administrator scan result remains pending. The four-hour inference campaign has not started.

## 2026-12-14 — native Windows Q8 smoke

The authorized NTFS spot repair fixed four flagged records and the follow-up scan was clean. Subsequent WeMM work used native Windows and the shared D: cache. Verified the exact official Q8 and projector hashes after resuming the interrupted transfer. Prepared portable CUDA components with published SHA-256 pins, built the official native text runner against the pinned llama.cpp revision with CUDA enabled, and checked the intended SM 12.0 target. The build reused completed objects when its parallelism increased from three to six.

Both uncapped trials reached the host RAM guard before returning embeddings. The 14-slot trial with a process-local 12 GiB working-set cap produced four finite normalized 2,048-dimensional results. Repeated FP32 files were independently hash-verified. The full run took 182.4 s, including initialization. See the report for actual allocations and the metrics receipt for all three outcomes and vector hashes. Checkpoints and raw vectors were kept outside Git.

## 2026-12-14 — Theta and ridge bridge smoke

Verified the official Theta-1B model and LAPE files. Shards 1 and 3 of the earlier Qwen-8B cache failed the locked SHA-256 checks. Downloaded official replacements into a separate campaign cache, linked the remaining exact files, and verified the complete snapshot. The streamed Qwen worker initially failed because the newer Transformers rotary constructor changed. An overlay pinned to the historical 4.57.6 version restored the verified loading path. The first Theta run saved latents and reached a host memory stop. The subsequent null-only run completed reconstruction and upstream-style latent refinement.

Wrote the one-fixture protocol before the comparison. Generated 14 BF16 Qwen embeddings and 13 WeMM embeddings for 12 fit descriptions and the registered fixture prompts. The 12 GiB WeMM working-set cap stopped at low available system RAM after the first description. The 8 GiB retry completed every case. Fitted one centered ridge bridge to the 12 fit descriptions and evaluated the excluded classifier description with native LAPE fixed throughout. Relative logit error was 0.39620 null, 0.41863 native Qwen, 0.40494 mismatched Qwen, 0.64365 direct WeMM, and 0.40489 aligned WeMM. The aligned result was 3.28% better than matched Qwen, below 5%, and still worse than null. This is a single-root engineering result. See the pilot protocol and receipts for limits, exact source pins, runtime telemetry, and artifact hashes.

## 2026-12-14 — NAN-THETA-01 WeMM LAPE replay

Read the referenced run and the adjacent NAN-THETA-02, -03 and -04 reports. Replayed the original eight crossed Theta-200M controls on the same Nanbeige4.3 K-projection window and pinned CPU runtime. Windows CRLF conversion changed one JSON receipt hash on the first invocation. The original LF bytes restored the receipt check and all 40 derivative arrays matched the archived control bit for bit.

Froze the original eight evaluation prompts and sixteen fit prompts selected from eight archived PR #326 fit families. Encoded all 24 with the official WeMM Q8 runner, a 14-slot offload, an 8 GiB working-set cap and an 83°C stop. The runner peaked at 50.5°C. Ridge alignment raised mean native-Qwen input cosine from −0.016 to 0.879 on the registered keys. On the K projection, ridge WeMM yielded direction cosines 0.675 and 0.650 with both stages changed, versus 0.965 and 0.978 for decoder-only substitution. The wrong-key ridge arm scored higher than correct-key ridge on the two sampled directions. All eight new arms passed the registered residual anchor and derivative checks. Raw vectors and derivatives were kept outside Git. No behavioral roots were opened or evaluated.

## 2026-12-14 — feedback on archived recurrent revision models

Registered a three-round posterior-feedback pilot on all four LRM-REV-02 models before embedding the recurrent and wrong-readout metadata. The 8 GiB WeMM attempt reached the memory stop and the 6 GiB retry completed both vectors. Qwen CUDA failed twice inside layer normalization. Two recurrent metadata vectors and an archived parity vector were then generated with the same pinned Qwen checkpoint on CPU. Calibration cosine versus the prior CUDA vector was 0.99973. The source receipt was verified from its canonical Git blob because Windows checked out the summary with CRLF. The full run and independent audit delivered 84 matched weight updates over the four exposed roots. WeMM ended at 0.073461 Brier versus 0.073355 for Qwen. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL`. [Recurrent feedback results](RECURRENT_FEEDBACK_RESULTS.md)

## 2026-12-14 — GSF-10 matched state feedback

Reused the locked four-visit transformer, ridge bridge and CPU Qwen calibration. The official six-GiB WeMM runner finished both metadata vectors on its first GSF attempt. Replayed native full-head and K/V parity, then generated the effect from 48 feedback and 72 fresh development prefixes at a matched state chord and unchanged radius. WeMM, Qwen, wrong-key WeMM and random subspace A recovered the same two borderline cases when applied at visit 3. Neither native Qwen nor WeMM recovered either case when applied at visit 1. The independent audit verified all 1,152 local writes. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL` for the registered WeMM advantage. [GSF-10 results](GSF_FEEDBACK_RESULTS.md)

## 2026-12-14 — GSF-10 shared-component feedback

Froze the same-mask direct gradient as the primary control before execution, reused both official WeMM metadata vectors, and selected shared analytical BPD components from 48 new fit prefixes. Executed the signed coefficients through the pinned BPD implementation and matched state dose at visits 1 and 3. On 72 new development prefixes the late mask with WeMM and the same mask with direct feedback both gave 33/72 correct and no final decision changes at visit 3. The primary gain was +0.000049 and strict EvalMath returned `PILOT_EFFECT_BELOW_FLOOR`. The actual component writes and 24 weight steps passed their independent audits. [Shared-component results](GSF_COMPONENT_RESULTS.md)

## 2026-12-14 — reversible lesions on three GSF-10 checkpoints

Froze fresh in-domain role-specific prefixes and independently trained GSF-10 seeds 431 and 659. Replayed both checkpoint binaries bit for bit. Applied a four-component sign inversion at visit 3 and matched the repair chord to the injury while maintaining the clean radius. The exact inverse restored all 17 broken clean decisions. Native, aligned WeMM and wrong-key Theta agreed on every clean-case repair and corruption. Their seven repairs and two corruptions compared with eight repairs and two corruptions for the direct same-mask gradient. The independent audit verified 2,592 state writes and 54 proposal weight updates. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL`. [Reversible lesion results](GSF_LESION_RESULTS.md)

## 2026-12-14 — paired-head localization on eight blinded damage supports

Trained and independently reproduced all eight fresh GSF-10 checkpoints and their prefix and lesion registries. Compared fit-only native clean/damaged output projections with the task-gradient mask and two within-period clean-head rotations. The intact pair raised average inverse-weight coverage by 22.1 percentage points. It did not improve repair under the same WeMM/Theta task-gradient rule. Both masks recovered 16 lesion errors and the intact-pair arm corrupted three additional clean cases. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL`. [Paired-head results](GSF_LOCALIZATION_RESULTS.md)

## 2026-12-14 — clean-head feedback on a fixed BPD mask

Trained and byte-replayed twelve new GSF-10 checkpoints. Kept the paired mask, dose, initial proposal and metadata vectors fixed. Clean KL with WeMM/Theta recovered 39 errors and corrupted 16 decisions compared with 21 and 31 under task NLL. Direct clean KL recovered 47 with 13 corruptions. Verified the paired and rotated teacher tensors, reproduced the FP64 gradient check after coarse FP32 differences missed the check tolerance, and corrected the recorded objective labels. Strict EvalMath returned `CALIBRATE_SHAMS` with exit 2. [Clean-head results](GSF_CLEAN_FEEDBACK_RESULTS.md)

## 2026-12-14 — pretrained Nanbeige feedback and recurrent boundary

Registered a transfer of the matched clean-vs-task feedback test to the second visit of the locked Nanbeige4.3-3B model. Formed three Theta bases on the first 48 tokens of the last value projection and rechecked both native BF16 visits. All 96 development A/B choices stayed fixed under the lesion and repair arms. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL`. Registered a separate 24-case fit-only calibration at the first recurrent boundary. The first execution stopped during token validation before scoring. Exact contextual response IDs resolved the failure and the resumed visit passed full-head bitwise parity. The largest dose moved one initially correct case to an A/B tie, with the deterministic choice unchanged. The independent audits checked 1,056 final-visit writes and 96 first-boundary writes. [Native transfer and calibration](NAN_NATIVE_FEEDBACK_RESULTS.md)

## 2026-12-14 — answer-sensitive native BPD components

Differentiated through Nanbeige's second visit and selected the fit-only V window at rows 864–895. At the 24% state chord, the unrestricted local gradient broke three clean decisions while the selected BPD span broke none. Replayed all 640 writes. The selected components captured roughly 2.31e-6 of squared local gradient. Prepared new Theta subspaces with all 384 native positions preserved and independently reproduced the tiny BPD overlap for native Qwen, aligned WeMM and wrong-key WeMM. Froze the direct lesion and exact preparation hashes before opening a development roster. [Boundary components and Theta geometry](NAN_BOUNDARY_COMPONENT_RESULTS.md)

## 2026-12-14 — native repair after the frozen direct lesion

Used the locked 24% first-boundary lesion, 48 fresh feedback prompts and 96 fresh development prompts. The native differentiable replay passed after separating the edited first visit from frozen second-visit recomputation. The final run completed nine fit arms and opened development after fitting. The unrestricted direct gradient recovered all ten injured choices with zero corruptions at the matched chord. Masked WeMM–Theta gained one retained decision over the masked direct gradient. The registered sham varied on two prompts, and EvalMath's strict gate remained below the effect floor. [Native repair study](NAN_BOUNDARY_REPAIR_RESULTS.md)
