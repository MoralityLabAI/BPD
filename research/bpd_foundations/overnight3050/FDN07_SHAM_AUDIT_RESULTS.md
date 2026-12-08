# Native-state replay of FDN-07 matched shams

The separate [sham audit plan](FDN07_SHAM_AUDIT_PLAN.md) was committed as
`79a7929` before replay. The audit regenerated all 12 historical teachers,
matched their weight hashes and symbol mappings, and verified the original
per-root random-generator permutation before generating each of the four
historical random directions. It reconstructed the clean and sham native
states and ran the pinned native continuation code on the original 128
development states and 20 words per root.

All **153,600** clean/sham continuation predictions matched the saved
originals; maximum absolute logit difference was **0.0** in this environment.
The maximum recomputed head, radius or chord error for the four shams was
**3.33786e-6**, below **1e-4**. All **72** historical root-level sham
contrasts were reproduced exactly. The largest absolute sham contrast was
1.5625 percentage points, matching the historical receipt. Across 1,536
prefixes, clean and sham0--sham3 all-six successes were 2, 3, 2, 2 and 1.

The [per-root receipt](receipts/fdn07_sham_audit/report.json) records the
teacher and raw-input hashes, all physical errors, logit differences and sham
contrasts. The CPU supervisor recorded 31.157 seconds including startup,
maximum sampled temperature 76 C, peak process-tree RSS 591,413,248 bytes,
and minimum available RAM 14,030,487,552 bytes. PyTorch was 2.10.0+cu128
with CUDA hidden; the original run used 2.10.0+cpu.

The rotations were independently written relative to the original FDN-07
edit, but the replay used the same native model and continuation code. This
verification does not add independent sham worlds or establish cross-host
reproducibility. The original 12-root sham sample remains too small to
calibrate the registered 95/95 tail, and the +5.9896-point primary result
remains below the +10-point development threshold.
