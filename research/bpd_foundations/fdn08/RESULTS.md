# FDN-08 receipt-only audit and blocker

Status: BLOCKED_RAW_AND_NATIVE_REPLAY. No FDN-08 native scoring, fresh roots, lens fit or numerical preflight. This is a prepared registration plus an audit of public committed receipt metadata, not a new empirical result.

Read AGENTS.md, FDN-06/07 protocols, native source and prior replay audit. Both recorded development runs and same-host replay receipts have identical roots (including weight hashes, metrics and doses), source_sha256, and raw_sha256 maps. All 12 original and 12 replay NPZ hash entries per study agree with the relevant manifest entries. The Windows files themselves are absent from the current Linux environment. Raw bytes, wrong-bit/non-bit counts, equivalence-class disagreement and independent donor continuation fidelity remain unverified here. The earlier source audit reconciled raw logits but did not re-execute states.

| Historical arm | Whole algebra signature | Reset correct | Reset corrupted vs clean |
|---|---:|---:|---:|
| FDN-06 donor_full | 1038/1536 | 21330/21504 | 173 |
| FDN-06 donor_L | 25/1536 | 21444/21504 | 22 |
| FDN-07 full_donor | 1055/1536 | 21381/21504 | 118 |

FDN-06 full swap root counts (seeds 1261101..1261112): 18,16,39,128,128,128,128,44,83,90,108,128. FDN-07 (1261201..1261212): 44,128,110,128,61,113,128,19,0,128,68,128. These are archived algebra-competence counts on selected pairs, not unique donor counts or independent replay fidelity. FDN-06: 498 misses, FDN-07: 481. Both experiments have 128 prefixes/root and 20 continuations/prefix.

FDN-06 used L-distance donor lookup and a capped radius-preserving L edit; FDN-07 used full-state distance lookup. Both full replacements have unmatched physical dose. No H/L localization follows from the counts. FDN-06 strict EvalMath previously exited 2 NO_POSITIVE_PILOT_SIGNAL; FDN-07 exited 2 PILOT_EFFECT_BELOW_FLOOR. Both historical gates stay blocked.

Source locks (Git commit and receipt/manifest blobs):
- FDN-06 a08246431197bb7564ca6ca04f7cd46151b4ef9f: main 8583005ee92e960fad852344188b97f4043651e0, replay fef2cd7b0cbc368db0105a4a7643311121367213, manifest 07e31833718eb13db4c3f608075afb6c5ed2b9e4.
- FDN-07 c46a457a9e8a507617cf217b57dc997593ae9164: main 0ff41dcc9137d08183f992ded6f99052a9be2877, replay 9449e07c26d84a347416e7542be8a57e303ea54e, manifest 4758781498baf0684e5498b00fa0f9db0b01b4ef.

Missing: actual 24+24 original/replay NPZs and local receipt bytes, independently replayable native weights or state tensors for the same roots, and a verified disjoint fresh-root checkpoint/seed roster. The current environment does not mount the Windows D: drive. No request made to rerun the old gyms. No sealed cohort opened. The new code is a saved-logit audit only; the registered native intervention runner must be implemented after the replay gate on the Windows host. See PROTOCOL.md.
