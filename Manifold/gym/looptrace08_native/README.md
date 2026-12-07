# LT-08: native weight-to-manifold transport gym (Terra)

Start from the complete LT-07 branch, especially LT07M–R. No automatic
checkpoint downloads. Read BPD AGENTS.md and the pinned EvalMath skill at
https://github.com/MoralityLabAI/EvalMath/tree/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power.
All work is benign Sudoku and defensive interpretability. Never train a
harmful/evasive model organism or optimize against monitoring controls.

## Why
LT-07J/K found a reproducible descriptive visible-energy shift (16/16
exposed roots) and zero correct-cell changes. LT-07P/Q failed at full-vector
native transfer from edit identity or clean logits. LT-07R's known rank-two
local factorization had skill .9999999986 while clean PCA rank two had .3463.
The archived native local inputs and terminal responses are on different
rosters. LT-08 records them jointly on the same root and follows the pulse
through the actual coupled TRM recurrence.

## Stage A (instrument, not a benchmark)
Use the cached SHA-pinned checkpoint and the archived fitted adapter and
four stored right-Gram controls. FP32, math SDPA, layers.0.o_proj. Run visits
6,13,20 on the exposed roots 761202,761205 (six separate root/visit
processes). The runner caches the clean prefix only. It checks exact
clean trajectory and zero full-head parity, actual signed delivery and
common-input requested/actual per-token dose. Retain complete raw paired
local writes and all subsequent H/L displacements. Check output/head
rowspace and state radius; log prefix and board distinctions. The L
projection is descriptive, not an L-state readout. If FP32 delivery or
resource gates fail, fix the instrument and retain failures before Stage B.

Run from BPD repository root; replace CHECKPOINT and OUT with local paths.
Use the existing supervise module, inspect resource JSON (supervisor may
return zero even when its child fails), no single process longer than
25 seconds. Six arms may be run sequentially. Example:

    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/761202-v13.resource.json python -m Manifold.gym.looptrace08_native.transport --checkpoint CHECKPOINT --seed 761202 --visit 13 --out OUT/761202-v13

## Stage B (locked development only)
Only after Stage A passes, generate the eight registered 27-clue roots
with one generation attempt per seed. Screen against exposed J/K/L and
one another under the repository's full Sudoku isomorphism test. Audit
available permitted training/exclusion hashes; do not access sealed roots.
Document any unverified overlap. Commit the roster and its SHA before
running a model on it. Never replace failures or select boards by model
performance. Fixed visit 13; final ACT correct-blank fraction of fit
minus mean of the four controls is the sole primary. Correct-cell
recovery/corruption and NLL are secondary. Preserve every planned root.

    python -m Manifold.gym.looptrace08_native.roster --out OUT/roster.json
    # Commit roster before execution. For each registered seed:
    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/dev/78001.resource.json python -m Manifold.gym.looptrace08_native.transport --checkpoint CHECKPOINT --seed 78001 --roster OUT/roster.json --visit 13 --out OUT/dev/78001
    python -m Manifold.gym.looptrace08_native.reduce --runs OUT/dev --roster OUT/roster.json --out OUT/analysis

Run the pinned EvalMath preflight script with --pilot OUT/analysis/preflight-input.json
--strict --out OUT/analysis/preflight.json. Retain exit code 2 and reasons.
No independent tail calibration from 8 roots; all roots share checkpoint
and adapter; independence and heldout_sealed remain false. 256 hypothetical
units is planner input, not a release plan. No confirmation authorization.
Use complete development outcomes; never impute a failed gate or generate
more roots just to obtain READY.

## Stage C (Terra's main scientific work)
Only after instrument and development receipts, inspect existing
LoopScope/GG-BPD factor artifacts. Establish checkpoint, site, tensor shape,
state role, numerical dtype, frame/gauge and source hash compatibility.
Use existing trained factors only if compatible; otherwise report blocked.
Do not substitute an ad hoc PCA for a trained BPD manifold. Fit any proxy
conditional subspace on development training roots only, label it a proxy.
Measure per-visit exact local write, state radius and centered digit-head
visible component, conditional refill, residual, and alignment to
admitted BPD factors. Use LT-07M/N for JVP/FD checks on at least one early,
middle and late visit, with resolved signals and preserved failures.
Evaluate full-vector forecast conditioned on clean local inputs and
coupled states, root-held-out and same information budget. Baselines:
known local linear map plus simple transport, clean PCA, phase template,
norm-only, shuffled-root or matched random frames. Test edit-aware
geometry beyond these baselines. No edited-state input to forecasts.

If native geometry delivery and effect resolution justify a further
development experiment, register one separate proposal before doing any
fit or causal repair. TinyLoRA 4/13 coordinates and rank-one/direct benign
weight writes can be compared with matched dose and identical compute.
Repair tests must account for actual recovered and corrupted cells,
state radius, full-head parity where required, and natural donor controls.
Do not increase dose to force effects or use unsafe objectives. No broad
training, no new confirmation until explicit authorization and a valid
EvalMath plan. Report negative results.

## Delivery
CPU only initially. 25-second/6-GiB sampled RSS limits per root/visit,
no API usage. Save all errors, stdout, resource files, source/registration/
checkpoint/adapter hashes and raw arrays; do not commit large checkpoint
weights or overwrite historical receipts. Export a compact indexed dataset
with raw artifact URIs/hashes, state role/visit, physical delta and exact
verification labels. Clearly distinguish architecture fixture, observational
geometry, development effects, and any blocked stages. Push implementation,
receipts, a short results memo and immutable bundle URI to a separate Terra
research branch and draft PR. No promises of future completion; return
actual partial results if blocked.
