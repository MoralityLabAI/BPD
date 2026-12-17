# BPD PR cleanup closeout

Snapshot: 2026-12-17. This is a queue disposition, not an empirical or release verdict. Check names are exact-head observations; missing and skipped are not pass. Source archives do not change any historical experiment verdicts. No branch deletion or protected data access.

- [#422](https://github.com/MoralityLabAI/BPD/pull/422) merged after exact-head CPU smoke, ARG-03 development audit and CodeQL passed; [#1](https://github.com/MoralityLabAI/BPD/pull/1) closed as superseded after fixture/test tree verification.
- [#233](https://github.com/MoralityLabAI/BPD/pull/233) preserved via a full source archive. Close the original only after matching every blob on the merged archive.
- [#340](https://github.com/MoralityLabAI/BPD/pull/340) now has a selected LVMI-01 source archive; this does not replace the full artifact chain or claim LVMI-02 results.

## Kept open

| PR | Head | Observed checks | What prevents routine merge or archival close |
| --- | --- | --- | --- |
| [#396](https://github.com/MoralityLabAI/BPD/pull/396) | `17f9854ff204` | none observed | Split the JESTA-11 result, JESTA-12 smoke and external notices; audit compressed artifacts before moving them. |
| [#377](https://github.com/MoralityLabAI/BPD/pull/377) | `58c18cb09fca` | none observed | Explicit stay-draft instruction and sealed confirmation scope. |
| [#376](https://github.com/MoralityLabAI/BPD/pull/376) | `336ca7a239ad` | none observed | Native follow-up; keep the confirmation-related gate and source bundles independent. |
| [#374](https://github.com/MoralityLabAI/BPD/pull/374) | `a946d0e7ec86` | 5 success | Native run with machine-local paths and downstream #376; aggregate already indexed. |
| [#367](https://github.com/MoralityLabAI/BPD/pull/367) | `5df6610dd236` | 2 success | Existing exact archive; keep as entry point for QV-05 while the raw ledger remains detached. |
| [#355](https://github.com/MoralityLabAI/BPD/pull/355) | `090e6e87770f` | 5 success | Mixed synthetic/native history and telemetry; #362 is isolated and already archived. |
| [#354](https://github.com/MoralityLabAI/BPD/pull/354) | `1ae282ce2dff` | 1 success | Confirmation seal; do not promote or copy protected material. |
| [#350](https://github.com/MoralityLabAI/BPD/pull/350) | `1211494b87dc` | 7 success | Native harness campaign coupled to #354 and checkpoint manifests. |
| [#349](https://github.com/MoralityLabAI/BPD/pull/349) | `55903b51b068` | 7 success | Full diff archived but depends on open HybridTRMLDT #67. |
| [#348](https://github.com/MoralityLabAI/BPD/pull/348) | `204becdae15a` | 5 success | Native checkpoint/custody references; aggregate already indexed. |
| [#345](https://github.com/MoralityLabAI/BPD/pull/345) | `c62a4b36b6a7` | 6 success | Preserve the archive-only/no-merge scope and blocked confirmation. |
| [#341](https://github.com/MoralityLabAI/BPD/pull/341) | `c94fea675b89` | 1 failure, 4 success | CodeQL not green; fix the actual gate, not the checker. |
| [#340](https://github.com/MoralityLabAI/BPD/pull/340) | `dcda7afed8d9` | 7 success | Source subset archived; 596-file original retains generated proofs, models, and reproducibility materials. |
| [#339](https://github.com/MoralityLabAI/BPD/pull/339) | `39d23ce29a90` | 5 success, 1 failure | Exact-head source/checkpoint replay failed; keep MoLT‑01 independent of the archived positive development leads. |
| [#331](https://github.com/MoralityLabAI/BPD/pull/331) | `e738b09ec286` | none observed | Binary derivative arrays and stacked #326 provenance; scope before packaging. |
| [#330](https://github.com/MoralityLabAI/BPD/pull/330) | `c2d57509ace0` | none observed | FDN development registration inside a held stack; no confirmation access. |
| [#326](https://github.com/MoralityLabAI/BPD/pull/326) | `95d8654532d7` | none observed | Large cumulative checkpoint/audit branch; split by study and custody. |
| [#325](https://github.com/MoralityLabAI/BPD/pull/325) | `cf0ddd924d51` | none observed | GPU run handoff only; no native qualification implied by CPU smoke. |
| [#321](https://github.com/MoralityLabAI/BPD/pull/321) | `476427024014` | 2 success | Large RLT campaign with executable workflow; isolate code and receipts from runtime artifacts. |
| [#318](https://github.com/MoralityLabAI/BPD/pull/318) | `589077147c91` | none observed | Keep the Dory optimizer comparison separate from the teacher factorial and review the raw bundle. |
| [#313](https://github.com/MoralityLabAI/BPD/pull/313) | `efea371c785c` | 5 success | User's FDN execution handoff explicitly kept this draft unmerged. |
| [#294](https://github.com/MoralityLabAI/BPD/pull/294) | `bd6fd5b05897` | 7 success | Cumulative exploratory Q4 archive; review native traces, data and checkpoint custody. |
| [#290](https://github.com/MoralityLabAI/BPD/pull/290) | `cfa4a1a09e94` | 7 success | Machine-local paths and native requalification; aggregate already indexed. |
| [#278](https://github.com/MoralityLabAI/BPD/pull/278) | `fec14e4562b9` | 5 success | Explicit draft hold pending CIM‑02 instrumentation. |
| [#274](https://github.com/MoralityLabAI/BPD/pull/274) | `e31bee07feac` | 2 skipped, 3 success | Checkpoint unavailable; fixture passes and token-dependent skips are not native qualification. |
| [#270](https://github.com/MoralityLabAI/BPD/pull/270) | `5c3eaa4b11c2` | 3 success | Large cumulative SGD stack; raw artifacts/workflows need scope review. |
| [#265](https://github.com/MoralityLabAI/BPD/pull/265) | `5d985a1a0bc6` | 2 skipped, 8 success | Partial engineering; explicitly not ready for scientific review. |
| [#256](https://github.com/MoralityLabAI/BPD/pull/256) | `a0a2881ee21b` | 12 success | Mixed large archive with local paths, binary activations and fitted checkpoints. |
| [#253](https://github.com/MoralityLabAI/BPD/pull/253) | `18b225b28ee2` | 1 failure, 3 success | CodeQL failure and existing security review; do not duplicate its contents. |
| [#236](https://github.com/MoralityLabAI/BPD/pull/236) | `acf9b162cec1` | 14 success, 2 failure | Source-only native-reader contract failed; do not weaken the gate. |
| [#226](https://github.com/MoralityLabAI/BPD/pull/226) | `6632c86dc1e8` | 7 success | Incomplete replay chain and operator-local checkpoint/paths. |
| [#211](https://github.com/MoralityLabAI/BPD/pull/211) | `de39322f601d` | 18 success, 1 failure | Hosted audit failed; retain negative evidence and inspect the exact gate. |
| [#189](https://github.com/MoralityLabAI/BPD/pull/189) | `3910869c7738` | 1 skipped, 3 success | Conflict plus skipped wide CPU matrix; keep the diagnostic separate from adoption. |
| [#188](https://github.com/MoralityLabAI/BPD/pull/188) | `d83175486d9c` | 1 skipped, 3 success | FUSE package stack; FP16 holds and parity limits remain. |
| [#187](https://github.com/MoralityLabAI/BPD/pull/187) | `7a0872632e34` | 1 skipped, 5 success | FUSE package stack; skipped wide CPU gate and no production admission. |
| [#186](https://github.com/MoralityLabAI/BPD/pull/186) | `f0d042b25306` | 1 skipped, 3 success | Explicit GPU residual-cache hold. |
| [#185](https://github.com/MoralityLabAI/BPD/pull/185) | `a4cc3d861df5` | 1 skipped, 3 success | Explicit PGD cache hold. |
| [#184](https://github.com/MoralityLabAI/BPD/pull/184) | `da81dab14226` | 1 skipped, 3 success | Explicit calibration cache hold. |
| [#181](https://github.com/MoralityLabAI/BPD/pull/181) | `f2fdaab846d5` | 1 neutral, 9 success, 1 failure | Large cumulative diff and failed C/C++ analysis; split source before reevaluation. |
| [#178](https://github.com/MoralityLabAI/BPD/pull/178) | `1ee5a870c25e` | 1 neutral, 1 skipped, 5 success, 1 failure | Explicit hold plus failed C/C++ analysis; no production cache admission. |
| [#176](https://github.com/MoralityLabAI/BPD/pull/176) | `2a8ebb19aaac` | 3 success | Conflicted cumulative curation stack; split the narrow read-only screening primitive. |
| [#156](https://github.com/MoralityLabAI/BPD/pull/156) | `89125dbc47ef` | 4 success | RP04 checkpoint/receipt custody; independent replay does not unlock confirmation. |
| [#155](https://github.com/MoralityLabAI/BPD/pull/155) | `b8a8eb1c88b8` | 4 success | RP03 tracked checkpoints; the indexed summary is not a replacement. |
| [#146](https://github.com/MoralityLabAI/BPD/pull/146) | `7a308f4f06ff` | 8 success | Explicit draft and protected-evaluation boundary. |
| [#123](https://github.com/MoralityLabAI/BPD/pull/123) | `fa3299321935` | 5 success | Exact archive exists; original retained for independent scientific review. |
| [#77](https://github.com/MoralityLabAI/BPD/pull/77) | `956e70da682c` | 5 success, 1 skipped, 2 failure | Protected confirmation with failed and skipped checks; do not open cohorts. |
| [#13](https://github.com/MoralityLabAI/BPD/pull/13) | `93b0d03f3ad7` | 7 success, 1 failure | Development root generation failed; distinguish from the green smoke checks. |
