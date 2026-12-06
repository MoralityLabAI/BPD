# MGO-01 mechinterp gym operation adapter

MGO-01 collates observable Codex operations into a private review corpus. It separates observed tool traffic, report-grounded decisions, and matched historical interventions. The collection has no active training split.

## Reproduce the private intake

Use the existing authenticated Hugging Face login and pass the immutable dataset revision. Store the download and all generated private files outside the repository.

```powershell
hf download <dataset-id> --repo-type dataset --revision <commit> --local-dir <private-download>
python mechinterp/gym_operation_adapter/collate.py --archive <private-download>/events.jsonl.gz --revision <commit> --local local_active <codex>/sessions --local local_archived <codex>/archived_sessions --out <new-private-bundle>
```

The importer accepts native rollout JSONL, zstd-compressed native rollout JSONL and the manifest-backed gzip export. Python 3.12 requires the optional `zstandard` package for zstd inputs. Source event counts and source-line offsets from the gzip envelope are checked against the manifest. The importer skips internal reasoning, structured approval metadata and the running collation session. It pairs calls and results only by explicit call ID. Unpaired calls can be retained privately as attempts and are ineligible for imitation. Unmatched results are counted.

Protected and credential signals quarantine a whole session and any identified mirror. Local paths are screened before reading. These filters are heuristic and can reject entire relevant campaigns, including logs that quote experiment policy. Review private exports in their existing custody. Do not compare against protected payloads or generate a confirmation release.

Canonical session IDs and exact ordered observable digests identify mirrors. The representative is the eligible copy with the most observable events. Campaign aliases group related records before a proposed split is assigned. Shared campaigns merge transitively, and unresolved campaigns stay in the review pool. Split proposals do not activate a split. Historical train-fit evidence cannot populate independent evaluation.

## Review and evidence

```powershell
python -W error::ResourceWarning -m unittest discover -s mechinterp/gym_operation_adapter -p 'test_*.py'
python mechinterp/gym_operation_adapter/review.py --bundle <private-bundle> --trm-curation <pinned-public-export> --reviewed-actions <private-reviewed-action-list>
```

Use a local tokenizer JSON and its revision through `--tokenizer` and `--tokenizer-id` for offline proxy accounting. This estimate excludes template and wrapper overhead.

The action review list records the session and call line, exact operational excerpt, expected result evidence and scope statement. Review checks unchanged call/result pairing, stable source provenance and the expected logged observation. Observed tool receipts establish that the operation and result were logged. Independent replays establish only the separately audited result. Negative outcomes and stopped or failed attempts remain valid evidence for appropriately scoped review.

The TRM curation importer checks the Git blob of its train-only manifest, both SHA-256 file receipts and both decisions in every comparison. Comparisons require identical root, window and checkpoint, distinct action inputs, and consistent positive realized margins. These labels concern utility on the train feedback view.

Use the [aggregate receipt](aggregate_receipt.json) for the recorded source and candidate counts. See [evidence_index.json](evidence_index.json) for repository pins and [reviewed_public_examples.jsonl](reviewed_public_examples.jsonl) for report-authored decision candidates. The initial [review_seed.jsonl](review_seed.jsonl) is retained as preparation material. It is outside this collation's token accounting.

Public BPD artifacts are limited to the implementation, aggregate receipt and examples derived from directly reviewed public sources. Private logs, source-row locators, reviewed actions, curated comparison rows and private manifests remain in the private bundle. DataGoblin policy requires source-rights and provider review, data-steward approval, independent claim-specific verification, evaluation custody and frozen-tokenizer accounting before training. The experiment receipts retain distinctions among fixture checks, engineering feasibility, development pilots and causal evidence.

## Review a remote archive with zero retained trajectories

Use the ordinary intake receipt to account for whole-session quarantine and topic filtering. Approval-review prompts quote other chats and do not establish direct tool execution. Inspect direct call and result records with matching IDs from the pinned gzip. The private recovery review plan records independently checked call and result line numbers, a canonical read-only query or fixture command, and the bounded expected observation.

```powershell
python mechinterp/gym_operation_adapter/recover_remote.py --archive <private-download>/events.jsonl.gz --revision <commit> --sha256 <archive-file-sha256> --review-plan <private-plan.json> --out <new-private-output.jsonl>
```

Recovery leaves source-session quarantine in place. It screens the complete selected call and result, rejects approval transcripts and ambiguous observations, and writes only recognized fixture test counts or GPU telemetry. It never executes recorded commands. The recovery plan, source locators and generated records belong in private storage. Recovered rows have no active training split.

Merge an original private review ZIP and a bounded recovery ZIP with `merge_recovery.py`. The merge checks both ZIP manifests, verifies the projections again against the pinned archive, and compares them with existing local tool pairs. It maintains the original source quarantine and candidate datasets. The updated coverage and admission manifest identify the bounded observations as review material.

```powershell
python mechinterp/gym_operation_adapter/merge_recovery.py --base-bundle <original-private.zip> --recovery-bundle <private-recovery.zip> --archive <pinned-events.jsonl.gz> --out <new-private-review.zip>
```
