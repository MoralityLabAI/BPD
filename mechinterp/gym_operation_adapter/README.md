# MGO-01: mechinterp gym operation adapter

Initial collation 2026-12-06. Learn operational decisions from observable Codex action/result trajectories, BPD reports, and verified receipts. Eleven authored seed cards from pinned reports are review-only, not actual logged actions. No real archive content has been ingested and no rows are admitted.

## Remote and local sources

The user identified alephfunk/codex-recent-sessions-20261128 as the other machine's log archive. Hugging Face dataset is an assumption, not a verified repository type. Use the existing authenticated HF CLI locally; never print or copy credentials. Resolve immutable revision, list files and inspect formats before download. Use --repo-type model instead only if verified. Download into a private directory outside Git.

    hf download alephfunk/codex-recent-sessions-20261128 --repo-type dataset --revision <verified-commit> --local-dir <private-dir>

If archive contains compressed files, inspect paths and extract safely in private; this importer handles plain JSONL only. Do not open protected test files. On each machine use explicit Codex session roots (including mirrored or archived roots if applicable). Example PowerShell:

    python mechinterp/gym_operation_adapter/intake.py --machine other --source <private-dir> --out <private-output-other>
    python mechinterp/gym_operation_adapter/intake.py --machine local --source "$HOME/.codex/sessions" --out <private-output-local>
    python mechinterp/gym_operation_adapter/intake.py --machine rtx3050 --source "$HOME/.codex/sessions" --out <private-output-3050>

Use distinct output directories outside Git. The importer is standard-library CPU only, requires no model/API, and writes review candidates only. It recognizes response_item user/assistant messages and paired tool calls/results, excludes reasoning events and analysis-channel messages, and quarantines whole files with visible credential/protected-data signals. Filtering is heuristic and cannot guarantee secret or protected-data removal. Review privately. Do not publish raw logs or quarantine content; public BPD receives only permitted, scrubbed derivatives. Unknown formats are counted, not silently interpreted. Tests: python -m unittest discover -s mechinterp/gym_operation_adapter -p 'test_*.py'.

## Admission
Assign campaign family, independent root, source exposure, model/backend, command, resource budget, and evidence receipt. Preserve failed/aborted tool actions; an exit status does not prove a scientific result. Deduplicate mirrored sessions and related campaign families before splitting. Never open protected cohorts for deduplication, generate confirmation releases, or train on existing protected evaluation material. Keep development receipts separate from train. Require explicit data-steward admission for every derivative. Use actual tool action imitation, source-grounded decision cards, and matched preferences separately. Compare base vs generic agent SFT vs operator SFT under equal budget; score valid action selection, recovery, provenance, memory constraints, appropriate stopping, and claim scope. A model's operator performance is not a mechanistic finding.

## Agent handoff
Fetch this branch. Inspect HF revision and file inventory, privately ingest both sources, report counts by family, machine, event kind and quarantine reason. Cross-check each candidate against Git commits and receipt hashes. Start with Collatz 3050, native TRM, LoopScope, INK-BPD-06, AMM, BLC, LDT and depth steering. Reuse the EvalMath power skill and DataGoblin's existing admission contract. Create a separate private review bundle with a receipt, cross-machine dedupe and family-group split plan. Push only code, scrubbed permitted examples and aggregate counts to BPD. Do not train until review and custody gates pass.
