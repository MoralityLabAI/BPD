# FDN-08 Windows handoff

Run from the full BPD checkout on the Windows CPU machine, after reading AGENTS.md and PROTOCOL.md. The protocol and audit are a partial bundle; historical raw files and native checkpoints are not included. First verify local inputs against committed manifests; do not regenerate them because they are absent in Git.

```powershell
python -m unittest research.bpd_foundations.fdn08.test_audit_saved -v
python -m research.bpd_foundations.fdn08.audit_saved --run fdn06 --local-root "D:\Codex\fdn06-20261208" --out "D:\Codex\fdn08-fdn06-audit.json"
python -m research.bpd_foundations.fdn08.audit_saved --run fdn07 --local-root "D:\Codex\fdn07-20261208" --out "D:\Codex\fdn08-fdn07-audit.json"
```

The audit verifies the 12 original and 12 replay NPZs and two receipt files per study against their committed manifests, then independently reconstructs labels and audits all saved logits. It uses archived full-swap predictions as a labeled proxy; a separate native donor continuation replay is mandatory before cuts. Any error halts. Use fresh output paths, retain failure logs. Run no training to fill missing files without approval. If native checkpoints/states or fresh roots are unavailable, push only the audit and blockers. No GPU or protected data. Keep raw artifacts in approved local storage. Commit source, tests, receipts, SHA-256 manifests and report on this research branch and verify remote commit. Use the pinned EvalMath preflight blob only after actual development-root effects exist. Preserve the old failed gates.

Sources: [FDN-06](https://github.com/MoralityLabAI/BPD/tree/a08246431197bb7564ca6ca04f7cd46151b4ef9f/research/bpd_foundations/fdn06), [FDN-07](https://github.com/MoralityLabAI/BPD/tree/c46a457a9e8a507617cf217b57dc997593ae9164/research/bpd_foundations/fdn07), [parent draft PR #313](https://github.com/MoralityLabAI/BPD/pull/313).
