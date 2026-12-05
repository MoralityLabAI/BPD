# BLC-09B evidence and replay

The four arm definitions, development generator, scoring, completion settings
and free-model identity come from PR #243, merged as
`6a7eca333f635c79b0f25f74d51c46c2fab9ea38`. The original
`transpose.py`, `test_transpose.py` and `preflight.py` are unchanged.

The hosted scheduler uses the same shuffled roster, request IDs, tasks and
scores. It has one journal writer, at most six in-flight requests and at
most one start per second. Each start, response and score is flushed to disk.
A non-HTTP-200 provider response or other pinned transport stop stops new
dispatch. In-flight calls are drained into the journal. A resume skips
recorded requests and marks an interrupted start with unknown outcome as a
failure. The pinned transport is BLC-08 Git blob
`1d94e6f6bb9db7a02e8771c38188aa69b11e5aab`, with temperature zero and effort
0.1. Each accepted response matches the exact free Inkling model ID.

- [Raw receipts](receipts.tar.gz) include the per-request starts, bodies,
  failures, cap outcomes, exact-reference checkpoints and continuation logs.
- [Machine-readable analysis](analysis.json) reports all score, usage, latency,
  repeatability and root-paired contrasts. [Extension rule](EXTENSION_RULE.txt)
  records the triggers and root subsets.
- [Pinned EvalMath input](behavioral_pilot.json) and [strict verdict](behavioral_preflight.json)
  use EvalMath commit `3c9afc089d4e3ef57b876d19952a270fe44944dc`, blob
  `0ff062f76f5534d9f18425f986ae3e750397f50c`. The indexed-repeat sham is behavioral.
- [Regression log](regression.log) records the four original tests.
- [DataGoblin training ZIP](datagoblin-train.zip), [manifest](datagoblin-manifest.json)
  and [independent intake receipt](datagoblin-intake-receipt.json) contain verified
  train-only targets. These are deterministic solver labels with verified
  intermediate witnesses. The train export requires the Inkling tokenizer
  to count message-content tokens and runs zero model inference calls.
- [Checksums](SHA256SUMS.txt) identify the released artifacts.

Run from the BLC-09 directory with Python 3.11 or later and curl. The live
command requires `TINKER_API_KEY` configured for the free route.

```sh
./run_campaign.sh /path/to/output
```

Replay without API access by unpacking the receipts and passing the hosted
checkpoints listed in the archive to `analyze_hosted.py`. The exact CPU
reference uses the unchanged `transpose.py --roots 64 --depths 4 8 --caps 512 1024`
command with a fresh `--out` directory. The train bundle can be rebuilt with
`export_train.py --out /path/to/new.zip` and `tml-renderers==0.5.0`.
