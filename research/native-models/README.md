# Native BPD evidence: transfer, stopping, and adaptation

These are aggregate notes on three open drafts. Their source trees are pinned, not copied: original files mix research with machine-local paths. This note adds no raw traces, weights, host paths or protected material.

| Study | What to reuse | What it does not show |
| --- | --- | --- |
| [Basil Gauntlet #348](https://github.com/MoralityLabAI/BPD/tree/204becdae15a1ba20d9c3bf79e7c23fec06975b2/research/bpd_foundations/basil_gauntlet_01) | Keep prefix-KV-only, full-donor, and within-core writes as separate arms. On four clean direct-arithmetic pairs, prefix KV alone recovered the donor on all four while single-pass core writes under recipient KV recovered none. | The donor bundle may carry information the local write lacks. The tiny stratum and architecture-specific reset do not establish global state transport. The reported adaptive stopping savings are development observations. |
| [Basil–Theta #374](https://github.com/MoralityLabAI/BPD/tree/a946d0e7ec8633367f736f04d403f04e8740eb7f/research/bpd_foundations/basil_theta01) | Preserve frozen base, random Theta sham, and direct AdamW as distinct controls. Pooled target scores: 32.3%, 36.5%, 64.6%, 69.8% for base, sham, direct and Theta. | The gap over direct AdamW is 5.2 pp on the pooled target; not the 37.5 pp gain over base. Direct won one reported target slice, proof-step stayed at zero, and one cross-gate score regressed against base. |
| [Voltron–DataGoblin #290](https://github.com/MoralityLabAI/BPD/tree/cfa4a1a09e94483e7165d0705bfb765062f5b7b8/mechinterp/bpd/experiments/voltron_pto_native) | Keep shuffled-source translation and optimizer-displacement protection as separate controls. Shuffled-source matched the best translator at 2/20 repairs. | The translator result did not isolate source-specific causal transfer. Lower protective KL in the optimization stage is a separate endpoint. |

For follow-up, freeze eligible cases before comparing arms; use fresh roots, compare at matched actual displacement, and score clean-case corruption along with recovery. No confirmation claims or archive closure for these three PRs.
