# BPD-BinaryOPD-06: gradient-informed curriculum

Follow-up to Stage 05. Three composed 5,696-parameter tied-attention checkpoints. Local protocol and source hashes recorded before tournament. New disjoint random worlds train/dev/confirm 256/128/256, plus 96 Boolean clause repair and 96 GF(2) homogeneous parity repair tables. Total 3,136 disjoint (task, raw table) entries across stages. Structured tasks expose precomputed transition masks under the same XOR encoding; this tests composition, not solving raw SAT/nullspace constraints. No sealed data, pretrained LLM, GPU, or API.

## Matched-step tournament

66 fits, 13,200 optimizer steps, 2,640,000 scored positions, 183,000 active labels, excluding audit replays. Each fit uses 200 updates of batch100 with two sampled decisions, depths 2/4/8, AdamW .0003 zero weight decay. Loss divided by 200 candidate positions. Every sparse update selects exactly 1/4/10 labels (0.5/2/5%). Dense uses 200. All selectors see exact gold labels.

Novelty is exact readout CE-gradient residual norm outside the span of the last 16 selected readout gradients. Prior direction is the Stage05 2% frontier attention+MLP delta, globally normalized. Projection score is absolute directional derivative of log gold probability by central difference (epsilon .005). Matched random direction has same per-tensor Frobenius norms. These are proxies, not fitted BPD components. Projection scoring uses additional forward passes.

Mean d16 accuracy (%) on fresh random confirmation:

| Selector | 0.5% | 2% | 5% |
|---|---:|---:|---:|
| Uniform |72.98|71.89|73.50|
| Surprise |60.87|61.38|65.01|
| Frontier (-p log p) |79.52|78.27|79.57|
| Expected target-logit gradient p(1-p) |75.10|77.52|79.77|
| Readout novelty |72.77|67.51|70.17|
| Prior projection |74.02|74.87|74.95|
| Random projection |73.36|71.66|74.02|

Frozen 69.97%; dense 75.68%. At .5%, frontier seed scores 96.24/78.03/64.31; frozen 97.22/68.55/44.14; dense 96.44/70.56/60.06. Frontier .5% uses 200x fewer active labels than dense and exceeds dense mean by 3.84 pp. All positions still require scoring; no compute or statistical-superiority claim. Structured d16 Boolean/nullspace at 5%: frozen 78.17/80.12; uniform 82.42/82.42; frontier 89.50/86.37; expected logit 88.50/86.94; prior projection 79.56/83.98; dense 81.55/81.47. Parity repair walks need not converge; teacher composes the given transition table.

## Joint intervention follow-up

21 checkpoints (six fixed 2% sparse arms and dense, three seeds). Joint attention+MLP reversion against three random per-tensor norm-matched shams; also separately calibrated to match d16 probability RMS on dev (<=20% relative mismatch). 40/63 accepted. Joint / norm-matched random mean d16 accuracy drop (pp): uniform .94/.04, frontier 4.88/.49, expected logit 3.37/-.11, novelty -1.07/-.17, prior projection 2.69/.60, random projection .65/-.05, dense 3.63/-.01. Frontier per seed -0.63/2.54/12.74 pp. Accepted frontier case-sham pairs (5/9) joint 2.68 vs calibrated sham 1.17 pp. Expected-logit (7/9) 1.30 vs 1.78, prior projection (6/9) .95 vs 2.28. Pair-weighted means repeat component cases, and acceptance is selective. No strong localization claim. Joint test source hashed after tournament and before intervention.

## Reproduction

10 audit checks passed: protocol/source hashes, prior checkpoint/split hashes, new split disjointness, full grid, active/scored/step accounting, per-world metric reconstruction, 3 baseline replays, 24 final checkpoint replays, 3 full .5% frontier fit replays, joint sham accounting. Maximum replay discrepancy 0, per-world reconstruction 1.99e-8, directional derivative error 1.10e-4, readout-gradient error 2.39e-7. Prior frontier copy was overwritten by a same-named output after loading the reference direction; original Stage05 checkpoint remained intact. Restored original bytes verified against recorded hashes, moved new weights to final/, audited. Use separate output directory on replay. PyTorch 2.10.0+cpu.

51-file reproduction bundle includes executed source, original/reference weights, 24 final weights, raw receipts, prior seed receipts, manifest. SHA256:
- protocol.md 84c060aa00dc3739c35133f763e22e30ed8a163ec20bc31cea9c8ffc0b9747fc
- run06.py f58423e8ba77869f430ba6ad16ce09065bc62791776e0ee2dd8e279dfa190b4a
- joint06.py e23698f0970abb10dedb4c883d728ef1cad4bf471f717c3c7bc6c552f61e59d5
- audit06.py ae61d98f59f4404b7b921803f3c1a1b0130a4106cd7ea0f6f372d70ea42874b1
- receipt.json f225abaf285a8e2aaf2cfb34a3533ed2329ba0083481b80f8e3bbdfef6bc8454
- BPD-BinaryOPD-06-reproduction.zip 18bb13a9c065f1be02e64ad8a0c5d68252d6f4ca10d92342f5182fd0dfa08a7e

Evidence boundary: three seeds share worlds; descriptive endpoint accuracy, no statistical equivalence or superiority. Full BPD factor fitting, reader/writer attribution, native LLM distillation, raw constraint reasoning and CI verification pending. Next: disjoint checkpoint/task-family validation and prospective powered fitted-component controls with actual compute accounting.
