# KCCL-07: learned neural features for compositional rule acquisition

2026-12-14. Development-only CPU pilot. **PILOT_SIGNAL_ABOVE_FLOOR; SEAL_FRESH_CONFIRMATION, statistical gate BLOCKED.** Positive neural feature transfer; economics and high-fidelity acquisition remain unresolved. The previous KCCL-06 result and all earlier seals are unchanged.

## Design

64 independently seeded synthetic worlds and fitted recurrent trunks. Each left and right entity is a 12-dimensional Gaussian vector with independently rotated observed coordinates. Labels depend on hidden paired-coordinate products, with a four-dimensional rule family expanding to six dimensions, then returning to four. The neural trunk sees observed coordinates and supervised prior labels, without the bilinear feature map or hidden coordinates. The supplied family and controlled data generator remain substantial structural assumptions. Each root uses 512 distinct pretraining pairs, eight scalar prior rules, 256 AdamW updates of 64 pairs. The trunk is a two-step tied GELU residual network, width 48, bottleneck 12, 4,140 parameters, plus the discarded 104-parameter prior head. No canonical TRM or BPD decomposition was fitted. Each phase acquires four new rules, with 256 support examples and 128 held-out queries per rule from disjoint entity pools. Frozen ridge heads are separately fitted for every support budget; there is no shared online update of neural weights across rules.

The registered primary at 16 support labels compares the pretrained trunk with four shams that permute each weight tensor's trained-minus-initial delta, preserving its norm. All use the identical ridge readout. Cold is the intact common initialization. Other controls: full observed-coordinate bilinear ridge, fitted structured bank (prior least squares on observed outer products followed by SVD), nearest-neighbor retrieval, privileged oracle using hidden products. The oracle has privileged features and is a structural ceiling; structured bank knows the bilinear form but not the hidden coordinates.

## Results

Each phase/budget/arm has 32,768 sign queries (256 rules, 64 roots); 768 new rules across the three phases.

| Arm | Initial, 16 | Expanded, 16 | Return, 16 | Initial, 256 | Expanded, 256 | Return, 256 |
|---|---:|---:|---:|---:|---:|---:|
| Warm neural | 69.919% | 61.456% | 71.277% | 82.428% | 73.798% | 82.684% |
| Cold neural | 50.092% | 50.070% | 50.467% | 50.174% | 50.098% | 49.606% |
| Matched sham 0 | 50.272% | 50.403% | 50.369% | 50.723% | 50.507% | 49.988% |
| Raw bilinear | 57.578% | 58.203% | 57.346% | 99.997% | 99.997% | 99.997% |
| Structured bank | 99.976% | 77.042% | 99.994% | 100% | 81.424% | 100% |
| Retrieval | 52.106% | 52.432% | 52.039% | 56.870% | 56.671% | 56.378% |
| Oracle | 100% | 100% | 100% | 100% | 100% | 100% |

Full accuracy and MSE grids and threshold-crossing counts are archived. Initial warm 16-label MSE 1.3040 vs cold 3.6609; at 256 labels warm 0.3171 vs cold 1.0567. Warm sign accuracy still plateaus below exact structured competitors. Every fitted structured bank has rank four. The new two directions are absent from that fixed bank; no claim of adaptive bank discovery in this pilot.

### Primary matched intervention

Warm 22,911/32,768 vs sham0 16,473/32,768 (shams 1–3: 16,420, 16,395, 16,537). Mean paired effect +19.6472 pp, all 64 roots positive. Root SD 6.5881 pp; descriptive bootstrap interval [18.0328,21.2341] pp. Matched sham 95/95 upper tolerance 41/512 = 8.0078125 pp, slightly above the scientific floor 8 pp; one planned comparison, alpha .05, target 20 pp, resolution 1/512. Mean delivered trunk delta norm 6.0860; max sham dose discrepancy 1.675e-8. Cold baseline also shows a meaningful gain (+19.827 pp), reducing concern that the result is merely sham damage. The permutation is a dose-matched weight intervention, not a selective BPD mechanism test. EvalMath strict exit 2 with sole reason heldout_unsealed; no confirmation roots generated or authorized.

### Rank-2 recurrent adapter

Same 32 support labels, 24 Adam steps, 205 trainable parameters including head; warm and cold use the same initialization rule, not matched final dose. One rule per phase per root, 8,192 queries per phase.

| Phase | Warm frozen | Warm adapter | Cold frozen | Cold adapter |
|---|---:|---:|---:|---:|
| Initial | 76.26% | 75.00% | 50.11% | 51.22% |
| Expanded | 65.94% | 64.07% | 48.84% | 49.80% |
| Return | 78.08% | 76.70% | 50.29% | 50.29% |

All three warm adapter settings reduce accuracy and increase MSE relative to their frozen readouts. Preserve this negative result. No online adapter selection, early stopping, or hyperparameter tuning based on queries.

### Acquisition economics

Retrospective first crossing of >=116/128 correct (at least 90%) among budgets 4,8,16,32,64,128,256: warm reaches threshold on 60/768 tasks, cold 0/768, full raw bilinear 768/768, fixed structured bank 550/768 (256 initial, 38 expanded, 256 return). These are censored diagnostic grid crossings, not deployable stopping decisions. Warm pretraining costs 4,096 unique scalar labels and 131,072 repeated scalar label presentations/root, exceeding the 3,072 new-task scalar support labels at the largest grid budget for all 12 tasks. Dense prior-training forward MAC proxy 105,381,888/root, excluding backward, optimizer and all other costs. An economic improvement at the registered fidelity has not been established. Actual FLOPs, throughput and amortized system costs remain unmeasured. The independent unit is the fitted world, not a query or rule.

## Reproduction and verification

Registered source and protocol: 13b641bdad53e0de539371522d00ac24c250f649. Local Python 3.13.5, torch 2.10.0+cpu, single thread, deterministic algorithms. Initial 120-second tool invocation timed out after writing 45 completed roots; remaining 19 were resumed with identical source and seeds. Complete 64-root ledger audit passed. Roots 0 and 63 replayed locally with exact row-level JSON equality including checkpoint digests and scores; remaining roots not independently rerun. PyTorch warned on converting a requires-grad norm tensor to scalar in the dose audit; no gradient was used in that audit and measured discrepancy met tolerance. Pinned EvalMath preflight executed with exit 2. No GPU, 5–20M training, hosted CI, full repository suite or scientific confirmation.

From this directory:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gym.py --start 0 --end 45 --out run.json
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gym.py --start 45 --end 64 --out run_tail.json
    python summarize.py
    python preflight.py --pilot pilot.json --strict --report

The Git branch holds source, protocol, full root-level primary counts, the exact pilot and preflight receipts, all-arm aggregate tables and the immutable SHA-256 manifest of the local complete raw archive. The full 8.2 MB raw JSON payload is supplied as a separate downloadable tar.gz, not committed: direct container GitHub DNS resolution fails and the available connector only accepts inline blob content. This is an explicit partial publication of receipts, not a claim that every raw task receipt is on GitHub. Raw data consist exclusively of generated synthetic research outcomes. Verify the archive against the manifest; regenerate on a compatible CPU environment using the commands above.

## Next decision

Run a new registered neural fidelity and capacity study, rather than a scientific confirmation or expensive scaling campaign yet. Keep exact structured and raw bilinear baselines. Improve representation acquisition until new-rule sign accuracy crosses 90% on a large predeclared fraction of independently generated tasks; evaluate an adaptive bank or explicit residual feature expansion under shift. Measure fixed-label and all-in training cost, include cold end-to-end training rather than only an untrained frozen trunk, and separate revisable shared weights from independent heads. Only after a CPU-qualified fidelity gate consider a distinct 5–20M TRM run with local pinned code and approved compute. A fresh sealed confirmation population requires separate authorization.
