# SW-ROTATE-07 | structured routing and length transfer

**Development verdict: REDESIGN_OR_PILOT_ONLY.** Follow-up to [SW-ROTATE-06](https://github.com/MoralityLabAI/BPD/tree/0a06532b84c8c3a24a2066b4397621ad46d16e7e/research/sw_rotate_06). Registration committed before sampled families at 74ca4c11c999d44148952a7174e6162b55c8de0a. Exact executed runner blob 5d8e67ede3ee606fcdb427bb8ec069fd1e459534.

## Design and evidence class

256 training permutation families (71001..71256), 64 disjoint development (72001..72064), 64 separate calibration (73001..73064), eight reports per family. The generator creates six permutations of eight symbols, a noisy context report channel, two public bit-channel options per symbol, and a deadline/debt eligibility mask. All labels and hidden contexts are averaged exactly under a balanced family prior; no sampled reward noise. Three supervised hops during training. Student edge MLP observes the current eight-way state and one-hot source/destination, scores edges, scatters to destination, and normalizes. Edge ordering, scatter, graph structure, and exact downstream query-value readout are supplied. Correct route labels supervise each trained hop, with auxiliary eligible-score MSE. First context-query information is shared. The task models repair feasibility as a mask, not learned repair behavior. Relative to 06, both the structured representation and task generator changed; this is not a controlled representation-only intervention.

8544 scalar-label and independent hidden-context reward-formula checks passed. All 384 first-three-hop permutation triples are distinct. Exact analytic teacher exceeds the strongest fixed two-bit comparator in every development and calibration family. No protected cohort was accessed.

## Fidelity gate and length transfer

Nine models completed 600 AdamW steps each, 128 histories per batch, 2048 training histories, three paired initialization seeds (711..713), no development tuning. All nine achieved 100% route accuracy at all three supervised depths on train and development, clearing the registered 95% gate. Exact six-hop teacher minus analytic three-hop truncation = 22.20459 pp, clearing the 8 pp headroom gate before learned long-route evaluation.

| Model | Parameters | MLP MAC/hop | Route accuracy at every depth 1..6 | Six-hop expected reward |
|---|---:|---:|---:|---:|
| R tied width48 | 1249 | 9600 | 100% | 76.715469% |
| U untied width48 | 3747 | 9600 | 100% | 76.715469% |
| P untied width16 | 1251 | 3200 | 100% | 76.715469% |

U/P repeat their final trained block beyond hop three; no new layers fitted. Hence all extrapolating architectures use a reused transition at long lengths. U is per-hop arithmetic matched, P approximately parameter matched but lower arithmetic. The MLP MAC count omits softmax, bias, scatter and readout; no measured latency or end-to-end compute claim. All models use the same training dose. Route accuracy is exactly 1 for every model/depth/family in both dev and calibration (128*9*6*8 = 55,296 repeated route observations). Same task reward as exact teacher at each depth.

| Six-hop readout | Mean reward |
|---|---:|
| Rotated R route labels | 51.059341% |
| R truncated after true hop3 | 54.510880% |
| R six passes, identity edges at hops4..6 | 54.510880% |
| Entropy greedy | 55.224609% |
| Strong fixed | 60.205078% |
| R/U/P complete six hops | 76.715469% |
| Exact composition teacher | 76.715469% |

Primary R6−R3trunc +22.20459 pp (64/0/0 win/tie/loss roots). R6−identity6 +22.20459 (64/0/0); R6−fixed +16.51039 (64/0/0); R6−entropy +21.49086 (64/0/0); R6−U6, R6−P6, R3−U3, R3−P3 all exactly zero (0/64/0). All eight registered contrasts retained. Among 64*3*8=1536 R routes scored on the same six-hop task, 216 were correct at truncation, 1320 wrong routes recovered and zero correct routes corrupted at six hops. The primary changes both number of transitions and supplied edge layers; identity-edge six-pass control matches transition count and removes routing information. This is not an information-matched extra-compute-only intervention in a model that already sees the whole graph. It establishes a useful learned graph propagation module within supplied computation structure, not a unique benefit of weight tying. The exact pointer lookup is simpler than any learned module here. The smaller P reaches the same ceiling using one-third the edge arithmetic.

## EvalMath

Exact upstream preflight blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494, ran locally with --strict; exit 2. Primary mean 22.20459 pp; root sigma 7.8694 pp; maximum both development semantic-preserving global-relabeling shams and separate 64 calibration shams is zero. Nominal 95/95 rank64 under independent roots; shared fits and procedural family independence unaudited. Shams are behaviorally inert at this ceiling and cannot calibrate a native causal null. Science floor 8 pp, planning target 15 pp, grid 1/12288, 8 comparisons, 64 hypothetical confirmation units. Normal approximation MDE 11.51761 pp at 64 units, estimated 17 units for 80% power at planning target. This remains conditional planning only. Readout is unsealed, no confirmation generated. No statistical equivalence inference or native transformer/mechinterp claim.

## Reproducibility

Python 3.13.5, torch 2.10.0+cpu, deterministic algorithms, one CPU thread. Full training executed twice and summary.json, pilot.json, rows.json, rows.zlib.b64 were byte-identical, including all nine weight digests. Checkpoint tensors were not separately serialized; deterministic retraining is the replay. All family-level rows retained in compact.csv, a lossless representation: for each of 128 families all nine model depth reward/accuracy pairs equal the teacher numerator and 8/8, all model truncation/identity/rotated pairs coincide, R relabeling shams equal base, recovery equals 8 minus truncation correct and corruption is zero. Compression checked against every original row before encoding. verify.py reconstructed original 204K JSON byte-for-byte (SHA-256 00f380e9d93b5968c5a5a590c58755bb57af6706a76ff8e4e3fb09b317f1a1a2) and independently checked all registered aggregate effects, recovery and sham inputs. Source and receipt blobs verified against local executed artifacts; a one-row CSV transcription mismatch was detected by Git blob comparison and corrected before manifest lock. The complete run retains per-family integer outcomes, not individual action logits or every intermediate activation. No hosted CI or cross-host replay verified.

Replay in bundle directory:

```sh
sha256sum -c SHA256SUMS
python verify.py
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2; then
cmp PREFLIGHT.json replay-preflight.json
python run.py replay
cmp summary.json replay/summary.json
cmp pilot.json replay/pilot.json
cmp decoded_rows.json replay/rows.json
```

## Next decision: SW-ROTATE-08

Break the structural ceiling before studying extra reasoning passes. Freeze a task with ambiguous or branching edges, uncertainty in local transitions, distractor links and a task-relevant choice of which link to query. Give all policies the entire graph and identical public evidence at every pass. Include exact dynamic programming / belief propagation, a simple learned edge model, tied and untied models, a fixed-depth readout and physically matched informative vs target-aligned null interventions. Prospectively require a meaningful residual error below the exact ceiling, a calibrated non-inert sham and high fit fidelity before comparing extra passes. Measure corrected and corrupted decisions and cost per resolved query. Do not infer a need for longer routes alone: the present task is already solved by all three students and exact lookup. Preserve this as a successful structural teacher and a null recurrence-specific pilot.
