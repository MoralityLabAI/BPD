# KCCL-01: continuous learning as protected weight writes

2026-12-12. Evidence: exact real-arithmetic finite construction, reproducible synthetic development pilot, blocked mechanistic confirmation. No native model result.

## Construction

For unit key x and other acquired keys spanning S, let p=(I-P_S)x, v=p/(x^T p). Assume x is outside S. Update the learned linear matrix by W'=W+(e_y-Wx)v^T. Then W'x=e_y and for every old key z in S, W'z=Wz. The identities follow from v^T x=1 and v^T z=0. By induction the same identities hold for an arbitrarily long sequence of revisions to a fixed set of independent keys in exact arithmetic. This is a conditional finite-dimensional existence argument. Floating-point stability and saturation when novel keys exceed available rank are separate problems.

The matrices themselves store the current labels; inference uses the key and weights. A separately taught category-to-action permutation is composed with the learned fact matrix; no entity-to-action pair is provided in training. Key addresses and the rule encoding are supplied by the experiment. The rule matrix is set by explicit supervised writes, not learned by gradient descent. It is a small associative-memory system implemented in weights. A claim that parameters can only encode a probability table misses this functional example. Human-like learning, natural-language knowledge and open-ended generalization require further evidence.

## Results

64 synthetic worlds x 10,000 revision events = 640,000 long-stream revisions, in addition to acquisition and the first diagnostic revision. Each world is the independent analysis unit. 76,800 within-world scored observations, 100 snapshots per world of 12 current facts.

| Measure | Result |
|---|---:|
| Initial unseen entity-to-action compositions | 768/768 |
| Protected long-stream active recall | 76,800/76,800 |
| Naive delta long-stream recall | 33,531/76,800 (43.6602%) |
| Protected composed actions | 76,800/76,800 |
| Naive composed actions | 33,531/76,800 |
| Protected first-revision old-fact retention | 704/704 |
| Equal-dose sham 0 old-fact retention | 523/704 (74.2898%) |
| Paired primary root mean gain | 25.7102 percentage points |
| 95/95 worst-sham tolerance floor | 63.6364 percentage points |
| Max delivered Frobenius-dose discrepancy | 1.333e-15 |
| Max sham current-key logit residual | 1.120e-15 |
| Max protected stream logit residual | 1.965e-14 |

Both the protected and naive models receive identical revision labels; the naive stream has unequal update norms and is descriptive. The equal-dose sham intervention matches update norm and response to the revised key; its old-key response varies substantially. A single permutation is bijective, so the composition accuracy is mathematically redundant with fact recall after the rule is installed. An exact dictionary of latest labels also reaches 100% and is a structural ceiling, not a measured memory-efficiency comparison.

The predeclared primary effect is below the calibrated floor; the target of 20 pp is also below that floor. EvalMath v2 verdict TARGET_BELOW_EFFECT_FLOOR; statistical gate BLOCKED, strict exit 2, approximate resolvable effect for 64 roots 69.7075 pp. No new confirmation population has been sealed, and no confirmation is authorized. Preserve all 64 development outcomes. The direction is useful engineering evidence, but it is insufficient for the preregistered mechanistic resolution gate. The algebraic witness is independent of that gate.

## Replay

From this folder, use Node.js and Python 3 (standard library only):

```sh
node gym.js > replay.json
node verify.js
python preflight.py --pilot pilot.json --strict --report --out replay_preflight.json
# exit 2 is the registered blocked planning outcome
```

Source ran in the ChatGPT V8 tool isolate and a second execution of the remote source reproduced the complete JSON receipt exactly. All 78,912 internal assertions passed. A separate root/count and pilot-input audit passed. Preflight was executed in local CPython 3.13.5 using byte-identical upstream source and pilot input (Git blob checks in PROVENANCE.json). Node CLI and repository-wide/hosted CI were not run; direct Git network from the container was unavailable, so commits were made through the GitHub connector. No GPU training, pretrained weights, protected data or confirmation cohorts used. Cross-engine bitwise float equality is unverified; integer metrics and toleranced delivery should be audited if exact JSON replay fails.

## KCCL-02 proposal (unrun)

Move from supplied key geometry to learned encoders and a 5–20M recurrent model. Start with dev-only symbolic worlds where entities have disjoint paraphrase sets, rules can change, and fresh keys eventually exceed latent rank. Compare exact latest-value dictionary, frozen encoder with retrieval, SGD, replay, projected gradient, random matched-dose subspace, and a learned BPD-style basis. Match write budget, update norm where possible, memory bytes (including key/basis cache), experience order and inference compute. Do not use 10,000 repeated states as independent roots. Increase distinct old facts per independent world and average multiple matched sham revisions to improve measurement resolution; prospectively fix the number of shams and revisions and calibrate worst-root variation under the new protocol. Evaluate closed-book recall, novel compositions on rule updates, retention after distractors, and performance on new entities beyond rank. Keep all inference-time stores explicit. For the compactRSI question, separately measure cumulative samples and compute required to acquire each new transferable rule, with a frozen-model retrieval control and a growing-memory control. Stage B is a new development protocol; do not tune confirmation using these exposed worlds.
