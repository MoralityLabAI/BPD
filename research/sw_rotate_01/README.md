# SW-ROTATE-01 | exact finite coordination development pilot

**Verdict: REDESIGN_OR_PILOT_ONLY.** This is an original finite-game adaptation of [ROTATE v5](https://arxiv.org/abs/2505.23686v5), not a replication or a native transformer experiment. Protocol registered before the development run at 96517ece2ebcdecee7efaec9653d30be69723fef. Read REGISTRATION.md for the frozen arms, dose, splits and decision rule.

## Outcomes

| Arm | Correct / 1536 held-out actions | Reward | Sabotage-style selections / 144 | Minimum competence |
|---|---:|---:|---:|---:|
| A random competent | 1234 | 80.3385% | 0 | 1 |
| B fixed diverse | 1536 | 100% | 0 | 1 |
| C initial trajectory regret | 1115 | 72.5911% | 136 | 0 |
| D initial-state competence gate | 1115 | 72.5911% | 136 | 0 |
| E soft ROTATE-inspired | 1536 | 100% | 52 | 0 |
| F hard statewise competence | 1536 | 100% | 0 | 1 |
| F tie-order sham 1 | 1536 | 100% | 0 | 1 |
| F tie-order sham 2 | 1536 | 100% | 0 | 1 |

Primary F−E: 0 pp, 0 wins / 24 ties / 0 losses. Secondary F−A: +19.6615 pp (6/18/0); F−B: 0 (0/24/0); F−C and F−D: +27.4089 pp (13/11/0 each). Counts are paired worlds. No equivalence claim; no confirmatory p-values. The 1,536 scored actions per arm are 384 episodes nested within 24 procedural roots. The two test dialects are held out of training inside each root; they share the procedural rule family and are development-exposed.

The hard gate prevented selecting every deliberately sabotage-capable style in this roster. Selecting a sabotage-capable style does not establish that sabotage fired in every episode. Initial competence is 1 for all candidates, because a clairvoyant best response can avoid errors. The explicit absorbing-style witness gives initial reward 4/4 and remaining reward 0/3 after the first error. All 774,144 dynamic-programming comparisons (repeated states and arms, not independent units) agreed with exhaustive action enumeration. The BR has full future cue knowledge when scoring the curriculum; ego only sees current public cue and reward. Statewise gating is defined on all structurally reachable training-roster states, including counterfactual wrong-action states. It does not certify arbitrary off-roster states or a partially observable belief policy. Gate threshold 0.8 and soft weights 2,2 are design choices, fixed at registration. The score is a normalized finite adaptation of ROTATE and not its original objective implementation.

Training dose: six rounds, 24 feedback actions, six exact 256-hypothesis fits, all 24 candidates scored on four training scenarios each round across all eight arms, identical exploration schedule and hypothesis tie order. Two sham reruns change only candidate tie order. No extra training data for F; its reachability audit does add a constraint to selection, with the same score calculations already performed in every arm. Selector uses model access; ego receives binary reward feedback; treating all zero rewards as mismatch is a deliberately fragile learning heuristic.

## Tests and preflight

Executed in a CPU JavaScript isolate: two complete runs produced byte-identical serialized results; assertions checked the sabotage witness, train/test dialect separation, all reachable DP values against brute force, best-response dominance, 24-action dose, and the hard gate. Node.js standalone replay is supplied but was not separately executed on a second host; no hosted CI has been triggered or verified as part of this pilot. No model weights, GPU, QPU, network training or confirmation runs.

Strict EvalMath preflight executed locally in Python 3.13.5 from the exact upstream script blob 0ff062f76f5534d9f18425f986ae3e750397f50c (SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494). Exit 2, as expected for the gate. Primary mean 0, sigma 0, matched tie-order sham magnitudes 0, population 95/95 sham threshold unavailable (24 roots; at least 59 needed). Scientific minimum +8 pp; planning target +15 pp; measurement resolution 1/64; five registered contrasts. Estimated resolvable effect and 80% power sample size undefined. Independence not externally audited, development readout unsealed, no confirmation root generation authorized. Shams only calibrate tie-order variation and are insufficient as a fully matched causal control. The initial transcribed preflight script differed in formatting; its local blob was corrected and verified against the upstream SHA before rerunning; output unchanged.

## Replay (Node.js and Python standard libraries)

```sh
node run.cjs > replay.json
cmp receipts.json replay.json
python preflight.py --pilot pilot.json --strict --out replay-preflight.json
# expected exit 2; compare after handling exit status
cmp PREFLIGHT.json replay-preflight.json
sha256sum -c SHA256SUMS
```

Source and procedural root seeds are the complete input specification; no external dataset. Receipts preserve every selected candidate, hypothesis before/after fit, actions, rewards, per-episode totals, competence and score, all root-level outcomes and preflight input. File manifest records SHA-256 digests of the archived inputs and outputs. Code assertions are exact finite-domain checks. Learning outcomes are synthetic exploratory evidence.

## Next decision: SW-ROTATE-02

The current parity learner with a fixed diverse population hits a structural ceiling. Register a separate pilot with more expressive, partially observed teammate conventions; learn from a bounded dialogue or demonstration rather than a public dialect index alone. Include a delayed recoverable failure state, hidden partner-specific nuisance variables and unseen convention *structures*, not just dialect IDs. Give each method identical observations and environment interaction budgets. Compare soft penalty sweeps and matched eligible-pool random selection to isolate the hard gate from the regret selector. Record min and lower-tail competence, occupancy-weighted realized sabotage, retained clean competence, held-out return and calibration of approximate belief-state best responses. Freeze a meaningful return contrast and avoid a ceiling using a development-only budget/complexity diagnostic before allocating fresh roots. Only consider a separately authorized confirmation protocol after an independent 95/95 sham calibration (>=59 units for a maximum-based bound) and a measurable pilot contrast above the floor. G adaptive loop depth remains unimplemented; it needs a recurrent learner and matched compute. No existing BPD sealed cohort was accessed.

Potential applications: LudoJinn NPC convention learning, DataGoblin verifiable repair episodes and LoopScope recoverability interventions. This pilot does not establish effects on those models or projects.
