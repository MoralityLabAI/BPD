# TRMP-GYM-02: native handoff for the CPU runner

Implement a new isolated research directory. First inspect upstream TRMP/discopy-next at resolved commit hashes, record source licenses and dependency versions, and pin environment. If upstream reuse is not permitted, implement independently from the paper. Preserve the existing BPD APIs and ARG-03-N seal. Use CPU only; default max three workers, 6 GiB aggregate RSS, record runtime and RSS, stop cleanly at cap.

## Stage 0: fixtures and preregistration
- Replay pilot A/B/C with Node; verify exact receipt parity except explicitly explained numeric differences.
- Implement a PyTorch factor-graph recurrent model with shared trainable message maps, separate answer state, recurrent supervision and optional ACT. Add a local signed Jacobian diagnostic. Verify autograd vs finite differences in float64, directed locality, cancellation, reinforcement, reversal, sign and magnitude controls, and identical forward logits under different gradient windows.
- Register eight dev roots, eight confirmation roots not used in pilot selection, split by topology family, size, seed and canonical graph hash. Freeze model/config/controller before confirmation. Keep all failures and timeouts. Use independent verifiers; no unverified examples promoted.

## Environments and progression
| Family | Training | Held-out stress |
|---|---|---|
| Signed graphs | depth 2–8 | 9–14, mixed signs, loops, dense alternatives |
| XOR-SAT | 8–32 variables | 64–128, parity cycles, contradictions |
| Pointer chasing | 2–8 hops | 12–24 hops, aliasing |
| Overwrite registers | 2–4 slots | 8 slots, delayed query |
| Dyck | depth 2–6 | 8–12, distractors |
| Sudoku | 4×4 then 9×9 | unseen boards, independently checked unique solutions |
| N-Queens | 4–8 | 12–16, symmetry-controlled |
| 3-SAT | small verified CNF | harder/unsat, check SAT assignments or UNSAT certificates |
| Lean dependencies | small proof graphs | fresh dependency shapes, kernel replay |
| Decision/hypergame graphs | finite payoff and belief graphs | changed graph size, exact finite oracle where tractable |

Start signed graphs, XOR, pointer chasing and Dyck. The other families are proposed, not implemented. Use native generated tasks plus provenance-aware adapters to existing BPD/HybridTRMLDT where appropriate.

## Arms
A full horizon reference; B fixed equal budget; C randomized depth distribution with matched budget; D ACT; E exact oracle alignment (development only); F learned alignment-aware controller; G F with actual native BPD components / causal interventions; H matched shuffled component directions; I inexpensive topology/frontier heuristic; J compute-optimized sparse baseline. Include ACT + F if runtime permits. Maintain common forward budget for primary credit comparison. Evaluate ACT separately with equal end-to-end resources. No privileged full gradients for held-out deployable F/G decisions.

Train controller against sign, magnitude, cosine and downstream verified repair from paired short/full gradient development probes. Use a calibrated lower bound on <g_ref,g_candidate> minus smoothness penalty and actual resource cost. Reject unsafe anti-aligned candidates, abstain or expand window when uncertain. Train on cases where local gradient magnitude misleads. Include benefit prediction from BPD component ablations and matched random direction, with all calibration/intervention costs debited.

Use 16k/32k/65k parameter targets, but report measured trainable count; start smallest feasible model. Budget by CPU time and gradient/message operations, include optimizer/controller, preprocessing and probe passes; maintain dense and sparse baselines. Track verifier success, held-out size transfer, wrong-direction rate, cosine, gradient norm, oracle regret, abstention, memory, wall time, and proof/repair accuracy. Record per-root paired differences and intervals; no claims from pooled correlated episodes.

## Decision gates
- Source checks and independent verification must pass before training.
- A preregistered paired effect floor and independent-root power calculation using EvalMath's mechanistic-power skill must be met before confirmatory claims.
- F must beat B, C, I and J under matched end-to-end resources; G must beat F and H to attribute gains to BPD. If not, retain negative result.
- No data export to DataGoblin until source provenance, license, split integrity, verifier receipts and scrub policies are checked. Export only independently verified research trajectories and failure/repair records with explicit scope.
