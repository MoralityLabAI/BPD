# LeanDojo-v2 integration plan

Status: source-reviewed design, **adapter not implemented or executed**. No model
was downloaded, no external inference was called, and no LeanDojo training or
Pantograph session was run for this review.

## Role and source pin

The [user-supplied LeanDojo page](https://leandojo.org/leandojo.html) directs new
work to LeanDojo-v2 and marks the original library deprecated. LeanDojo trains
proof-producing policies and searches for proofs. In LVMI it would propose
proofs for fixed statements about the transformer being trained.

Inspected upstream `main` on 9 December 2026:

`lean-dojo/LeanDojo-v2@f3b01b180e7429ed5389c2409ed14ce9ede93987`

The [pinned source](https://github.com/lean-dojo/LeanDojo-v2/tree/f3b01b180e7429ed5389c2409ed14ce9ede93987)
declares package version 1.0.9 and Python >=3.11. A future adapter must also pin
PyPantograph and record compatibility with the LVMI Lean toolchain. Upstream's
installation example uses a Git dependency for Pantograph; this review has not
established a working toolchain combination.

## Interfaces checked in source

| Pinned file | Observed API and integration consequence |
| --- | --- |
| [base_prover.py](https://github.com/lean-dojo/LeanDojo-v2/blob/f3b01b180e7429ed5389c2409ed14ce9ede93987/lean_dojo_v2/prover/base_prover.py) | `BaseProver.search(server, goal=None, theorem=None, verbose=False)` returns `(SearchResult, used_tactics)`. It calls Pantograph `goal_start` and `goal_tactic`. The implementation fixes `max_steps=100` and `max_trials_per_goal=5`; LVMI needs an explicit outer wall-time budget. |
| [hf_prover.py](https://github.com/lean-dojo/LeanDojo-v2/blob/f3b01b180e7429ed5389c2409ed14ce9ede93987/lean_dojo_v2/prover/hf_prover.py) | `HFProver(ckpt_path, use_lora=False, device="auto")` loads a tokenizer and model. Its `next_tactic` returns `None` when `self.theorem` is absent, so the README's raw-goal search example needs an adapter or correction. |
| [base_agent.py](https://github.com/lean-dojo/LeanDojo-v2/blob/f3b01b180e7429ed5389c2409ed14ce9ede93987/lean_dojo_v2/agent/base_agent.py) | Provides `setup_local_repository`, `setup_github_repository` and `prove`. Whole-proof mode prints generated text and returns; it does not independently certify that text. The factory must own the final check. |
| [external_prover.py](https://github.com/lean-dojo/LeanDojo-v2/blob/f3b01b180e7429ed5389c2409ed14ce9ede93987/lean_dojo_v2/prover/external_prover.py) | Defaults to a Hugging Face hosted DeepSeek prover. This path is outside the current run. |

These are source observations. Installation and executable API compatibility
remain untested.

## Proof jobs with fixed meanings

The first adapter should subclass `BaseProver` with an explicit tactic-provider
interface, then use `search(server, goal=frozen_goal)`. This permits a local
scripted provider for integration tests before any model is involved. It also
avoids the `HFProver` raw-goal guard described above.

Each job records the model JSON SHA-256, semantics-source hash, domain and
intervention definitions, statement text and elaborated type, permitted imports,
toolchain pins, allowed axioms and search budget. The search worker receives a
scratch copy and can submit a proof body. The checker reconstructs the enclosing
declaration from the frozen specification. Target declarations must be absent
from the search imports, so a placeholder theorem cannot supply its own proof.

Pantograph success becomes a candidate receipt. A fresh process compiles the
reconstructed declaration against the frozen imports, checks the expected type
and audits its axioms. The accepted dependency graph excludes `sorryAx` and
unapproved axioms. Search tactics may target different goals, and upstream's
returned tactic list drops goal-site metadata; proof reconstruction therefore
requires fresh replay rather than blind string concatenation.

## Outcomes and feedback

| Outcome | Required evidence | Factory action |
| --- | --- | --- |
| `CERTIFIED` | Fresh Lean check of the fixed statement, with matching artifact hashes and permitted axioms | Record the exact certified scope. |
| `COUNTEREXAMPLE` | A concrete input or intervention whose violation replays in the specified evaluator | Add the witness to the development curriculum under its declared exposure policy. |
| `PROOF_SEARCH_INCOMPLETE` | Search exhaustion, timeout or rejected candidate without a checked witness | Retain the checkpoint as unresolved; change the proof strategy or budget. |
| `UNSUPPORTED_NUMERIC_SEMANTICS` | An operator or numeric backend lacks the required formal interpretation | Route to semantics implementation; withhold a certificate. |

Invalid hashes, incompatible versions and malformed jobs receive separate
infrastructure errors. Search failure supplies no evidence that the mechanism
is false. Empirical BF16 parity cannot close an integer-to-BF16 theorem.

LVMI01's finite evaluator already permits direct kernel checking. LeanDojo's
useful next target is a reusable proof about a larger circuit or an inductive
loop invariant. That stage needs domain closure under both the learned
transition and the admitted interventions. Training the proof policy can then
use accepted proofs and failed searches, while the transformer-training
curriculum consumes checked semantic witnesses. Keep those datasets distinct
and record every selection exposure.
