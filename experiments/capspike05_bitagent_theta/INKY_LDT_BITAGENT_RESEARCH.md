# Live Hosted Inky Research: Training LDTs to Control BitAgent

- **Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (CAPSPIKE-03 specialist, `$0.000000` spend)
- **BitAgent 51-Case Benchmark:** `48/51` (`94.1%` exact, `94.1%` intent, `10/10` secret refusals)

## Task A: Formal LDT Lattice State (`a_t`), Recurrent Workspace (`h_t`) & Authority Membrane

```json
{
  "lattice_state_a_t": {
    "type": "product_lattice",
    "slots": {
      "intent_class": {
        "domain": ["⊥", "deposit_bitcoin", "starter_strategy", "withdraw_bitcoin", "refuse_secret", "refuse_unsupported", "⊤"],
        "order": "flat: ⊥ < each intent < ⊤; distinct intents incomparable",
        "meet": "equal -> equal; one ⊥ -> other; otherwise ⊤",
        "join": "equal -> equal; one ⊤ -> ⊤; otherwise ⊥"
      },
      "authority_level": {
        "domain": ["candidate_only", "approval_pending", "approval_granted_candidate", "executed_verified", "refused"],
        "order": "candidate_only < approval_pending < approval_granted_candidate < executed_verified; refused incomparable with all except ⊥/⊤",
        "meet": "
```

## Task B: Adversarial LDT-for-BitAgent Curriculum (0 Validated Cases)

```json
[]
```
