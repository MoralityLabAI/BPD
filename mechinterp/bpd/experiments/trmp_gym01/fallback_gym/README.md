# TRMP-LDT-FALLBACK-GYM-01

Standalone CPU-only certificate-aware action environment for HybridTRMLDT/GDK integration. Independent C++ local search and native Z3; not native upstream TRMP or BPDTrainer.

Run from this directory (Linux; tested libz3.so.4 version 4.13.3.0, Python 3.13.5):
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 -shared -fPIC native.cpp -l:libz3.so.4 -o native.so
python -m unittest -v test_gym
python gym.py --out gym_receipts.jsonl
```
Five runtime/config/test files have exact Git blob parity with the local executed files. Six unit tests pass; 36 smoke policy episodes on nine formulas agree. Larger UNSAT verdicts are trusted solver outputs, not independently checked proofs. The native C ABI and memory lifetime are verified only on the tested Linux version. Native backend startup metadata is recorded; complete fallback is not preemptible. The optional CPU allowance checks at action admission and is soft. Integration and proof-producing backend remain open.

## Gym contract
Episode.observe exposes public constraints, remaining candidates/flips, current/best unsatisfied counts, improvements, stalls and CPU consumed. Actions: start(noise=.15/.35/.55), advance(candidate,flips), fallback(phase=none/best/shuffled), abstain. Default hard budget 8192 actual flips, four candidate starts, one terminal exact call. SAT assignments independently clause-checked; failed local search can never certify UNSAT. The routing reward is completion minus configurable CPU penalty; SAT certificate export and trusted UNSAT verdicts remain separately typed. Actual action cost and witness evidence are recorded. Observation serialization, external orchestration and shared backend lifetime costs need separate accounting. The CLI uses frozen_policy.json and compares direct, static, same-cap best phase and shuffled phase.

## Empirical decision
14A adaptive stopping 2.5335ms vs native direct 2.8702ms, but static 2.5550ms. 14B static 3.4709ms vs direct 4.5566ms, tree 3.7579ms. 14C native QF_FD selected in eight of nine strata; tuned plain hybrid 3.4731ms vs selected native 4.1361ms (1.191x, 8/8 root wins); tuned phase hint 3.5773ms, same cap without hint 3.5768ms. Static strongest; p95 15.736ms vs native 15.379ms. All 624 unconditioned fresh random formulas consistent across policy runs, 349 SAT and 275 UNSAT. 3972 SAT assignment records independently replayed; 432 extra solver-agreement checks in 14B/C. Full research runners, receipts, per-root tables and reports supplied in chat bundle, SHA256 in receipt_summary.json. No production or confirmatory inference. Reserved 610000..610063 and ARG-03-N untouched.

Use AGENT_PROMPT.md for the local integration and prospective evaluation handoff.
