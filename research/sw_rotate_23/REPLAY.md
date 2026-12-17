# Replay

Node 22+ recommended. Generator and verifier ran in V8 isolate; EvalMath ran locally in Python 3.13.5. No dependencies.

```sh
cd research/sw_rotate_23
node benchmark.cjs audit
node verify.cjs
node benchmark.cjs 2 dev 0 4 > /tmp/sw23_g2.json
cmp /tmp/sw23_g2.json g2_dev_0.json
python preflight.py --pilot pilot.json --strict --report --out /tmp/SW23_PREFLIGHT.json
# expected exit 2
cmp /tmp/SW23_PREFLIGHT.json PREFLIGHT.json
```

Full replay: node benchmark.cjs G cohort start count for G2 dev (0,4),(4,4); G4 dev/cal (0,3),(3,3),(6,3),(9,3); G8 dev (0,4); compare respective shards. Recompute summary and pilot with exported summarize and pilot. Verifier reconstructs acquisition, emission likelihood, action reward, pooled predictive NLL, root score means; not all controller recursions. Full Node replay and hosted CI outstanding.
