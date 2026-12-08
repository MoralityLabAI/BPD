# Replay

Node 22+ recommended; original generator executed using an isolated ECMAScript V8 engine. Python 3.13.5 local gate. No external dependencies.

```sh
cd research/sw_rotate_22
sha256sum -c SHA256SUMS
node verify.cjs
node benchmark.cjs audit
node benchmark.cjs 1 dev 0 4 > /tmp/sw22.json
cmp /tmp/sw22.json g1_dev_0.json
# optional all 48 roots (CPU time depends on host):
node verify.cjs --replay
python preflight.py --pilot pilot.json --strict --report --out /tmp/SW22_PREFLIGHT.json
# expected exit 2; compare separately:
cmp /tmp/SW22_PREFLIGHT.json PREFLIGHT.json
```

Generator supports only the registered development and calibration cohorts; no confirmation path. Standalone Node and independent host replay not yet verified. The receipt includes full paths, traces, per-episode and per-root metrics. Rows columns: expected reward, exact latent-code hit, action, predictive context TV from B, average per-rule marginal TV from B, true-rule marginal mass, ESS, distinct particles. All scores conditional on the corresponding observed tape and true context; B1/B2 are independent count tapes. Source/pilot/preflight SHA-256 verified against local Python run. Full physical-row regeneration is outside the registered marginal-count protocol.
