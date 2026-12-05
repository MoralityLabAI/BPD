# BLC-08 cloud evidence

The reports and raw journals cover the exact reference, original smoke,
diagnostic smoke tail, the eight-root sweep, the fresh allocation and
checker panels, the same-prompt repeatability panel, and split-isolated
training and boundary corruption probes.

- [Research report](../RESULTS.md) and [replay instructions](../REPLAY.md)
- [Main sweep report](dev8-report.json) with matched-root denominators and bootstrap intervals
- [Allocation report](size-report.json) and [checker probe report](verifier.json)
- [API audit](api-audit.json), [smoke identity audit](smoke-transport.json) and [exact reference reproduction](reference-reproduction.json)
- [Strict EvalMath status](preflight-status.json), [behavioral report](behavioral-preflight.json) and [native exit log](native-preflight.log)
- [Raw checkpoint archive](receipts.tar.gz) and [SHA-256 checksums](SHA256SUMS.txt)
- [Train-only archive](datagoblin-train.zip), [manifest](datagoblin-manifest.json) and [independent DataGoblin receipt](datagoblin-intake.json)

Provider bodies retain the returned reasoning and message fields. The
training archive preserves structured labels and their source separately
from provider reasoning. Controlled boundary repairs carry both contexts
and are distinct from same-prompt repair records. Historical confirmation
data stayed sealed.
