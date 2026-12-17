# Pinned FDN-07 preflight replay

The [fixed replay plan](FDN07_PREFLIGHT_REPLAY_PLAN.md) was committed as
`b471e9d` before execution. The 12 root-level primary effects independently
reconstructed from the native-state audit and all 72 root-level sham
contrasts from the sham audit exactly matched the SHA-locked original FDN-07
development pilot. The original pilot metadata and comparison family were
retained unchanged.

The pinned [EvalMath mechanistic-resolution skill](https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/SKILL.md)
preflight ran with `--report --strict` and returned **strict exit 2**,
**PILOT_EFFECT_BELOW_FLOOR**, and statistical gate **BLOCKED**. The observed
root-average effect was 0.0598958 against a 0.10 scientific floor; the
largest observed absolute sham contrast was 0.015625, but the 95/95 upper
sham quantile remained uncalibrated. The listed reasons were
`heldout_unsealed`, `sham_quantile_uncalibrated`, and
`pilot_effect_not_above_mechanistic_variation_floor`.

The output JSON exactly matched the historical SHA-locked preflight report.
The [replay receipt](receipts/fdn07_preflight_replay/binding.json) binds the
two independent audit reports, original pilot, pinned EvalMath source and
strict exit; the full [report](receipts/fdn07_preflight_replay/report.json)
and resource supervisor logs are retained alongside it. The wrapper exited
0 after capturing the expected strict exit 2; that wrapper success is not a
passing statistical gate. The CPU supervisor's maximum sampled temperature
was 71 C.

The first staged-byte verification found that Windows CRLF input bytes had
been normalized to LF in Git. `canonical_binding.json` retains that failed
check and binds both byte representations; all five original run hashes
match, and each staged file equals its CRLF-normalized run-time bytes.

The pilot's historical 64-root confirmation planning field was preserved
only to reproduce the original preflight. No confirmation was authorized,
created or accessed. This replay adds no independent worlds or new behavioral
evidence, and does not change the original development verdict.
