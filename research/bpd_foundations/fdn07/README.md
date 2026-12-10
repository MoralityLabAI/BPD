# FDN-07 CPU handoff: algebraic consistency

Run on Dory's PC from a full BPD checkout; CPU PyTorch and NumPy only.
Read AGENTS.md, the protocol and the EvalMath mechanistic-resolution skill.
The primary evaluates all six reversible continuations jointly. No
development model has been trained for this registration.

```sh
python -m unittest research.bpd_foundations.fdn07.test_consistency -v
python -m research.bpd_foundations.fdn07.consistency --smoke --out runs/fdn07-smoke
python -m research.bpd_foundations.fdn07.audit runs/fdn07-smoke
python -m research.bpd_foundations.fdn07.consistency --out runs/fdn07
python -m research.bpd_foundations.fdn07.audit runs/fdn07
python -m research.bpd_foundations.fdn07.consistency --out runs/fdn07-replay
python -m research.bpd_foundations.fdn07.audit runs/fdn07-replay
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/fdn07/pilot.json --report --strict --out runs/fdn07/preflight-report.json
```

Verify EvalMath script blob bc45006d675378ab963aae42dd3270939e25e150.
Use the real local path; retain strict exit code. Compare roots and
raw_sha256 (ignore wall time) across same-host replays. Use new output
directories, preserve failures. Commit report, tests, receipts and
raw SHA-256 manifest to the research branch; keep raw NPZs on approved
storage. The audit checks raw logits, host-constructed targets, exact
score and primary/sham arithmetic, recorded geometry certificates and
file hashes; it does not independently execute native state updates.

## Local checks (engineering only)
Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5. Local compilation and
3/3 unit tests passed. Smoke seed 1261299, budgets 8/2/2, all twelve
arms ran, one thread, 1.376 s excluding startup. Independent NumPy audit
reconciled 30,720 endpoints; maximum recorded constrained certificate
error 9.5367431640625e-7. Smoke weight SHA256
3e3ac323069139d906e578c924916d1a3b60bc53d4f1b564931cbab7f11bd123.
Raw NPZ SHA256
41de1a83869da687907a38563715913fdc3b5d279060a17b8bb067a389eb9188.
Final smoke receipt SHA256
cc0ab712e29b70cde0b4880fc733c421c99ef68a8d8ba7c9bbf56d55eda205f0.
A first engineering smoke emitted a tensor-to-scalar warning when
logging teacher loss. Changed only the receipt conversion to detach;
reran smoke, raw NPZ hash matched. No scientific fit run. Source blob
874f4470c4ba9eb85b18a574d03377a9952c0de8; test blob
26bdab03476e25ab0857726e6dd73f3cdd561a91; audit blob
3ee4b4f95a755ead70198bd771cefe75664a8a53.

Local smoke used FDN-05 offline replay native source bridge, not full
checkout: container DNS could not resolve github.com. The inherited
FDN-03 and FDN-05 source blobs were checked against the committed IDs
877ec48ae8cddce0251ac60e90a3b13c3382916f and
0024528acf94f0e384c7ce057bd3535c0cfced38. Full-checkout tests, registered
development runs/replay, EvalMath numerical preflight and hosted CI are
still outstanding. No protected cohort, GPU or pretrained downloads.

Parent:
https://github.com/MoralityLabAI/BPD/tree/a08246431197bb7564ca6ca04f7cd46151b4ef9f/research/bpd_foundations/fdn06
