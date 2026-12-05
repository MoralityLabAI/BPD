# CTC research: observable equilibrium reasoning

Development-only synthetic CPU studies CTC-01 through CTC-07b, inspired by Aaronson and Watrous (arXiv:0808.2669). Ordinary recurrent computation; no physical CTC or complexity collapse claim.

All eight original CTC-01 through CTC-07 archives are tracked in `archives/`. Their Git blob hashes matched the local archive bytes at import. See `ARCHIVE_INVENTORY.json` for SHA-256 and sizes. Historical runnable sources and complete receipts are preserved inside those archives; extract each into a clean temporary directory for replay.

CTC-07 and 07b use separate cohorts of 36 synthetic roots. The first pilot compared six solver arms; Anderson certified 36/36, task Krylov 24/36. The joint nonlinear certificate in 07b certified 36/36, matching Anderson with 304 vs 305 charged forward/VJP calls and 20 scalar solves. The joint method has privileged structural access, so the comparison is diagnostic rather than a general speedup result. See the frozen protocols and CTC-07 report.

No confirmation cohort, native model-causal intervention, API expenditure or physical-sham calibration. These are synthetic numerical pilots. No prior protected roots were accessed.
