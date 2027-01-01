# BD-EXIT-01 Verdict (Native Gimme Schemas)

| Checkpoint | Verdict | Key Evidence |
|---|---|---|
| `30m_q2_ord` | **`CONDITIONAL`** | budget=`28.0v` realized=`27.73v` (saved `36.98%`), acc=`73.75%` vs full `82.08%`, worst_fam=`-12.50%`, AURC `full=0.2982` vs `ord=0.4065` vs `ms=0.4248` vs `no_jvp=0.2984`, `jvp_fc_auroc=0.5714` |
| `30m_q1_ord` | **`FAIL`** | budget=`28.0v` realized=`27.61v` (saved `37.24%`), acc=`45.00%` vs full `80.42%`, worst_fam=`-57.50%`, AURC `full=0.4803` vs `ord=0.5145` vs `ms=0.5268` vs `no_jvp=0.4784`, `jvp_fc_auroc=0.6983` |

See `REPORT.md` for full equal-compute tables, CIs, McNemar tests, and Astra 04–07 false-convergence audits.
