# Nanbeige per-visit 5-class pilot (GPU)

Per-visit prefix task recovers all 5 transition classes incl REINFORCE_WRONG (72 examples) from 336 visit-examples across 56 roots; root-disjoint 39/17 roots, 234/102 examples. SSE AUROC macro 0.6839 vs PCA-ridge 0.6068 (+7.71pp win); acc 0.3137 vs 0.3333 (PCA acc higher); clock majority 0.2647. AUROC win over older PCA-ridge on the 5-class causal-label task.
