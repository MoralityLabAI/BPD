"""Portable token-track settings; importing these constants requires no tensor runtime.

    Equality tests keep this campaign-facing copy synchronized with the research
    modules while preserving the source lineage of earlier development runs.
"""

TOKEN_ARMS = ("ce", "ce_anchor", "cka", "hom", "cka_hom", "coord_regression", "wrong_hom")

DEFAULT_TOKEN_CONFIG = {
    "steps": 320, "batch": 64, "width": 32, "heads": 2, "depth": 4,
    "lr": 0.003, "weight_decay": 0.01, "weight": 0.5, "warm_fraction": 0.05,
    "anchor_weight": 1.0, "bank_law_weight": 1.0, "cka_weight": 1.0,
    "eval_every": 80, "threads": 1,
}
