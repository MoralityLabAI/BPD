"""CPU reference trainer for BPD v2c's shared computational mechanisms."""

from .operators import (
    OperatorDictionary,
    RolloutExample,
    TrainingConfig,
    TransitionExample,
    compare_snapshots,
)

__all__ = ["OperatorDictionary", "RolloutExample", "TrainingConfig",
           "TransitionExample", "compare_snapshots"]
NATIVE_ADAPTER_STATUS = "pending"
EVIDENCE_CLASS = "constructed_source_fixture"
