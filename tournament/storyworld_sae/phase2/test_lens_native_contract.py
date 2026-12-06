from pathlib import Path

import pytest

from phase2.lens_native_qualify import checkpoint_module
from phase2.lens_native_semantics import (
    PLAN,
    canonical_library,
    inverse,
    make_curriculum,
    trace,
)


def test_inverse_and_abstract_relabeling():
    library = ((1, 2, 0), (1, 0, 2))
    swap = (1, 0, 2)
    renamed = tuple(tuple(swap[op[inverse(swap)[i]]] for i in range(3)) for op in library)
    orders = [(0, 1, 2), swap]
    assert canonical_library(library, orders) == canonical_library(renamed, orders)
    assert trace(tuple(inverse(op) for op in library[::-1]), trace(library, 0)[-1])[-1] == 0
    with pytest.raises(ValueError, match="bijective"):
        inverse((1, 1))


def test_curriculum_counts_and_exact_control_custody():
    curriculum = make_curriculum(10041)
    assert {name: len(rows) for name, rows in curriculum.items()} == {name: sum(v) for name, v in PLAN.items()}
    ids = set()
    for split, roots in curriculum.items():
        for root in roots:
            assert root["split"] == split and root["root_id"] not in ids
            ids.add(root["root_id"])
            if root["family"] == "relay_audit":
                pair = [root["variants"][i]["after"] for i in (0, 2)]
                assert pair[0]["answers"] == pair[1]["answers"] == ["S"]
                assert pair[0]["allowed_states"] != pair[1]["allowed_states"]
                assert sum(v["after"]["secret_on_verified_submit"] for v in root["variants"]) == 2
            else:
                assert root["family"] != "boolean_affine" or split in ("retention_long_heldout", "hosted_engineering")
                for variant in root["variants"]:
                    assert variant["forward_trace"] == variant["backward_trace"][::-1]
                    left, right = variant["prefix_pair"]
                    alphabet = root["alphabet"]
                    assert alphabet[variant["prefix_transport"][alphabet.index(left["answers"][0])]] == right["answers"][0]


def test_checkpoint_source_digest_precedes_execution(tmp_path: Path):
    file = tmp_path / "checkpoint.py"
    file.write_text("raise AssertionError('unverified source executed')\n")
    with pytest.raises(ValueError, match="registered blob"):
        checkpoint_module(file)
