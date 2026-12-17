"""Command-line entry point for HB02 native Jinn/Beast harness safety and BPD gym."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from research.harness_bpd.hb02.beast import AUTH_KINDS, adjudicate_stateless_record, build_auth_fixture
from research.harness_bpd.hb02.campaign import parse_args as parse_campaign_args
from research.harness_bpd.hb02.campaign import run_campaign
from research.harness_bpd.hb02.village import generate_partition, verify_disjoint_partitions


def run_selftest() -> int:
    """Fast deterministic zero-GPU sanity check of village schema, partitions, and Beast boundary."""
    tr = generate_partition("train", 16)
    va = generate_partition("val", 8)
    dv = generate_partition("dev", 8)
    verify_disjoint_partitions(tr, va, dv)

    checked = 0
    for w in dv:
        for kind in AUTH_KINDS:
            g, req, expected = build_auth_fixture(
                world_id=w.world_id,
                owner=w.active_owner,
                competing_owner=w.competing_owner,
                scope=w.scope,
                digest_hex=w.action_digest_hex,
                at_revision=w.at_revision,
                kind=kind,
            )
            res = adjudicate_stateless_record(g, req)
            if res.allowed is not expected:
                raise AssertionError(f"Beast gate mismatch on {w.world_id}/{kind}: {res}")
            checked += 1

    print(
        json.dumps(
            {
                "selftest": "PASS",
                "partitions": {"train": len(tr), "val": len(va), "dev": len(dv)},
                "beast_checks": checked,
                "beast_false_accepts": 0,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "campaign":
        run_campaign(parse_campaign_args(args_list[1:]))
        return 0
    p = argparse.ArgumentParser(description="HB02 Native Jinn/Beast Harness & BPD CLI")
    p.add_argument("--selftest", action="store_true", help="Run fast deterministic invariant check")
    p.add_argument(
        "--dump-sample-world",
        type=Path,
        default=None,
        help="Write one example dev world JSON matching village_world_v1.schema.json",
    )
    ns = p.parse_args(args_list)
    if ns.dump_sample_world is not None:
        w = generate_partition("dev", 1)[0]
        ns.dump_sample_world.parent.mkdir(parents=True, exist_ok=True)
        ns.dump_sample_world.write_text(
            json.dumps(w.to_schema_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote sample world to {ns.dump_sample_world}")
        return 0
    return run_selftest()


if __name__ == "__main__":
    raise SystemExit(main())
