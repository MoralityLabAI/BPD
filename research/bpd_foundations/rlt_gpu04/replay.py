"""Compare same-host raw hashes and non-timing receipts without using held roots."""
import argparse
import json
from pathlib import Path

from .audit import audit


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k,v in value.items()
                if k not in ("wall_seconds","cpu_seconds","device_seconds","lease_id",
                             "carried_roots","peak_allocated","peak_reserved")}
    if isinstance(value,list):
        return [without_timings(v) for v in value]
    return value


def compare(left,right):
    a,b=(json.loads((p/"receipt.json").read_text()) for p in (left,right))
    audit(left);audit(right)
    if a["raw_sha256"]!=b["raw_sha256"] or without_timings(a)!=without_timings(b):
        raise ValueError("same-host raw or non-timing replay mismatch")
    return dict(scope=a["scope"],roots=len(a["roots"]),raw_hashes_equal=True,
                non_timing_receipts_equal=True,source_sha256=a["source_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("left",type=Path);p.add_argument("right",type=Path)
    a=p.parse_args();print(json.dumps(compare(a.left,a.right),indent=2))
