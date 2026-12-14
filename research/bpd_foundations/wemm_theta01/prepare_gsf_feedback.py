"""Build the registered metadata inputs for the GSF-10 feedback comparison."""

import argparse
from pathlib import Path

from research.bpd_foundations.overnight3050.collect_pairs import PROMPT
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import qwen, write_json


WEIGHT = "block.o.weight"
SHAPE = (32, 32)
KEYS = {"output": f"name: {WEIGHT}, shape: {SHAPE}",
        "wrong_query": f"name: block.q.weight, shape: {SHAPE}"}
TEXTS = {name: PROMPT + key for name, key in KEYS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prompts = sub.add_parser("prompts")
    prompts.add_argument("output", type=Path)
    native = sub.add_parser("qwen")
    native.add_argument("snapshot", type=Path)
    native.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prompts":
        write_json(args.output, TEXTS)
    else:
        qwen(args.snapshot, args.output, cpu=True, keys=KEYS)


if __name__ == "__main__":
    main()
