"""Turn the saved reference verdict into a process status for CI runners."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",required=True)
    args=parser.parse_args()
    result=json.loads((Path(args.campaign)/"reference"/"results.json").read_text())
    passed=result.get("status")=="passed" and result.get("gates") and all(v is True for v in result["gates"].values())
    print(json.dumps({"status":result.get("status"),"gates":result.get("gates")},indent=2))
    return 0 if passed else 1


if __name__=="__main__":
    sys.exit(main())
