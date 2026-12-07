"""Use untouched fit and derivative-audit slots after a screened-cohort stop."""

import argparse
from pathlib import Path

from mechinterp.bpd.experiments.bpd_sgd_02.design import digest_file, read_json, write_json

from .protocol import FITS
from .run import Pilot, verify_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "screening-run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    first = args.screening_run
    ledger = read_json(first / "ledger.json")
    failure = read_json(first / "failure.json")
    if (
        not failure or failure["reason"] != "no roots passed screening parity"
        or len(ledger) != 4 or any(r["bucket"] != "screen" or r["completed_units"] != 0 for r in ledger)
    ):
        raise ValueError("fit-only continuation requires four exhausted screening slots and no screened roots")
    roster_path = first / "roots.json"
    roster = read_json(roster_path)
    pilot = Pilot(args)
    try:
        bases, provenance = verify_inputs(args.checkpoint, args.factors)
        write_json(pilot.out / "provenance.json", provenance | {
            "terminal_screen_ledger_sha256": digest_file(first / "ledger.json"),
            "frozen_roster_sha256": digest_file(roster_path),
            "scope": "independent endpoint fits and available derivative audits; assessment blocked",
        })
        fits = {s: pilot.fit(s, roster["fit"][str(s)], bases[s]) for s in FITS}
        audits = {s: pilot.audit(s, fits[s], root) for s, root in zip(FITS, roster["audit"])}
        write_json(pilot.out / "fit-only-outcome.json", {
            "fits": fits, "audits": audits, "screened_roots": 0, "scored_roots": 0,
            "advance_enrichment": False, "full_site_viable": False,
            "evalmath": {"performed": False, "reason": "assessment cohort unavailable"},
            "confirmation_workers": 0,
        })
    finally:
        pilot.account()


if __name__ == "__main__":
    main()
