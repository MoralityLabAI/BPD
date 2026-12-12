# Local source and verification

The source reuses the SWL01 oracle, prompt and scoring files from recovered BPD commit `b77bbb3cdb72f5153e599b5980c06d8a22cb8e1a`. It uses the adjacent frozen SWL01 bank and retains raw provider responses, strict parsed outcomes, token usage and cutoff status.

The files `verify.py` and `report.py` run against the saved evidence without network access. `verify.py` reconstructs continuation prompts from the oracle and checks the recorded public inputs, including the measured B when an inspection actually occurred. `diagnose.py` freezes and independently verifies the higher-cap compact E2 diagnostic. The credential stays in process memory and is never included in output artifacts.
