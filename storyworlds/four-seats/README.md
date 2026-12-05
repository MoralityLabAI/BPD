# Four Seats · public reasoning lab (V1.1)

[Play on GPTStoryworld Pages](https://moralitylabai.github.io/GPTStoryworld/storyworlds/reasoning-challenges/four-seats/)

- `index.html` — illustrated public page, native graph player, Inkling BYOK and BPD lab. All 32 world records and art are embedded; no third-party scripts.
- `Four-Seats-Player.html` — unchanged original standalone player (main branches).
- `serve_inky.py` — Python stdlib loopback fallback for browsers where Tinker CORS blocks direct requests. Run from this directory and open http://127.0.0.1:8765/. Never bind the relay publicly.
- `validation.json` — source-level release checks.

The public model client uses the exact free model identifier `thinkingmachines/Inkling-2-Mini:peft:65536:free` and the endpoint used by BPD's BLC-08 transport. Up to three sequential requests at 1024 completion tokens each, temperature 0, effort 0.1. No retries or paid fallback. The key is held only in browser memory during the run and passed as a Bearer token to the pinned endpoint (or same-origin loopback relay). Only visible scenes, legal actions and observed outcomes are sent; hidden truth, state updates and oracle values remain local. Provider usage and response model identity are checked. Browser CORS and live authorized inference remain unverified.

The BPD Lab's finite-world oracle is an inference target, not measured neural activation or a trained decomposition. Model overlays use explicit probability forecasts. Imported signed component importance must follow the documented `four-seats-bpd-trace-v1` schema. Imported values are not authenticated and remain local.

V1 keeps a single epistemology question and fixed profiles. Existing 160,000 random rehearsals are from the earlier V1 fixture. This release checked 192 exact posterior checkpoints, 576 native routes, 1728 prompt constructions and four invalid output cases. These are development checks; no held-out or new model results are claimed.
