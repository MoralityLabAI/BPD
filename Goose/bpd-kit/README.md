# BPD Kit

BPD Kit is a standalone Goose GDK **application**, not a Goose Desktop extension. The Rust viewer exposes a typed, read-only `bpd_evidence` interface. The Python bridge is run explicitly by an operator against approved public BPD development inputs. It is still coupled to the BPD checkout; this folder does not yet make the bridge a standalone repository.

- [Exact original app source](source/) · [snapshot manifest](SOURCE.json) · [original PR #213](https://github.com/MoralityLabAI/BPD/pull/213)
- [Original working layout and commands](https://github.com/MoralityLabAI/BPD/blob/3741152a8ac32cebd46d5adb65ea15a1fd00bd13/apps/goose-gdk/README.md)
- [Original Windows/Linux and native CPU workflow](https://github.com/MoralityLabAI/BPD/blob/3741152a8ac32cebd46d5adb65ea15a1fd00bd13/.github/workflows/bpd-goose-gdk.yml)

## Split this app out

1. Keep the Rust viewer, receipt envelope, validation tests, and license in the app repo. Preserve the tested Rust 1.94.1 and Goose GDK alpha.12 pins for the first split.
2. Keep BPD model code and development data upstream. Replace the bridge’s checkout-relative path lookup with an explicit **clean, commit-pinned BPD checkout**, or keep the bridge upstream and consume its exported JSON. Preserve source hashes and revision checks; do not use arbitrary model-directed commands or download protected data.
3. Test `cargo test` and offline `--validate` against versioned public fixtures from a clean app-only checkout. Test the bridge separately against the pinned BPD checkout on Windows and Linux. Provider smoke is a separate opt-in check; never make it part of the default offline path.

The original workflow tested bridge and native/gym source on its branch. This staging copy has not been rebuilt or run against a provider, and introduces no active workflow. For existing bridge replays, use the original pinned layout, not this copy.
