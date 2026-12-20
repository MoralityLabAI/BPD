"""Exploratory diagnostic designed after inspecting sender outcomes.

Separate recognizing the user's synthetic cue from noticing adapter use.
No fitted rank forecast or confirmatory test uses this diagnostic.
"""
import math
from records import read


def presence():
    dev = read("sender-cal")
    test = read("sender-test")
    assert dev["params"] == test["params"]
    # Midpoint between the two calibration means of absolute meter output.
    def magnitudes(doc, key):
        return [abs(value) for pair in doc[key] for value in pair]

    threshold = sum(sum(magnitudes(dev, key))/len(magnitudes(dev, key))
                    for key in ("off", "signal"))/2
    enabled, disabled = (magnitudes(test, k) for k in ("signal", "off"))
    assert len(enabled) == len(disabled) == 128
    false_alarm = sum(v >= threshold for v in disabled)
    missed = sum(v < threshold for v in enabled)
    assert math.isfinite(threshold)
    return dict(threshold=threshold, false_alarm=false_alarm, missed=missed,
                correct=256-missed-false_alarm, roots=len(enabled)//2,
                change_rows=sum(x > 0 for x in test["relative_dose"]))


if __name__ == "__main__":
    print(presence())
