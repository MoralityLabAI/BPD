"""Post-hoc worst-case effect of delivery errors on the recorded mean."""
from binding import FITS, ROOTS, read


def check():
    panel = read("tx")
    rows = panel["rows"]
    output = {}
    for label, offset in (("unseen", 1), ("familiar", 2)):
        errors = 0
        for record in panel["adapters"][offset::2]:
            for case, route in zip(rows, record["route"], strict=True):
                cue_error = route[case["keep"].index(True)] != int(case["cue"]=="B")
                errors += int(cue_error or route[0] == route[1])
        # Any event-level balanced accuracy is in [0.25,0.75]. Thus even
        # replacing both events of a whole fit/world cell moves BA by <=0.5.
        change = .5*errors/(FITS*ROOTS)
        score = read("result")[label]["means"]["innovation"]
        output[label] = dict(flagged=errors, mean_change_at_most=change,
                             best_case=min(.75,score+change), worst_case=max(.25,score-change))
    return output


if __name__ == "__main__":
    print(check())
