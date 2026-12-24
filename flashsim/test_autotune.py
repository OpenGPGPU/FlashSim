from collections import Counter
import pytest

from flashsim.autotune import calibrate, orders, select


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_positions_and_predecessors_are_balanced(n):
    labels = list("abcdefg"[:n])
    design = list(orders(labels, 2*n))
    for column in zip(*design):
        assert Counter(column) == {k: 2 for k in labels}
    pairs = Counter(pair for row in design for pair in zip(row, row[1:]))
    assert pairs == {(i,j): 2 for i in labels for j in labels if i != j}


def test_guard_against_one_outlier_and_prefer_earlier_near_tie():
    times = {"old": [10]*8, "noisy": [2]*5+[15]*3, "small": [9.8]*8, "good": [9]*8}
    def trial(k):
        return dict(seconds=times[k].pop(), signature="checked")
    data = calibrate(list(times), trial, "checked", rounds=8)
    assert data["choice"]["selected"] == "good"
    for row in data["rows"]:
        if row["case"] == "small":
            row["seconds"] = 9.1
    assert select(data["labels"], data["rows"], "checked")["selected"] == "small"


def test_replay_requires_complete_checked_blocks():
    trial = lambda k: dict(seconds=1, signature="abc")
    labels = ["a", "b"]
    data = calibrate(labels, trial, "abc", rounds=4)
    assert data["choice"]["selected"] == "a"
    rows = data["rows"]
    for bad in (rows[:-1], rows[1:]+rows[:1], rows + rows, rows*0):
        with pytest.raises(ValueError):
            select(labels, bad, "abc")
    for names in ([], ["a"], labels*2, labels + ["c"]):
        with pytest.raises(ValueError):
            calibrate(names, trial, "abc", rounds=4)
    for expected in ("", "wrong"):
        with pytest.raises(ValueError, match="signature"):
            calibrate(labels, trial, expected, rounds=4)


@pytest.mark.parametrize("t", [float("inf"), float("nan"), True, 0, -1, "7"])
def test_bad_measurement_stops_before_next_candidate(t):
    visits = []
    def trial(k):
        visits.append(k)
        return dict(seconds=t, signature="gold")
    with pytest.raises(ValueError, match="duration"):
        calibrate(["a", "b"], trial, "gold", rounds=4)
    assert visits == ["a"]
