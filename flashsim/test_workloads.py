"""Work-preserving selection across several input profiles of one DUT."""

from copy import deepcopy

import pytest

from flashsim.autotune import calibrate_suite, select, select_suite

LABELS = ("base", "special", "balanced", "tie")
REF = {"draw": "41 ticks", "boot": "17 ticks"}
TIMES = {"draw": (10, 4, 8, 7.95), "boot": (10, 12, 9, 9)}


def checked(k, name):
    return {"seconds": TIMES[name][LABELS.index(k)], "signature": REF[name]}


def test_strong_specialist_veto_and_reselection():
    record = calibrate_suite(LABELS, checked, REF, rounds=8)
    result = record["choice"]
    rows = record["workloads"]
    assert result["medians"] == {"base": 20, "special": 16, "balanced": 17, "tie": 16.95}
    assert result["workloads"]["draw"]["selected"] == "special"
    assert result["blocked"] == {"special": ["boot"]}
    assert result["selected"] == "balanced"
    assert result == select_suite(LABELS, rows, REF)
    # An infrequent workload stays protected even under unequal weights.
    weighted = select_suite(LABELS, rows, REF, weights={"draw": 8, "boot": 1})
    assert weighted["selected"] == "balanced"
    assert weighted["medians"]["special"] == 44
    assert select_suite(LABELS, rows, REF, max_slowdown=0.2)["selected"] == "special"
    assert (
        select_suite(LABELS, rows, REF, max_slowdown=0.2, weights={"draw": 1, "boot": 8})[
            "selected"
        ]
        == "balanced"
    )


def test_matching_blocks_and_single_input_compatibility():
    inputs = []

    def trial(k, source):
        inputs.append((k, source))
        return checked(k, source)

    record = calibrate_suite(LABELS[:2], trial, REF, rounds=4)
    assert inputs[:8] == [
        ("base", "draw"),
        ("special", "draw"),
        ("base", "boot"),
        ("special", "boot"),
        ("special", "boot"),
        ("base", "boot"),
        ("special", "draw"),
        ("base", "draw"),
    ]
    result = record["choice"]
    assert result["selected"] == "base"
    rows = record["workloads"]["draw"]
    single = select_suite(LABELS[:2], {"draw": rows}, {"draw": REF["draw"]})
    for key, value in select(LABELS[:2], rows, REF["draw"]).items():
        assert single[key] == value


def test_median_of_paired_totals():
    rows = calibrate_suite(LABELS[:2], checked, REF, rounds=4)["workloads"]
    for source, values in (("draw", [1, 1, 1, 5]), ("boot", [2, 1, 4, 2])):
        for row in rows[source]:
            if row["case"] == "base":
                row["seconds"] = values[row["block"] - 1]
    # Block totals 3, 2, 5, 7. The sum of the two input medians would be 3.
    assert select_suite(LABELS[:2], rows, REF)["medians"]["base"] == 4


@pytest.mark.parametrize(
    "options",
    [
        {"max_slowdown": -0.1},
        {"max_slowdown": True},
        {"max_slowdown": float("nan")},
        {"weights": {"boot": 1}},
        {"weights": {"boot": 1, "draw": 0}},
        {"weights": {"draw": float("inf"), "boot": 2}},
        {"weights": {"draw": True, "boot": 1}},
    ],
)
def test_bad_settings_fail_before_trial(options):
    with pytest.raises(ValueError):
        calibrate_suite(
            LABELS, lambda *_: pytest.fail("unexpected trial"), REF, rounds=4, **options
        )


def test_mixed_up_inputs_incomplete_or_invalid_blocks():
    rows = calibrate_suite(LABELS, checked, REF, rounds=8)["workloads"]
    for expected in ({}, {"boot": "17 ticks"}, {"boot": "41 ticks", "draw": "17 ticks"}):
        with pytest.raises(ValueError):
            select_suite(LABELS, rows, expected)
    for field, value in (("block", 3), ("case", "tie"), ("signature", "different"), ("seconds", 0)):
        changed = deepcopy(rows)
        changed["boot"][0][field] = value
        with pytest.raises(ValueError):
            select_suite(LABELS, changed, REF)
    with pytest.raises(ValueError, match="block counts"):
        select_suite(LABELS, dict(rows, boot=rows["boot"][:16]), REF)
    with pytest.raises(ValueError, match="weighted"):
        select_suite(LABELS, rows, REF, weights={"boot": 1e308, "draw": 1})


def test_trial_mismatch_stops_immediately():
    visited = []

    def run(k, name):
        visited.append(name)
        return {"signature": REF["draw"], "seconds": 1}

    with pytest.raises(ValueError, match="signature"):
        calibrate_suite(LABELS, run, REF, rounds=4)
    assert visited == ["draw"] * 4 + ["boot"]
