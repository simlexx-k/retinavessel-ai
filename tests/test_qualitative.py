import pytest

from retinavessel.qualitative import aggregate_cases, select_cases


def _row(image_id, seed, dice, thin, condition="G"):
    return {
        "image_id": image_id,
        "seed": str(seed),
        "disease_group": condition,
        "dice": str(dice),
        "cldice": str(dice + .01),
        "thin_centerline_recall": str(thin),
    }


def test_aggregate_and_select_cases_are_seed_averaged_and_deterministic():
    specifications = [
        ("best", .95, .8),
        ("middle", .70, .5),
        ("extreme", .01, .0),
        ("ordinary_low", .20, .1),
        ("thin_failure", .80, .02),
        ("other_high", .85, .4),
    ]
    rows = []
    for image_id, dice, thin in specifications:
        rows.extend(_row(image_id, seed, dice, thin) for seed in (7, 42, 123))

    cases = aggregate_cases(rows)
    selected = select_cases(cases)

    assert {case["role"]: case["image_id"] for case in selected} == {
        "best_overlap": "best",
        "typical_median": "middle",
        "extreme_disagreement": "extreme",
        "ordinary_low_performance": "ordinary_low",
        "thin_vessel_failure_despite_high_dice": "thin_failure",
    }
    assert next(case for case in cases if case["image_id"] == "best")["seeds"] == [7, 42, 123]


def test_aggregate_rejects_duplicate_seed_rows():
    rows = [_row("duplicate", 42, .8, .4), _row("duplicate", 42, .9, .5)]
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate_cases(rows)
