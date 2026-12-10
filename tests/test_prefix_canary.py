import json
from fractions import Fraction as F
from pathlib import Path

import pytest

from backtest_xray.prefix_canary import classify, evaluate, parse_json

FIX = Path(__file__).resolve().parents[1] / "examples" / "canary"


def load(key):
    return json.loads((FIX / (key + ".json")).read_text())


def test_observed_vs_negative_control_and_harmless_label():
    future = classify(load("leaky"))["feature"]
    assert future["first_witness"] == {
        "input_row": 1,
        "input_delta": -1,
        "earlier_output_row": 0,
        "original": "105",
        "after": "104",
    }
    for case in ("causal", "label-only"):
        report = classify(load(case))
        assert report["feature_verdict"] == "no_witness_in_tested_probes"
        assert report["feature"]["earlier_row_comparisons"] == 20
        assert report["feature"]["perturbed_series"] == 8
    assert classify(load("label-only"))["downstream_label_only"]["result"] == (
        "future_dependence_observed"
    )
    assert classify(load("inconclusive"))["feature_verdict"] == "inconclusive"


def test_exact_fraction_and_unobserved_edges():
    assert evaluate([1, 2, 4], [["trailing_mean", 2]]) == [None, F(3, 2), F(3)]
    assert evaluate([1, 2, 4], [["lead", 1], ["delta", 1]]) == [None, F(2), None]
    assert (
        classify({"prices": [1, 2, 3], "feature": [["lag", 80]], "label": []})["feature_verdict"]
        == "inconclusive"
    )


@pytest.mark.parametrize(
    "field,val",
    [
        ("feature", [["python", 1]]),
        ("feature", [["lag", True]]),
        ("feature", [["lag", 0]]),
        ("prices", [1.0, 2, 3]),
        ("prices", [1] * 97),
        ("label", [["delta", 1]] * 13),
        ("feature", [["above", 1000001]]),
        ("extra", "code"),
    ],
)
def test_rejects_unbounded_or_unknown_compositions(field, val):
    s = load("causal")
    s[field] = val
    with pytest.raises(ValueError):
        classify(s)


def test_duplicate_keys_rejected():
    with pytest.raises(ValueError):
        parse_json('{"prices":[],"prices":[1,2,3]}')
