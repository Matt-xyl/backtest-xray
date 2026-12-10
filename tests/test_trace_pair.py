from pathlib import Path

from backtest_xray import audit_source

PAIR = Path(__file__).resolve().parents[1] / "examples" / "timing_pair"


def test_same_future_target_different_feature_consumers():
    results = {}
    for path in sorted(PAIR.glob("*.py")):
        results[path.stem] = audit_source(path.read_text(), path.name).findings
    assert [f.check for f in results["tomorrow"]] == ["label-in-features"]
    assert not results["today"]
