"""Regression cases for operations with more than one possible time axis."""

import ast

import pytest

from backtest_xray import audit_source


@pytest.mark.parametrize(("expression", "leaks"), [
    ("close.shift(-3).shift(2)", True),
    ("close.shift(-2).shift(2)", False),
    ("close.shift(2).shift(-1)", False),
    ("close.shift(-1, freq='D').reindex(df.index)", True),
    ("close.shift(-1, freq='D').shift(1, freq='D')", False),
    ("close.shift(-1, freq='D').shift(1)", True),
    ("close.diff(-1)", True),
    ("close.diff(1)", False),
    ("close.pct_change(-1)", True),
    ("df.diff(-1, axis='columns')", False),
])
def test_shift_direction_and_units(expression, leaks):
    findings = audit_source(f"signal = {expression}").findings
    assert any(f.check == "future-shift" for f in findings) is leaks


@pytest.mark.parametrize(("expression", "leaks"), [
    ("close.min()", True),
    ("close.max()", True),
    ("df.max(axis=1)", False),
    ("close.rolling(20).min()", False),
    ("np.max(df, axis=1)", False),
])
def test_extrema_use_the_time_axis(expression, leaks):
    findings = audit_source(f"signal = {expression}").findings
    assert any(f.check == "global-statistic" for f in findings) is leaks


@pytest.mark.parametrize(("expression", "leaks"), [
    ("df.resample('1D')", False),
    ("df.resample('1D').asfreq()", False),
    ("df.resample('1D').ffill()", False),
    ("df.resample('1D').max()", True),
    ("df.resample('1D').apply(sum)", True),
    ("df.resample('1D', label='right').max()", False),
    ("df.resample('W-FRI').max()", False),
    ("df.resample('W-FRI', label='left').max()", True),
])
def test_resampler_needs_a_bin_aggregate(expression, leaks):
    findings = audit_source(f"out = {expression}").findings
    assert any(f.check == "early-bin" for f in findings) is leaks


def test_label_reused_in_named_training_matrix():
    source = 'y = close.diff(-1)\nX_train = y\n'
    assert any(f.check == "label-in-features" for f in audit_source(source).findings)


@pytest.mark.parametrize("source", [
    "signal = close.shift(-1, freq='D')",
    "signal = close.rolling(9, center=True).mean()",
    "signal = close.bfill()",
    'signal = close.reindex(df.index, method="bfill")',
    "signal = close.resample('1D').last()",
    "signal = close.quantile(0.8)",
    "signal = np.percentile(close, 90)",
    "signal = close.rank(pct=True)",
    "signal = df.groupby('symbol')['close'].transform('mean')",
    "scaled = StandardScaler().fit_transform(X)",
])
def test_repair_is_single_line_python(source):
    findings = audit_source(source).findings
    assert findings
    for finding in findings:
        assert len(finding.fix.splitlines()) == 1
        ast.parse(finding.fix)
