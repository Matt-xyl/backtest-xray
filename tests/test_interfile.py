from pathlib import Path

import pytest

from backtest_xray.interfile import analyze

EX = Path(__file__).resolve().parents[1] / "examples" / "interfile"


def test_two_file_twins_preserve_import_alias_and_offsets():
    future = analyze(EX, "decision", "leaky")
    assert (future["result"], future["max_source_offset"]) == ("possible_future_read", 1)
    assert future["modules_read"] == ["decision", "features"]
    assert future["witness"] == ["features.py:2 shift(-1)", "decision.py:6 ahead(...)"]
    past = analyze(EX, "decision", "causal")
    assert (past["result"], past["max_source_offset"]) == ("no_future_reference", -1)


@pytest.mark.parametrize(
    "body",
    [
        "from c import go as f\nf = 8\ndef go(s):\n return f(s)\n",
        "from c import go as f\ndef go(s):\n f=s\n return f(s)\n",
        "def go(s):\n return missing(s)\n",
        "def go(s):\n return s.shift(s)\n",
        "raise AssertionError('must not execute')\n",
        "def go(s):\n return s.shift(100001)\n",
    ],
)
def test_rejects_or_abstains_without_execution(tmp_path, body):
    (tmp_path / "a.py").write_text(body)
    assert analyze(tmp_path, "a", "go")["result"] == "abstain"


def test_cycle_and_escape(tmp_path):
    (tmp_path / "a.py").write_text("from b import go as run\ndef go(s):\n return run(s)")
    (tmp_path / "b.py").write_text("from a import go as run\ndef go(s):\n return run(s)")
    assert "cycl" in analyze(tmp_path, "a", "go")["reason"]
    for name in ("../outside", "/outside", "a.b"):
        assert analyze(tmp_path, name, "go")["result"] == "abstain"


def test_symlink_not_opened(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("def go(s):\n return s.shift(-33)")
    root = tmp_path / "root"
    root.mkdir()
    try:
        (root / "go.py").symlink_to(outside)
    except OSError:
        pytest.skip("link creation unavailable on this OS")
    result = analyze(root, "go", "go")
    assert result["result"] == "abstain"
