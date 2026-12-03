"""Exercise the installed scanner as an external caller from a separate working directory."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from markdown_it import MarkdownIt


def run_cli(cwd, *args, module=False):
    if module:
        command = [sys.executable, "-m", "backtest_xray"]
    else:
        scripts = str(Path(sys.executable).parent)
        executable = shutil.which("backtest-xray", path=scripts) or shutil.which("backtest-xray")
        assert executable, "Install the project before running CLI tests."
        command = [executable]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(NO_COLOR="1", COLUMNS="160", PYTHONUTF8="1")
    return subprocess.run(
        [*command, *map(str, args)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )


def test_entry_points_agree_and_overlapping_inputs_are_counted_once(tmp_path):
    folder = tmp_path / "strategy folder"
    folder.mkdir()
    clean = folder / "clean bot.py"
    clean.write_text('raise RuntimeError("strategy code executed")\n', encoding="utf-8")
    leaky = folder / "leaky bot.py"
    leaky.write_text('df["signal"] = df.close.shift(-1)\n', encoding="utf-8")

    direct = run_cli(tmp_path, "scan", folder, leaky, folder, "--format", "json")
    module = run_cli(tmp_path, "scan", leaky, folder, "--format", "json", module=True)
    assert direct.returncode == module.returncode == 0, (direct.stderr, module.stderr)
    assert direct.stdout == module.stdout
    report = json.loads(direct.stdout)
    assert report["errors"] == []
    files = report["files"]
    assert len(files) == 2
    by_name = {Path(item["path"]).name: item["findings"] for item in files}
    assert by_name[clean.name] == []
    assert by_name[leaky.name]
    assert 0 <= report["score"] <= 100


@pytest.mark.parametrize(
    ("has_finding", "has_error", "status"),
    [(False, False, 0), (True, False, 1), (False, True, 2), (True, True, 2)],
)
def test_strict_status_and_partial_results(tmp_path, has_finding, has_error, status):
    (tmp_path / "good.py").write_text("window = 5\n", encoding="utf-8")
    if has_finding:
        (tmp_path / "signal.py").write_text('df["signal"] = df.close.shift(-1)\n', encoding="utf-8")
    if has_error:
        (tmp_path / "broken.py").write_text("if (\n", encoding="utf-8")

    result = run_cli(tmp_path, "scan", ".", "--strict", "--format", "json")
    assert result.returncode == status, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert any(Path(item["path"]).name == "good.py" for item in report["files"])
    assert bool(report["errors"]) == has_error
    assert any(item["findings"] for item in report["files"]) == has_finding
    if has_error:
        assert "broken.py" in json.dumps(report["errors"])


def test_markdown_preserves_untrusted_filename_as_text(tmp_path):
    strategy = tmp_path / "bot` [sample](unexpected) `sample.py"
    strategy.write_text('df["signal"] = df.close.shift(-1)\n', encoding="utf-8")
    result = run_cli(tmp_path, "scan", strategy, "--format", "markdown")
    assert result.returncode == 0, result.stderr
    html = MarkdownIt("commonmark", {"html": True}).render(result.stdout)
    assert 'href="unexpected"' not in html
    assert "sample.py" in html
    assert "BX001" in html


def test_packaged_demo_from_unrelated_directory(tmp_path):
    bots = ("auction_oracle.py", "factor_factory.py", "noon_reversion.py")
    result = run_cli(tmp_path, "demo")
    assert result.returncode == 0, (result.stdout, result.stderr)
    for bot in bots:
        assert bot in result.stdout


def test_strict_accepts_illusion_and_review_findings(tmp_path):
    strategy = tmp_path / "same_bar.py"
    strategy.write_text("signal = close > 100\npnl = signal * close.pct_change()\n")
    result = run_cli(tmp_path, "scan", strategy, "--strict", "--format", "json")
    assert result.returncode == 0, result.stderr
    hits = json.loads(result.stdout)["files"][0]["findings"]
    assert {hit["rule_id"] for hit in hits} == {"BX004", "BX005"}


def test_unreadable_link_keeps_other_results(tmp_path):
    link = tmp_path / "loop.py"
    try:
        link.symlink_to(link.name)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(str(exc))
    (tmp_path / "good.py").write_text("alpha = close.shift(-1)\n")
    result = run_cli(tmp_path, "scan", ".", "--strict", "--format", "json")
    assert result.returncode == 2
    data = json.loads(result.stdout)
    assert data["files"][0]["findings"] and data["errors"]


def test_installed_demo_covers_all_five_families(tmp_path):
    result = run_cli(tmp_path, "demo", "--format", "json")
    by_file = {Path(item["path"]).stem: {f["rule_id"] for f in item["findings"]}
               for item in json.loads(result.stdout)["files"]}
    assert by_file == {
        "auction_oracle": {"BX003", "BX004"},
        "factor_factory": {"BX001", "BX002"},
        "noon_reversion": {"BX003", "BX005"},
    }
