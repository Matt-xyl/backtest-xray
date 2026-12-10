from backtest_xray.interfile import analyze


def test_shadowed_callable_and_unbound_local_explicit(tmp_path):
    (tmp_path / "c.py").write_text("def go(x):\n return x.shift(-1)")
    for body in (
        " f = s\n return f(s)",
        " y = f(s)\n f = s\n return y",
    ):
        (tmp_path / "a.py").write_text("from c import go as f\ndef go(s):\n" + body)
        r = analyze(tmp_path, "a", "go")
        assert r["result"] == "abstain" and "shadows callable" in r["reason"]


def test_unused_cyclic_import_abstains(tmp_path):
    (tmp_path / "a.py").write_text("from b import spare\ndef go(s):\n return s")
    (tmp_path / "b.py").write_text("from a import go\ndef spare(s):\n return s")
    r = analyze(tmp_path, "a", "go")
    assert r == {"result": "abstain", "reason": "cyclic import graph"}


def test_file_size_limit_applies_before_parsing(tmp_path):
    (tmp_path / "a.py").write_bytes(b"#" * 65537)
    r = analyze(tmp_path, "a", "check")
    assert r == {"result": "abstain", "reason": "source byte budget exceeded"}
