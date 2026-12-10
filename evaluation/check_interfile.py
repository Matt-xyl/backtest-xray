"""Family-level challenge cases; development fixtures are deliberately not counted."""

from pathlib import Path

from backtest_xray.interfile import analyze

ROOT = Path(__file__).resolve().parent / "interfile"
CASES = {
    "cancellation": ("no_future_reference", 0),
    "fork": ("possible_future_read", 3),
    "reexport": ("no_future_reference", -1),
    "control": ("abstain", None),
}


def main():
    for family, expected in CASES.items():
        r = analyze(ROOT / family, "query", "feature")
        observed = r["result"], r.get("max_source_offset")
        print(f"{family:15s} {observed[0]:23s} {observed[1]}")
        if expected != observed:
            raise SystemExit(f"mismatch for {family}: expected {expected}, got {observed}")


if __name__ == "__main__":
    main()
