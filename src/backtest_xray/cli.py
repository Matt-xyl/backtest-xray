"""Command line, filesystem discovery and installed demo resources."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tokenize
from importlib import resources
from pathlib import Path

from .analyzer import audit_source
from .model import Report, ScanError
from .render import markdown, terminal

SKIP = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "build",
    "dist",
    "node_modules",
    "__pycache__",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
}


def display(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return path.as_posix()


def record(report, path, read):
    try:
        report.files.append(audit_source(read(), path))
    except SyntaxError as exc:
        report.errors.append(ScanError(path, exc.msg, exc.lineno, exc.offset))
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        report.errors.append(ScanError(path, str(exc)))


def read_python(path):
    with tokenize.open(path) as stream:
        return stream.read()


def scan(paths: list[str]) -> Report:
    report = Report([], [])
    selected = set()

    def unreadable(exc):
        report.errors.append(ScanError(str(exc.filename), exc.strerror))

    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            count = 0
            for root, dirs, names in os.walk(path, onerror=unreadable):
                dirs[:] = sorted(d for d in dirs if d not in SKIP)
                for name in names:
                    if name.endswith(".py"):
                        candidate = Path(root) / name
                        count += 1
                        try:
                            if not candidate.is_file():
                                report.errors.append(
                                    ScanError(str(candidate), "Expected a regular readable file.")
                                )
                                continue
                            selected.add(candidate.resolve(strict=True))
                        except (OSError, RuntimeError) as exc:
                            report.errors.append(ScanError(str(candidate), str(exc)))
            if count == 0:
                report.errors.append(ScanError(raw, "Directory contains no Python files."))
        elif path.is_file() and path.suffix == ".py":
            selected.add(path.resolve())
        else:
            report.errors.append(ScanError(raw, "Expected an existing Python file or directory."))
    for target in sorted(selected, key=display):
        record(report, display(target), lambda p=target: read_python(p))
    report.errors.sort(key=lambda e: e.path)
    return report


def demo() -> Report:
    report = Report([], [])
    root = resources.files("backtest_xray.hall_of_shame")
    for item in sorted(root.iterdir(), key=lambda entry: entry.name):
        if item.name.endswith(".py") and item.name != "__init__.py":
            record(
                report,
                f"examples/hall_of_shame/{item.name}",
                lambda p=item: p.read_text(encoding="utf-8"),
            )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="backtest-xray", description="Find the bar your backtest borrowed from tomorrow."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("scan", "Audit Python files or directories"),
        ("demo", "Audit three bundled trading bots"),
    ):
        sub = commands.add_parser(name, help=help_text)
        if name == "scan":
            sub.add_argument("paths", nargs="+", metavar="PATH")
        sub.add_argument(
            "--format", choices=("terminal", "rich", "json", "markdown"), default="terminal"
        )
        sub.add_argument(
            "--strict",
            action="store_true",
            help="Exit 1 on any FATAL LEAK (input errors take priority: 2).",
        )
    args = parser.parse_args(argv)
    report = demo() if args.command == "demo" else scan(args.paths)
    if args.format == "json":
        print(json.dumps(report.as_dict(), ensure_ascii=True, indent=2))
    elif args.format == "markdown":
        print(markdown(report))
    else:
        terminal(report)
    if report.errors:
        return 2
    return int(
        args.strict
        and any(hit.severity == "FATAL LEAK" for file in report.files for hit in file.findings)
    )


if __name__ == "__main__":
    sys.exit(main())
