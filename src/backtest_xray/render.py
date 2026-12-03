"""Terminal and PR renderers. All scanned text is literal display data."""

from __future__ import annotations

import re

from rich.console import Console
from rich.table import Table
from rich.text import Text

from .model import Report

COLORS = {"FATAL LEAK": "bold red", "ILLUSION": "bold yellow", "SUSPICIOUS": "bold cyan"}


def visible(value):
    return "".join(ch if ch.isprintable() else ascii(ch)[1:-1] for ch in value)


def code(value):
    value = visible(value)
    longest = max((len(s) for s in re.findall(r"`+", value)), default=0)
    fence = "`" * (1 + longest)
    return f"{fence} {value} {fence}"


def terminal(report: Report):
    out = Console(highlight=False, markup=False)
    out.print(Text("backtest-xray", style="bold cyan"))
    out.print(f"Backtest Delusion Score  {report.score}/100", style="bold")
    out.print(report.verdict)
    out.print(
        f"{len(report.files)} files · {report.count} findings · {len(report.errors)} input errors"
    )
    for file in report.files:
        if not file.findings:
            continue
        out.print()
        out.print(Text(visible(file.path), style="bold underline"))
        table = Table.grid(padding=(0, 1), pad_edge=False, expand=True)
        table.add_column(width=11)
        table.add_column(ratio=1, overflow="fold")
        for hit in file.findings:
            table.add_row(
                Text(hit.rule_id, style=COLORS[hit.severity]), Text(hit.title, style="bold")
            )
            table.add_row(
                Text(hit.severity, style=COLORS[hit.severity]),
                Text(f"L{hit.line}:{hit.column}  {visible(hit.snippet)}"),
            )
            table.add_row("", Text(visible(hit.message), style="dim"))
            table.add_row("Fix", Text(visible(hit.fix), style="green"))
        out.print(table)
    for error in report.errors:
        out.print(
            Text(
                f"Input error · {visible(error.path)} · {visible(error.message)}", style="bold red"
            )
        )


def markdown(report: Report) -> str:
    lines = [
        "## Backtest Xray",
        "",
        f"**Backtest Delusion Score {report.score}/100** · {report.verdict}",
        "",
        f"{len(report.files)} files · {report.count} findings · {len(report.errors)} input errors",
    ]
    for file in report.files:
        if file.findings:
            lines.extend(["", f"### {code(file.path)}"])
        for hit in file.findings:
            lines.extend(
                [
                    "",
                    f"- **{hit.severity} · {hit.rule_id}** · {hit.title} (L{hit.line}:{hit.column})",
                    f"  - Source {code(hit.snippet)}",
                    f"  - Evidence {code(hit.message)}",
                    f"  - Fix {code(hit.fix)}",
                ]
            )
    for error in report.errors:
        lines.extend(
            [
                "",
                f"- **Input error** {code(error.path)} (line {error.line or '?'}) · {code(error.message)}",
            ]
        )
    return "\n".join(lines)
