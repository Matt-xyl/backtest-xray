"""Evidence that needs its consumer before it can be classified."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from .flow import Value
from .model import RULES, FileReport, Finding


@dataclass(frozen=True)
class Note:
    detail: str
    fix: str


class Evidence:
    def __init__(self, source: str):
        self.lines = source.splitlines()
        self.findings: dict[tuple[int, int, str], Finding] = {}
        self.tail_reads = {}
        self.used_tails = set()
        self.direct_inputs = set()
        self.reported_labels = set()
        self.shifts: dict[ast.AST, Note] = {}
        self.reductions: dict[ast.AST, Note] = {}
        self.resamples: dict[ast.AST, Note] = {}
        self.label_only: set[ast.AST] = set()
        self.report_only: set[ast.AST] = set()
        self.closed_bins: set[ast.AST] = set()
        self.used_stats: set[ast.AST] = set()
        self.used_bins: set[ast.AST] = set()

    def emit(self, key: str, node: ast.AST, detail: str, fix: str) -> None:
        anchor = node.func if isinstance(node, ast.Call) else node
        if isinstance(anchor, ast.Attribute):
            line = anchor.end_lineno
            offset = anchor.end_col_offset - len(anchor.attr.encode("utf8"))
        else:
            line, offset = anchor.lineno, anchor.col_offset
        source_line = self.lines[line - 1]
        column = len(source_line.encode("utf8")[:offset].decode("utf8", "replace")) + 1
        rule = RULES[key]
        self.findings[line, column, key] = Finding(
            rule.family,
            key,
            rule.severity,
            rule.title,
            line,
            column,
            source_line.strip(),
            detail,
            fix,
        )

    def feature(self, node: ast.AST, val: Value, repair: str) -> None:
        self.used_tails.update(n for n, _ in val.leads if n in self.tail_reads)
        self.direct_inputs.update(n for n, _ in val.leads if n.lineno == node.lineno)
        self.used_stats.update(val.stats)
        self.used_bins.update(val.bins)
        unreported = {
            n
            for n, _ in val.leads
            if n not in self.reported_labels and (n.lineno != node.lineno or n in self.label_only)
        }
        if unreported:
            self.reported_labels.update(unreported)
            origin = min(n.lineno for n in unreported)
            self.emit(
                "label-in-features",
                node,
                f"This input includes a future outcome constructed on line {origin}.",
                repair,
            )

    def label(self, val: Value) -> None:
        self.label_only.update(n for n, _ in val.leads)

    def finish(self, path: str) -> FileReport:
        for site in self.used_tails:
            self.emit(
                "future-index",
                site,
                "A full-history tail row is read at an earlier decision.",
                self.tail_reads[site],
            )
        groups = [
            ("future-shift", self.shifts, self.label_only - self.direct_inputs),
            ("global-statistic", self.reductions, self.report_only - self.used_stats),
            ("early-bin", self.resamples, self.closed_bins - self.used_bins),
        ]
        for key, notes, exempt in groups:
            for node, note in notes.items():
                if node not in exempt:
                    self.emit(key, node, note.detail, note.fix)
        return FileReport(path, tuple(self.findings[k] for k in sorted(self.findings)))
