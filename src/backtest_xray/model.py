"""Public report types, stable rule identifiers and the scoring contract."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Rule:
    family: str
    severity: str
    title: str


RULES = {
    "future-shift": Rule("BX001", "FATAL LEAK", "Future observation shifted into the present"),
    "future-index": Rule("BX001", "FATAL LEAK", "Loop reads a later row"),
    "label-in-features": Rule("BX001", "FATAL LEAK", "Future outcome enters the feature path"),
    "global-fit": Rule("BX002", "FATAL LEAK", "Preprocessor sees beyond the training window"),
    "global-statistic": Rule("BX002", "FATAL LEAK", "Statistic sees the full time axis"),
    "centered-window": Rule("BX003", "FATAL LEAK", "Centered window borrows future bars"),
    "backfill": Rule("BX003", "FATAL LEAK", "Missing history filled from the future"),
    "early-bin": Rule("BX003", "FATAL LEAK", "Bar can be labeled before it is complete"),
    "same-bar": Rule("BX004", "ILLUSION", "Close-derived decision trades its own bar"),
    "costs": Rule("BX005", "SUSPICIOUS", "Trading costs need a second look"),
    "sample-size": Rule("BX005", "SUSPICIOUS", "Short backtest sample"),
    "holdout": Rule("BX005", "SUSPICIOUS", "No chronological holdout visible at this run"),
}

WEIGHTS = {"FATAL LEAK": 30, "ILLUSION": 12, "SUSPICIOUS": 4}
SAMPLE_LIMIT = 100


@dataclass(frozen=True)
class Finding:
    rule_id: str
    check: str
    severity: str
    title: str
    line: int
    column: int
    snippet: str
    message: str
    fix: str


@dataclass(frozen=True)
class FileReport:
    path: str
    findings: tuple[Finding, ...]

    @property
    def score(self) -> int:
        return min(
            100,
            sum(
                WEIGHTS[severity]
                for _, severity in {(f.rule_id, f.severity) for f in self.findings}
            ),
        )


@dataclass(frozen=True)
class ScanError:
    path: str
    message: str
    line: int | None = None
    column: int | None = None


@dataclass
class Report:
    files: list[FileReport]
    errors: list[ScanError]

    @property
    def score(self) -> int:
        return max((file.score for file in self.files), default=0)

    @property
    def count(self) -> int:
        return sum(len(file.findings) for file in self.files)

    @property
    def verdict(self) -> str:
        if not self.files:
            return "No readable Python to score."
        if self.score >= 75:
            return "The crystal ball is doing the heavy lifting."
        if self.score >= 30:
            return "Yesterday would like its tomorrow back."
        if self.score >= 12:
            return "The equity curve owes you an explanation."
        if self.score:
            return "Check the fine print on that Sharpe."
        return "No fingerprints from the rules checked."

    def as_dict(self) -> dict:
        return {
            "schema_version": 1,
            "score": self.score,
            "verdict": self.verdict,
            "finding_count": self.count,
            "files": [
                {"path": f.path, "score": f.score, "findings": [asdict(hit) for hit in f.findings]}
                for f in self.files
            ],
            "errors": [asdict(error) for error in self.errors],
        }
