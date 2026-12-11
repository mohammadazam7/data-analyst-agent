"""Read run traces back: what happened to each question, and why attempts were lost.

Every ``analyst ask`` and every benchmark question appends its steps to a JSONL trace. A
benchmark score says how many answers were right. The traces say what the run cost on
the way: which questions needed a second query, whether the first one was refused by the
guardrails or failed in the warehouse, and which answers were written over a result that
raised a warning. ``analyst trace`` prints that for one file or a directory of them.

Only the trace files are read. Nothing is run and no model is called.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


class TraceError(ValueError):
    """A trace file could not be read as a trace."""


@dataclass(frozen=True)
class Setback:
    attempt: int
    kind: str  # "refused" by the guardrails or "query_error" from the warehouse
    reason: str


@dataclass(frozen=True)
class Run:
    """One question, from the first step to an answer or a failure."""

    source: str  # file name the run was read from
    question: str
    outcome: str  # "answered", "failed" or "unfinished" when the trace stops mid-run
    attempts: int
    sql: str | None  # the query the answer was written from
    rows: int | None
    truncated: bool
    setbacks: tuple[Setback, ...]
    warnings: tuple[str, ...]  # codes raised on the result that was answered from
    failure: str | None

    @property
    def repaired(self) -> bool:
        return self.outcome == "answered" and bool(self.setbacks)


def _records(path: Path) -> Iterable[dict[str, object]]:
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                raise TraceError(f"{path.name} line {number} is not JSON: {err.msg}") from None
            if not isinstance(record, dict) or "step" not in record:
                raise TraceError(f"{path.name} line {number} is not a trace step")
            yield record


def _close(source: str, question: str, steps: Sequence[dict[str, object]]) -> Run:
    sql: dict[int, str] = {}
    setbacks: list[Setback] = []
    warnings: tuple[str, ...] = ()
    ran: dict[str, object] | None = None
    outcome, failure = "unfinished", None
    for step in steps:
        kind, attempt = step["step"], int(step.get("attempt", 0))  # type: ignore[call-overload]
        if kind == "attempt":
            sql[attempt] = str(step["sql"])
        elif kind in ("refused", "query_error"):
            setbacks.append(Setback(attempt, str(kind), str(step["reason"])))
        elif kind == "ran":
            ran, warnings = step, ()
        elif kind == "warnings":
            found = step["warnings"]
            warnings = tuple(str(w["code"]) for w in found)  # type: ignore[attr-defined]
        elif kind == "answer_check":
            found = step["warnings"]
            warnings += tuple(str(w["code"]) for w in found)  # type: ignore[attr-defined]
        elif kind == "answer":
            outcome = "answered"
        elif kind == "failed":
            outcome, failure = "failed", str(step["reason"])
    answered_from = int(ran["attempt"]) if ran is not None else None  # type: ignore[call-overload]
    return Run(
        source=source,
        question=question,
        outcome=outcome,
        attempts=max([*sql, *(s.attempt for s in setbacks), answered_from or 0], default=0),
        sql=sql.get(answered_from) if answered_from is not None else None,
        rows=int(ran["row_count"]) if ran is not None else None,  # type: ignore[call-overload]
        truncated=bool(ran["truncated"]) if ran is not None else False,
        setbacks=tuple(setbacks),
        warnings=warnings if outcome == "answered" else (),
        failure=failure,
    )


def read(path: Path) -> list[Run]:
    """Every run in one trace file, or in every ``.jsonl`` file of a directory, in order."""
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
        if not files:
            raise TraceError(f"no .jsonl traces in {path}")
    elif path.exists():
        files = [path]
    else:
        raise TraceError(f"no trace at {path}")
    runs: list[Run] = []
    for file in files:
        question: str | None = None
        steps: list[dict[str, object]] = []
        for record in _records(file):
            if record["step"] == "question":
                if question is not None:
                    runs.append(_close(file.name, question, steps))
                question, steps = str(record["question"]), []
            elif question is None:
                raise TraceError(f"{file.name} has a step before any question")
            else:
                steps.append(record)
        if question is not None:
            runs.append(_close(file.name, question, steps))
    return runs


def _short(text: str, width: int = 100) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def format_runs(runs: Sequence[Run], *, details: bool = True) -> str:
    """Totals first, then what went wrong, then (with ``details``) one block per run."""
    answered = [r for r in runs if r.outcome == "answered"]
    first_try = sum(not r.setbacks for r in answered)
    setbacks = [s for r in runs for s in r.setbacks]
    lines = [
        f"{len(runs)} questions: {len(answered)} answered ({first_try} on the first query, "
        f"{len(answered) - first_try} after a repair), "
        f"{sum(r.outcome == 'failed' for r in runs)} failed, "
        f"{sum(r.outcome == 'unfinished' for r in runs)} unfinished",
        f"{sum(r.attempts for r in runs)} queries attempted, "
        f"{sum(s.kind == 'refused' for s in setbacks)} refused by the guardrails, "
        f"{sum(s.kind == 'query_error' for s in setbacks)} failed in the warehouse",
    ]
    warned = Counter(code for r in answered for code in r.warnings)
    if warned:
        codes = ", ".join(f"{code} ({count})" for code, count in sorted(warned.items()))
        lines.append(f"Answers written over a result with a warning: {codes}")
    reasons = Counter(_short(s.reason, 80) for s in setbacks)
    if reasons:
        lines.append("Most common reasons a query was lost:")
        lines += [f"  {count} x {reason}" for reason, count in reasons.most_common(5)]
    if not details:
        return "\n".join(lines)
    for run in runs:
        lines += ["", f"{run.outcome}: {_short(run.question)}"]
        for setback in run.setbacks:
            what = "refused" if setback.kind == "refused" else "query error"
            lines.append(f"  query {setback.attempt} {what}: {_short(setback.reason)}")
        if run.sql is not None and run.outcome == "answered":
            cut = ", cut at the row limit" if run.truncated else ""
            lines.append(f"  query {run.attempts} returned {run.rows} rows{cut}: {_short(run.sql)}")
        for code in run.warnings:
            lines.append(f"  warning: {code}")
        if run.failure is not None:
            lines.append(f"  gave up: {_short(run.failure)}")
    return "\n".join(lines)


def to_json(runs: Sequence[Run]) -> str:
    """The runs as one JSON document: totals, then one object per question.

    The text summary is for a person; this is for a dashboard or a CI step that fails
    when the share of repaired answers grows.
    """
    answered = [r for r in runs if r.outcome == "answered"]
    totals = {
        "questions": len(runs),
        "answered": len(answered),
        "answered_first_try": sum(not r.setbacks for r in answered),
        "repaired": sum(r.repaired for r in runs),
        "failed": sum(r.outcome == "failed" for r in runs),
        "unfinished": sum(r.outcome == "unfinished" for r in runs),
        "queries": sum(r.attempts for r in runs),
        "refused": sum(s.kind == "refused" for r in runs for s in r.setbacks),
        "query_errors": sum(s.kind == "query_error" for r in runs for s in r.setbacks),
        "warnings": dict(sorted(Counter(c for r in answered for c in r.warnings).items())),
    }
    return json.dumps(
        {
            "totals": totals,
            "runs": [
                {
                    "source": r.source,
                    "question": r.question,
                    "outcome": r.outcome,
                    "attempts": r.attempts,
                    "sql": r.sql,
                    "rows": r.rows,
                    "truncated": r.truncated,
                    "setbacks": [
                        {"attempt": s.attempt, "kind": s.kind, "reason": s.reason}
                        for s in r.setbacks
                    ],
                    "warnings": list(r.warnings),
                    "failure": r.failure,
                }
                for r in runs
            ],
        },
        indent=2,
    )


def _state(run: Run) -> str:
    if run.outcome != "answered":
        return run.outcome
    return "repaired" if run.setbacks else "first try"


def compare(before: Sequence[Run], after: Sequence[Run]) -> str:
    """The comparison as text; see ``comparison``."""
    return comparison(before, after)[0]


def comparison(before: Sequence[Run], after: Sequence[Run]) -> tuple[str, int]:
    """What changed between two sets of runs of the same questions, and how many
    questions got worse.

    Runs are matched by question text; when a question was asked more than once in a
    set, its last run counts. Each question is in one of four states (answered on the
    first try, answered after a repair, failed, unfinished), and only questions whose
    state changed are listed, worse ones first, so a prompt or model change that fixes
    three questions and breaks one shows the broken one at the top. Questions in only
    one of the sets are counted at the end.
    """
    if not before or not after:
        raise TraceError("both sets need at least one run to compare")
    rank = {"first try": 0, "repaired": 1, "unfinished": 2, "failed": 3}
    old = {r.question: r for r in before}
    new = {r.question: r for r in after}
    shared = [q for q in new if q in old]
    changes = []
    for question in shared:
        was, now = _state(old[question]), _state(new[question])
        if was != now:
            changes.append((rank[now] - rank[was], was, now, question))
    worse = sum(delta > 0 for delta, *_ in changes)
    lines = [
        f"{len(shared)} questions in both: {len(shared) - len(changes)} unchanged, "
        f"{len(changes) - worse} better, {worse} worse"
    ]
    for delta, was, now, question in sorted(changes, key=lambda c: (-c[0], c[3])):
        label = "worse " if delta > 0 else "better"
        lines.append(f"  {label}  {was} -> {now}: {_short(question)}")
    gone = sum(q not in new for q in old)
    added = sum(q not in old for q in new)
    if gone or added:
        lines.append(f"{gone} questions only in the first set, {added} only in the second")
    return "\n".join(lines), worse


def comparison_json(before: Sequence[Run], after: Sequence[Run]) -> str:
    """The same comparison as JSON: counts, then one entry per changed question with
    its state in each set, worse ones first, for a dashboard or a CI check."""
    if not before or not after:
        raise TraceError("both sets need at least one run to compare")
    rank = {"first try": 0, "repaired": 1, "unfinished": 2, "failed": 3}
    old = {r.question: r for r in before}
    new = {r.question: r for r in after}
    shared = [q for q in new if q in old]
    changes = []
    for question in shared:
        was, now = _state(old[question]), _state(new[question])
        if was != now:
            changes.append(
                {
                    "question": question,
                    "before": was,
                    "after": now,
                    "direction": "worse" if rank[now] > rank[was] else "better",
                    "_delta": rank[now] - rank[was],
                }
            )
    changes.sort(key=lambda c: (-int(c["_delta"]), str(c["question"])))
    for change in changes:
        del change["_delta"]
    worse = sum(c["direction"] == "worse" for c in changes)
    return json.dumps(
        {
            "in_both": len(shared),
            "unchanged": len(shared) - len(changes),
            "better": len(changes) - worse,
            "worse": worse,
            "only_before": sum(q not in new for q in old),
            "only_after": sum(q not in old for q in new),
            "changes": changes,
        },
        indent=2,
    )
