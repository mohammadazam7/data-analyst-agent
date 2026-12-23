from pathlib import Path

import duckdb
import pytest

from data_analyst_agent.agent import AgentError, ask
from data_analyst_agent.cli import main
from data_analyst_agent.guardrails import Policy
from data_analyst_agent.providers import ScriptedProvider
from data_analyst_agent.traces import Run, TraceError, format_runs, read
from data_analyst_agent.warehouse import DuckDBWarehouse


@pytest.fixture
def traces(tmp_path: Path) -> Path:
    """Four real runs written by the agent: a clean answer, a repair after a refusal, an
    answer over an empty result, and a failure after the repair budget."""
    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute("create schema marts")
    con.execute(
        "create table marts.cases as select range as id, "
        "case when range % 2 = 0 then 'east' else 'west' end as region from range(10)"
    )
    con.close()
    warehouse = DuckDBWarehouse(path, ["marts"])
    policy = Policy.for_schemas(["marts"], max_rows=500)
    out = tmp_path / "traces"
    out.mkdir()
    count = "```sql\nselect count(*) n from marts.cases\n```"
    secret = "```sql\nselect * from raw.secrets\n```"
    north = "```sql\nselect id from marts.cases where region = 'north'\n```"
    ask("how many cases?", ScriptedProvider([count, "Ten."]), warehouse, policy, out / "a.jsonl")
    ask(
        "how many cases, second try?",
        ScriptedProvider([secret, count, "Ten."]),
        warehouse,
        policy,
        out / "b.jsonl",
    )
    # Two questions in one file, as a benchmark run writes them.
    ask(
        "cases in the north?",
        ScriptedProvider([north, "None."]),
        warehouse,
        policy,
        out / "c.jsonl",
    )
    with pytest.raises(AgentError):
        ask(
            "what is in the raw schema?",
            ScriptedProvider([secret, secret, secret]),
            warehouse,
            policy,
            out / "c.jsonl",
        )
    warehouse.close()
    return out


def test_each_run_is_read_back_with_its_outcome(traces: Path) -> None:
    clean, repaired, empty, failed = read(traces)
    assert (clean.outcome, clean.attempts, clean.rows, clean.setbacks) == ("answered", 1, 1, ())
    assert clean.sql == "select count(*) n from marts.cases" and not clean.repaired

    assert repaired.outcome == "answered" and repaired.repaired and repaired.attempts == 2
    assert [(s.attempt, s.kind) for s in repaired.setbacks] == [(1, "refused")]
    assert "raw" in repaired.setbacks[0].reason
    assert repaired.sql == "select count(*) n from marts.cases"  # the query that was answered from

    assert (empty.source, empty.outcome, empty.rows) == ("c.jsonl", "answered", 0)
    assert empty.warnings == ("empty",)

    assert (failed.source, failed.outcome, failed.attempts) == ("c.jsonl", "failed", 3)
    assert failed.sql is None and failed.rows is None and len(failed.setbacks) == 3
    assert failed.failure == failed.setbacks[-1].reason and not failed.repaired


def test_the_summary_counts_what_the_run_cost(traces: Path) -> None:
    text = format_runs(read(traces))
    lines = text.splitlines()
    assert lines[0] == (
        "4 questions: 3 answered (2 on the first query, 1 after a repair), 1 failed, 0 unfinished"
    )
    assert lines[1] == "7 queries attempted, 4 refused by the guardrails, 0 failed in the warehouse"
    assert lines[2] == "Answers written over a result with a warning: empty (1)"
    assert lines[3] == "Most common reasons a query was lost:" and lines[4].startswith("  4 x ")
    assert "answered: how many cases, second try?" in lines
    assert any(line.startswith("  query 1 refused: ") for line in lines)
    assert "  query 2 returned 1 rows: select count(*) n from marts.cases" in lines
    assert "  warning: empty" in lines and any(line.startswith("  gave up: ") for line in lines)
    assert format_runs(read(traces), details=False).splitlines() == lines[:5]


def test_a_single_file_and_a_trace_that_stops_mid_run(traces: Path, tmp_path: Path) -> None:
    assert [r.question for r in read(traces / "c.jsonl")] == [
        "cases in the north?",
        "what is in the raw schema?",
    ]
    cut = tmp_path / "cut.jsonl"
    cut.write_text("\n".join((traces / "a.jsonl").read_text().splitlines()[:3]) + "\n\n")
    (run,) = read(cut)
    assert (run.outcome, run.attempts, run.sql) == ("unfinished", 1, None)
    assert format_runs([run]).splitlines()[0].endswith("0 failed, 1 unfinished")


def test_files_that_are_not_traces_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TraceError, match="no trace at"):
        read(tmp_path / "missing.jsonl")
    with pytest.raises(TraceError, match=r"no \.jsonl traces"):
        read(tmp_path)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(TraceError, match=r"bad\.jsonl line 1 is not JSON"):
        read(bad)
    bad.write_text('{"answer": 1}\n')
    with pytest.raises(TraceError, match="not a trace step"):
        read(bad)
    bad.write_text('{"step": "ran", "attempt": 1}\n')
    with pytest.raises(TraceError, match="before any question"):
        read(bad)


def test_the_command_prints_the_summary(traces: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["trace", str(traces)]) == 0
    full = capsys.readouterr().out
    assert full.startswith("4 questions: 3 answered") and "gave up: " in full
    assert main(["trace", str(traces), "--totals"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 5
    assert main(["trace", str(traces / "nothing")]) == 1
    assert "analyst: no trace at" in capsys.readouterr().err


def test_the_runs_as_json_match_the_text_summary(
    traces: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from data_analyst_agent.traces import to_json

    document = json.loads(to_json(read(traces)))
    assert document["totals"] == {
        "questions": 4,
        "answered": 3,
        "answered_first_try": 2,
        "repaired": 1,
        "failed": 1,
        "unfinished": 0,
        "queries": 7,
        "refused": 4,
        "query_errors": 0,
        "warnings": {"empty": 1},
    }
    first = document["runs"][1]
    assert first["question"] == "how many cases, second try?"
    assert [s["kind"] for s in first["setbacks"]] == ["refused"]
    assert first["sql"] == "select count(*) n from marts.cases"
    assert document["runs"][3]["failure"] is not None
    assert main(["trace", str(traces), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == document


def _run(question: str, outcome: str, setbacks: int = 0) -> Run:
    from data_analyst_agent.traces import Setback

    lost = tuple(Setback(i + 1, "refused", "raw schema") for i in range(setbacks))
    return Run("t.jsonl", question, outcome, setbacks + 1, None, None, False, lost, (), None)


def test_compare_lists_changed_questions_worse_first() -> None:
    from data_analyst_agent.traces import compare

    before = [_run("a", "answered"), _run("b", "failed"), _run("c", "answered", 1)]
    before += [_run("d", "answered"), _run("gone", "answered")]
    after = [_run("a", "answered", 1), _run("b", "answered"), _run("c", "answered")]
    after += [_run("d", "answered"), _run("new", "failed")]
    assert compare(before, after).splitlines() == [
        "4 questions in both: 1 unchanged, 2 better, 1 worse",
        "  worse   first try -> repaired: a",
        "  better  repaired -> first try: c",
        "  better  failed -> first try: b",
        "1 questions only in the first set, 1 only in the second",
    ]
    with pytest.raises(TraceError, match="at least one run"):
        compare([], after)


def test_the_command_compares_against_earlier_traces(
    traces: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["trace", str(traces), "--against", str(traces)]) == 0
    assert capsys.readouterr().out.startswith("4 questions in both: 4 unchanged, 0 better, 0 worse")


def test_fail_on_worse_gates_a_ci_check(traces: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from data_analyst_agent.traces import comparison

    before = [_run("a", "answered"), _run("b", "answered")]
    assert comparison(before, [_run("a", "failed"), _run("b", "answered")])[1] == 1
    assert comparison(before, before)[1] == 0
    same = ["trace", str(traces), "--against", str(traces), "--fail-on-worse"]
    assert main(same) == 0
    assert main(["trace", str(traces), "--fail-on-worse"]) == 2
    assert "needs --against" in capsys.readouterr().err


def test_the_outcome_filter_keeps_only_matching_runs(
    traces: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    assert main(["trace", str(traces), "--outcome", "failed", "--json"]) == 0
    failed = json.loads(capsys.readouterr().out)
    assert [r["outcome"] for r in failed["runs"]] == ["failed"]
    assert failed["totals"]["questions"] == 1
    assert main(["trace", str(traces), "--outcome", "repaired", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["totals"]["repaired"] == 1
    assert main(["trace", str(traces), "--outcome", "unfinished"]) == 0
    assert capsys.readouterr().out.startswith("no unfinished runs in ")


def test_the_comparison_as_json(traces: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from data_analyst_agent.traces import comparison_json

    before = [_run("a", "answered"), _run("b", "failed"), _run("gone", "answered")]
    after = [_run("a", "answered", 1), _run("b", "answered")]
    data = json.loads(comparison_json(before, after))
    assert (data["in_both"], data["better"], data["worse"], data["only_before"]) == (2, 1, 1, 1)
    assert [(c["question"], c["direction"]) for c in data["changes"]] == [
        ("a", "worse"),
        ("b", "better"),
    ]
    assert main(["trace", str(traces), "--against", str(traces), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["changes"] == []


def test_the_question_filter_matches_text_on_both_sides(
    traces: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    word = "HOW MANY"
    assert main(["trace", str(traces), "--question", word, "--json"]) == 0
    kept = json.loads(capsys.readouterr().out)["runs"]
    assert [r["question"] for r in kept] == ["how many cases?", "how many cases, second try?"]
    assert main(["trace", str(traces), "--question", "no such words"]) == 0
    assert "ask about 'no such words'" in capsys.readouterr().out
    same = ["trace", str(traces), "--against", str(traces), "--question", word, "--json"]
    assert main(same) == 0
    compared = json.loads(capsys.readouterr().out)
    assert compared["in_both"] == len(kept)


def test_outcome_with_against_is_refused(traces: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["trace", str(traces), "--against", str(traces), "--outcome", "failed"]
    assert main(args) == 2
    assert "--question" in capsys.readouterr().err
