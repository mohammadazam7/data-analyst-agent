from pathlib import Path

import duckdb
import pytest

from data_analyst_agent import cli
from data_analyst_agent.bench import (
    GoldProvider,
    Suite,
    SuiteError,
    format_results,
    load_suite,
    parse_suite,
    run_suite,
)
from data_analyst_agent.providers import ScriptedProvider
from data_analyst_agent.warehouse import DuckDBWarehouse

SUITES = Path(__file__).resolve().parents[1] / "benchmarks"


def _suite(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "name": "t",
        "schemas": ["marts"],
        "question": [{"id": "q1", "question": "How many?", "gold": "select 1 from marts.t"}],
    }
    data.update(overrides)
    return data


def test_the_commerce_suite_loads_and_every_gold_query_passes_the_guardrails() -> None:
    suite = load_suite(SUITES / "commerce" / "questions.toml")
    assert suite.name == "commerce"
    assert suite.schemas == ("marts",)
    assert len(suite.questions) == 12
    assert len({q.id for q in suite.questions}) == 12
    assert all(q.gold.lower().startswith("select") for q in suite.questions)


def test_the_support_bi_suite_loads() -> None:
    suite = load_suite(SUITES / "support-bi" / "questions.toml")
    assert suite.name == "support-bi"
    assert len(suite.questions) == 12


def test_defaults_for_tags_and_order() -> None:
    [q] = parse_suite(_suite()).questions
    assert (q.tags, q.ordered) == ((), False)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": ""}, "needs a name"),
        ({"schemas": []}, "schemas"),
        ({"question": []}, "no \\[\\[question\\]\\]"),
        ({"question": [{"id": "q1", "question": "x"}]}, "'gold'"),
        ({"question": [{"id": "q1", "question": "x", "gold": "select 1", "level": 2}]}, "unknown"),
        (
            {"question": [{"id": "q1", "question": "x", "gold": "select 1", "ordered": "yes"}]},
            "ordered",
        ),
        (
            {"question": [{"id": "a", "question": "x", "gold": "select 1"}] * 2},
            "duplicate question ids",
        ),
        (
            {"question": [{"id": "q1", "question": "x", "gold": "delete from marts.t"}]},
            "gold query of q1 is refused",
        ),
        (
            {"question": [{"id": "q1", "question": "x", "gold": "select * from raw.t"}]},
            "gold query of q1 is refused",
        ),
    ],
)
def test_bad_suites_are_refused(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(SuiteError, match=message):
        parse_suite(_suite(**overrides))


def test_a_file_that_is_not_toml_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "q.toml"
    path.write_text("name = ")
    with pytest.raises(SuiteError, match=r"q\.toml"):
        load_suite(path)


# Running suites against a small warehouse.

SMALL_SUITE = """
name = "small"
schemas = ["marts"]

[[question]]
id = "s1"
tags = ["count"]
question = "How many orders are there?"
gold = "select count(*) from marts.orders"

[[question]]
id = "s2"
tags = ["group"]
question = "How many orders are there per state?"
gold = "select state, count(*) from marts.orders group by state"

[[question]]
id = "s3"
tags = ["group", "order"]
question = "List the states by number of orders, most first."
gold = "select state from marts.orders group by state order by count(*) desc"
ordered = true
"""


@pytest.fixture
def warehouse_file(tmp_path: Path) -> Path:
    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute("create schema marts")
    con.execute(
        "create table marts.orders as select * from (values "
        "(1, 'SP'), (2, 'SP'), (3, 'SP'), (4, 'RJ'), (5, 'RJ'), (6, 'MG')) t(id, state)"
    )
    con.close()
    return path


@pytest.fixture
def small_suite(tmp_path: Path) -> Path:
    path = tmp_path / "small.toml"
    path.write_text(SMALL_SUITE)
    return path


def test_the_gold_provider_scores_every_question(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    result = run_suite(suite, GoldProvider(suite), warehouse, tmp_path)
    assert result.accuracy == 1.0
    assert [r.attempts for r in result.results] == [1, 1, 1]
    assert (tmp_path / "small-s1.jsonl").exists()


def test_wrong_answers_and_failures_are_scored_with_reasons(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    ticks = iter(range(100))
    provider = ScriptedProvider(
        [
            # s1: counts distinct states instead of orders
            "```sql\nselect count(distinct state) from marts.orders\n```",
            "There are 3.",
            # s2: right answer, columns the other way round and named
            "```sql\nselect count(*) as n, state from marts.orders group by state\n```",
            "Per state.",
            # s3: the right states in the wrong order; then nothing left for repairs
            "```sql\nselect state from marts.orders group by state order by count(*)\n```",
            "Ascending.",
        ]
    )
    result = run_suite(suite, provider, warehouse, tmp_path, clock=lambda: float(next(ticks)))
    by_id = {r.id: r for r in result.results}
    assert (by_id["s1"].correct, by_id["s1"].reason) == (False, "different values")
    assert (by_id["s2"].correct, by_id["s2"].reason) == (True, "same values")
    assert by_id["s3"].correct is False
    assert result.by_tag() == {"count": (0, 1), "group": (1, 2), "order": (0, 1)}
    assert all(r.seconds == 1.0 for r in result.results)


def test_a_provider_failure_is_a_wrong_answer_not_a_crash(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    result = run_suite(suite, ScriptedProvider([]), warehouse, tmp_path)
    assert result.accuracy == 0.0
    assert all(r.reason.startswith("no answer:") for r in result.results)


def test_the_report_states_accuracy_tags_and_hardware(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    result = run_suite(suite, GoldProvider(suite), warehouse, tmp_path)
    text = format_results(result, model="gold queries", hardware="2 vCPUs")
    assert text.startswith("# small suite: gold queries\n")
    assert "Execution accuracy: **3 of 3** (100%). 2 vCPUs." in text
    assert "| group | 2 of 2 |" in text


def test_bench_command_with_gold_queries(
    warehouse_file: Path,
    small_suite: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "reports" / "dec" / "results.md"  # folders that do not exist yet
    status = cli.main(
        [
            "bench",
            str(small_suite),
            "--warehouse",
            f"duckdb:///{warehouse_file}",
            "--gold",
            "--trace-dir",
            str(tmp_path / "traces"),
            "--out",
            str(out),
        ]
    )
    assert status == 0
    assert "**3 of 3**" in capsys.readouterr().out
    assert "**3 of 3**" in out.read_text()


def test_bench_command_reports_a_bad_suite(
    tmp_path: Path, warehouse_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "x"\nschemas = []\n')
    status = cli.main(["bench", str(bad), "--warehouse", f"duckdb:///{warehouse_file}", "--gold"])
    assert status == 1
    assert "schemas" in capsys.readouterr().err


class _Metered:
    """The gold provider, reporting tokens the way a real endpoint would."""

    def __init__(self, suite: Suite) -> None:
        from data_analyst_agent.providers import Usage

        self._inner = GoldProvider(suite)
        self.usage = Usage()

    def complete(self, messages: object) -> str:
        self.usage.calls += 1
        self.usage.input_tokens += 1000
        self.usage.output_tokens += 50
        return self._inner.complete(messages)  # type: ignore[arg-type]


def test_each_question_records_the_calls_and_tokens_it_took(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    result = run_suite(suite, _Metered(suite), warehouse, tmp_path)
    # One call for the query and one for the answer, per question.
    assert [(r.model_calls, r.input_tokens, r.output_tokens) for r in result.results] == [
        (2, 2000, 100)
    ] * 3
    assert (result.input_tokens, result.output_tokens) == (6000, 300)


def test_a_failed_question_still_shows_what_it_spent(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    # Three unusable replies exhaust the repair budget for the first question.
    provider = ScriptedProvider(["no sql here"] * 3)
    result = run_suite(suite, provider, warehouse, tmp_path)
    assert result.results[0].correct is False and result.results[0].model_calls == 3
    assert result.results[1].model_calls == 0  # nothing left to ask with


def test_the_report_gives_time_tokens_and_cost_per_correct_answer(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    from data_analyst_agent.bench import Prices

    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    ticks = iter(range(100))
    result = run_suite(
        suite, _Metered(suite), warehouse, tmp_path, clock=lambda: float(next(ticks))
    )
    plain = format_results(result, model="m", hardware="2 vCPUs")
    assert "Median time per question: 1.00 s." in plain
    assert "Tokens: 6,000 in and 300 out (2,100 per question)." in plain
    assert "USD" not in plain
    assert (
        "| Question | Result | Attempts | Model calls | Tokens in | Tokens out | Seconds | Why |"
        in plain
    )

    priced = format_results(result, model="m", hardware="2 vCPUs", prices=Prices(3.0, 15.0))
    # 6,000 * 3 + 300 * 15 = 22,500 millionths of a dollar.
    assert "Cost at 3 USD in and 15 USD out per million tokens: 0.0225 USD, " in priced
    assert "0.0075 USD per correct answer." in priced
    assert "| s1 | correct | 1 | 2 | 2,000 | 100 | 1.00 | 0.0075 | same values |" in priced


def test_a_provider_that_reports_no_tokens_gets_no_cost(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    from data_analyst_agent.bench import Prices

    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    result = run_suite(suite, GoldProvider(suite), warehouse, tmp_path)
    text = format_results(result, model="gold", hardware="x", prices=Prices(3.0, 15.0))
    assert "Tokens: the provider reported none." in text and "USD" not in text
    with pytest.raises(SuiteError, match="prices cannot be negative"):
        Prices(-1.0, 2.0)


def test_bench_command_needs_both_prices_or_neither(
    warehouse_file: Path, small_suite: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ["bench", str(small_suite), "--warehouse", f"duckdb:///{warehouse_file}", "--gold"]
    base += ["--trace-dir", str(tmp_path / "traces")]
    assert cli.main([*base, "--price-in", "3"]) != 0
    assert "both --price-in and --price-out" in capsys.readouterr().err
    assert cli.main([*base, "--price-in", "3", "--price-out", "15"]) == 0


class _Embellishing:
    """Writes the gold query, then an answer that invents a figure for one question."""

    def __init__(self, suite: Suite, invent_for: str) -> None:
        self._inner = GoldProvider(suite)
        self._invent_for = invent_for
        self._last = ""

    def complete(self, messages: object) -> str:
        if messages[-1]["content"].startswith("Your answer states"):  # type: ignore[index]
            return "Still up 987654 on last year."  # asked to rewrite, it invents again
        reply = self._inner.complete(messages)  # type: ignore[arg-type]
        if reply.startswith("```sql"):
            self._last = next(m["content"] for m in messages if m["role"] == "user")  # type: ignore[attr-defined]
            return reply
        return "Up 987654 on last year." if self._last == self._invent_for else reply


def test_a_correct_query_with_an_invented_figure_in_the_answer_is_counted(
    warehouse_file: Path, small_suite: Path, tmp_path: Path
) -> None:
    suite = load_suite(small_suite)
    warehouse = DuckDBWarehouse(warehouse_file, suite.schemas)
    first = suite.questions[0]
    result = run_suite(suite, _Embellishing(suite, first.question), warehouse, tmp_path)
    # The rows are right, so execution accuracy does not notice.
    assert result.accuracy == 1.0
    assert [r.answer_flags for r in result.results] == [("unsupported_number",), (), ()]
    text = format_results(result, model="embellishing", hardware="2 vCPUs")
    assert (
        f"Answers stating a number the query result does not contain: 1 of 3 ({first.id})." in text
    )
    (tmp_path / "clean").mkdir()
    clean = run_suite(suite, GoldProvider(suite), warehouse, tmp_path / "clean")
    assert "does not contain: 0 of 3." in format_results(clean, model="gold", hardware="2 vCPUs")


def test_bench_refuses_an_out_path_it_cannot_create_before_running(
    small_suite: Path, warehouse_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    status = cli.main(
        [
            "bench",
            str(small_suite),
            "--warehouse",
            f"duckdb:///{warehouse_file}",
            "--gold",
            "--trace-dir",
            str(tmp_path / "traces"),
            "--out",
            str(blocker / "results.md"),
        ]
    )
    assert status == 1
    captured = capsys.readouterr()
    assert "cannot write the report" in captured.err
    assert captured.out == ""  # it stopped before running the benchmark


def test_a_missing_suite_file_or_unknown_key_is_a_suite_error(tmp_path: Path) -> None:
    with pytest.raises(SuiteError, match="No such file"):
        load_suite(tmp_path / "nope.toml")
    f = tmp_path / "s.toml"
    f.write_text(
        'name = "x"\nschemas = ["shop"]\ndescripton = "typo"\n'
        '[[question]]\nid = "a"\nquestion = "q"\ngold = "select 1"\n'
    )
    with pytest.raises(SuiteError, match=r"unknown keys \['descripton'\]"):
        load_suite(f)
