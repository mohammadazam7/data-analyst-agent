import datetime as dt
from decimal import Decimal

from data_analyst_agent.citations import unsupported_numbers
from data_analyst_agent.warehouse import Result

RESULT = Result(
    ("region", "orders", "revenue", "late_share", "first_order"),
    (
        ("east", 1204, 98765.4321, 0.153, dt.date(2025, 3, 9)),
        ("west", 87, Decimal("1234.50"), 0.0049, dt.date(2024, 11, 30)),
    ),
    False,
)


def test_values_copied_from_the_result_are_supported() -> None:
    answer = "East had 1,204 orders and 98765.4321 in revenue; west had 87."
    assert unsupported_numbers(answer, RESULT) == []


def test_rounding_to_the_precision_written_is_supported() -> None:
    assert (
        unsupported_numbers("Revenue was 98,765 in the east and 1,234.5 in the west.", RESULT) == []
    )
    assert unsupported_numbers("Revenue was about 98,765.43.", RESULT) == []
    # Rounded to the wrong value, or to a different scale, is not.
    assert unsupported_numbers("Revenue was 98,766.", RESULT) == ["98,766"]
    # A different scale is only accepted when the answer states it.
    assert unsupported_numbers("Revenue was 98.8.", RESULT) == ["98.8"]


def test_a_fraction_may_be_written_as_a_percentage() -> None:
    assert unsupported_numbers("15.3% of eastern orders were late, 0.5% in the west.", RESULT) == []
    assert unsupported_numbers("15% were late.", RESULT) == []
    assert unsupported_numbers("About 16% were late.", RESULT) == ["16%"]


def test_a_figure_the_query_did_not_produce_is_reported_even_when_it_is_right() -> None:
    answer = "East had 1,204 orders and west 87, so 1,291 in total, 14 times more in the east."
    assert unsupported_numbers(answer, RESULT) == ["1,291", "14"]


def test_the_row_count_and_numbers_from_the_question_are_allowed() -> None:
    answer = "Of the top 5 regions asked for, only 2 had any orders since 2024."
    assert unsupported_numbers(answer, RESULT, question="top 5 regions since 2024") == []
    assert unsupported_numbers(answer, RESULT) == ["5"]  # 2024 is in a date cell, 5 is not


def test_dates_and_numbers_inside_text_cells_can_be_cited() -> None:
    result = Result(("label", "day"), (("Q3 2025 plan", dt.date(2025, 3, 9)),), False)
    assert unsupported_numbers("The Q3 2025 plan started on 9 March 2025.", result) == []
    assert unsupported_numbers("It started on 10 March.", result) == ["10"]


def test_only_the_rows_the_model_saw_count() -> None:
    rows = tuple((i, i * 1000 + 7) for i in range(30))
    result = Result(("id", "value"), rows, False)
    assert unsupported_numbers("Row 3 is 3,007.", result) == []
    assert unsupported_numbers("Row 25 is 25,007.", result) == ["25", "25,007"]
    assert unsupported_numbers("Row 25 is 25,007.", result, shown=30) == []
    assert unsupported_numbers("There are 30 rows.", result) == []


def test_negatives_words_and_identifiers_are_handled() -> None:
    result = Result(("delta", "name"), ((-42.5, "sku_19"), (None, "v2")), False)
    assert unsupported_numbers("It fell by 42.5 (that is, -42.5).", result) == []
    # Digits glued to letters are names, not figures, and are not read as numbers.
    assert unsupported_numbers("See sku_19 and v2.", result) == []
    assert unsupported_numbers("No numbers here.", result) == []
    assert unsupported_numbers("It fell by 43.5.", result) == ["43.5"]


def test_each_unsupported_numeral_is_listed_once_in_order() -> None:
    assert unsupported_numbers("7 then 8 then 7 again.", RESULT) == ["7", "8"]


def test_the_agent_flags_an_answer_that_states_a_number_the_query_did_not_return(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import duckdb

    from data_analyst_agent.agent import ask
    from data_analyst_agent.guardrails import Policy
    from data_analyst_agent.providers import ScriptedProvider
    from data_analyst_agent.traces import format_runs, read
    from data_analyst_agent.warehouse import DuckDBWarehouse

    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute("create schema marts")
    con.execute("create table marts.cases as select range as id from range(10)")
    con.close()
    warehouse = DuckDBWarehouse(path, ["marts"])
    policy = Policy.for_schemas(["marts"], max_rows=500)
    count = "```sql\nselect count(*) n from marts.cases\n```"

    said = ScriptedProvider([count, "There are 10 cases."])
    honest = ask("how many?", said, warehouse, policy, tmp_path / "honest.jsonl")
    assert honest.warnings == ()

    trace = tmp_path / "t.jsonl"
    invented = ask(
        "how many?",
        ScriptedProvider([count, "There are 10 cases, up from 8 last year (25% more)."]),
        warehouse,
        policy,
        trace,
    )
    warehouse.close()
    assert [w.code for w in invented.warnings] == ["unsupported_number"]
    assert "8, 25%" in invented.warnings[0].message
    assert invented.answer.startswith("There are 10 cases")  # the answer itself is not altered
    (run,) = read(trace)
    assert run.outcome == "answered" and run.warnings == ("unsupported_number",)
    assert "unsupported_number (1)" in format_runs([run])


def _cases(tmp_path):  # type: ignore[no-untyped-def]
    import duckdb

    from data_analyst_agent.guardrails import Policy
    from data_analyst_agent.warehouse import DuckDBWarehouse

    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute("create schema marts")
    con.execute("create table marts.cases as select range as id from range(10)")
    con.close()
    return DuckDBWarehouse(path, ["marts"]), Policy.for_schemas(["marts"], max_rows=500)


COUNT = "```sql\nselect count(*) n from marts.cases\n```"
INVENTED = "There are 10 cases, up from 8 last year (25% more)."


def test_a_flagged_answer_is_rewritten_once_and_the_rewrite_is_checked(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from data_analyst_agent.agent import ask
    from data_analyst_agent.providers import ScriptedProvider
    from data_analyst_agent.traces import read

    warehouse, policy = _cases(tmp_path)
    provider = ScriptedProvider([COUNT, INVENTED, "There are 10 cases."])
    result = ask("how many?", provider, warehouse, policy, tmp_path / "t.jsonl")
    warehouse.close()
    assert result.answer == "There are 10 cases."
    assert [w.code for w in result.warnings] == ["answer_rewritten"]
    assert "8, 25%" in result.warnings[0].message
    # The model was told exactly what was wrong and shown its own first answer.
    sent = provider.calls[-1]
    assert sent[-2] == {"role": "assistant", "content": INVENTED}
    assert sent[-1]["content"].startswith("Your answer states 8, 25%, which the query result")
    (run,) = read(tmp_path / "t.jsonl")
    assert run.outcome == "answered" and run.warnings == ("answer_rewritten",)
    text = (tmp_path / "t.jsonl").read_text()
    assert text.count('"step": "answer"') == 2 and '"answer_rewrite"' in text


def test_a_rewrite_that_still_invents_leaves_the_first_answer_flagged(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from data_analyst_agent.agent import ask
    from data_analyst_agent.providers import ScriptedProvider

    warehouse, policy = _cases(tmp_path)
    for second in ("There are 10 cases, up from 9.", "   "):
        provider = ScriptedProvider([COUNT, INVENTED, second])
        result = ask("how many?", provider, warehouse, policy, tmp_path / "t.jsonl")
        assert result.answer == INVENTED
        assert [w.code for w in result.warnings] == ["unsupported_number"]
    warehouse.close()


def test_a_clean_answer_costs_no_extra_model_call(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from data_analyst_agent.agent import ask
    from data_analyst_agent.providers import ScriptedProvider

    warehouse, policy = _cases(tmp_path)
    provider = ScriptedProvider([COUNT, "There are 10 cases."])
    result = ask("how many?", provider, warehouse, policy, tmp_path / "t.jsonl")
    warehouse.close()
    assert result.warnings == () and len(provider.calls) == 2


def test_a_stated_scale_is_followed() -> None:
    big = Result(("revenue", "users"), ((2_400_000, 98_765.43), (3_100_000_000, 1_204)), False)
    for answer in (
        "Revenue was 2.4 million from 98.8 thousand users.",
        "Revenue was 2.4M from 98.8k users.",
        "Revenue was 2.4m from 99K users.",
        "The second row is 3.1 billion, or 3.1bn, from 1.2 thousand users.",
    ):
        assert unsupported_numbers(answer, big) == [], answer
    # The scale is part of the claim: the wrong one is reported, with its unit.
    assert unsupported_numbers("Revenue was 2.4 billion.", big) == ["2.4 billion"]
    assert unsupported_numbers("Revenue was 2.5 million.", big) == ["2.5 million"]
    assert unsupported_numbers("About 98.8M users.", big) == ["98.8M"]
    assert unsupported_numbers("It was 2.4 thousand, then 2.4 thousand again.", big) == [
        "2.4 thousand"
    ]


def test_letters_after_a_number_that_are_not_a_scale_are_left_alone() -> None:
    result = Result(("minutes", "meters"), ((5, 12),), False)
    assert unsupported_numbers("It took 5 minutes over 12 meters.", result) == []
    assert unsupported_numbers("It took 5 mins and 12 km.", result) == []
    assert unsupported_numbers("15.3% of 1,204 orders.", RESULT) == []
