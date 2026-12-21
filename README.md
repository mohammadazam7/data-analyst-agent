# data-analyst-agent

An open-source AI agent that answers business questions on your data warehouse. Ask "Which
products drove the drop in on-time deliveries last quarter?" and it finds the right tables,
writes SQL, runs it read-only, checks the result, and explains the answer with the query
it used, so you can verify every number.

> **Status:** the core loop works on DuckDB: guardrails, a read-only warehouse, a provider
> interface and `analyst ask` are built and tested, and `analyst bench` scores the agent
> on a question suite, with dbt model and column descriptions in the prompt when a
> manifest is given, and results are checked for warning signs before the answer is
> written. Metric layers come next. No model accuracy
> figure appears here until the benchmark has produced it.

## Why another text-to-SQL tool

Text-to-SQL demos look good on clean, single-table examples. Real warehouses are where
they fail: dozens of models with similar names, metrics with precise business definitions,
type 2 dimensions, timestamps in mixed time zones. A wrong answer that looks right is worse
than no answer. This project is built around that:

- **It knows your definitions.** It reads dbt docs and a metric layer (for example a
  `metrics.yml`) before writing SQL, so "SLA attainment" means what your team means.
- **It checks itself.** Every result goes through sanity checks (row counts, nulls,
  reconciliation against known totals) and the agent revises the query when a check fails.
- **It cannot change your data.** Read-only credentials, every statement parsed and
  refused unless it is a single `SELECT`, row and cost budgets, timeouts.
- **It is measured.** A public benchmark of realistic questions over real dbt warehouses,
  with gold queries, scored by execution accuracy, published per model and per release.
- **It runs with the model you choose.** Hosted APIs or a local open model through an
  OpenAI-compatible endpoint, with no code changes.

## How it works

```mermaid
flowchart LR
    Q[Question] --> P[Plan<br/>which tables, metrics,<br/>filters, grain]
    C[(Catalog<br/>schema, dbt docs,<br/>metric layer)] --> P
    P --> W[Write SQL]
    W --> G{Guardrails<br/>read-only, budget,<br/>allowed schemas}
    G -- refused --> W
    G -- ok --> X[(Warehouse<br/>DuckDB, BigQuery,<br/>Postgres)]
    X --> V{Checks<br/>shape, nulls,<br/>reconciliation}
    V -- fails --> W
    V -- passes --> A[Answer<br/>numbers, chart,<br/>SQL, caveats]
```

Every step is traced, so a run can be replayed and audited: the plan, each query, each
check and why it passed or failed.

## Interfaces

```bash
pip install -e .                           # not published to PyPI yet
export ANALYST_BASE_URL=http://localhost:11434/v1 ANALYST_MODEL=<model>   # any OpenAI-compatible endpoint
analyst ask "What was SLA attainment by tier last month?" \
  --warehouse duckdb:///support.duckdb --schema marts      # works today
analyst bench benchmarks/support-bi/questions.toml \
  --warehouse duckdb:///support.duckdb                     # works today
analyst trace .analyst/traces              # works today: what each run cost on the way
analyst trace .analyst/traces --json       # the same as JSON, for a dashboard or a CI check
analyst trace .analyst/traces --outcome failed   # only the questions that failed
analyst trace .analyst/traces --question refund  # only questions that mention refunds
analyst trace new/ --against old/          # which questions got better or worse
analyst mcp                                # planned, M3: serve the agent to other agents
```

## Benchmark

The benchmark uses warehouses built by two companion projects, so the questions sit on
realistic, tested dbt models rather than toy tables:

| Suite | Warehouse | What makes it hard |
|---|---|---|
| support-bi | [cloud-support-bi](https://github.com/mohammadazam7/cloud-support-bi) | type 2 customer tiers, SLA targets by priority and tier, additive metric components |
| commerce | [ecommerce-data-ai-platform](https://github.com/mohammadazam7/ecommerce-data-ai-platform) | nine source tables, per-order customer ids, out-of-order milestones, Portuguese category names |

Each question has a gold query; an answer counts as correct when its result matches the
gold result, with column names, column order and (unless the question asks for an
order) row order ignored. There are two suites of 12 questions so far,
[commerce](benchmarks/commerce) and [support-bi](benchmarks/support-bi).

```bash
# check the suite and the harness: answering with the gold queries must score 12 of 12
analyst bench benchmarks/commerce/questions.toml --warehouse duckdb:///commerce.duckdb --gold
# score a model behind any OpenAI-compatible endpoint
ANALYST_BASE_URL=http://localhost:8080/v1 ANALYST_MODEL=my-model \
  analyst bench benchmarks/commerce/questions.toml --warehouse duckdb:///commerce.duckdb \
  --out results.md --hardware "what it ran on"
```

The report gives, for every question, the attempts, model calls, tokens and seconds it
took. With `--price-in` and `--price-out` (USD per million tokens) it also gives the cost
per question and the cost per correct answer, which is the figure that compares two
models fairly: a wrong answer costs as much as a right one.

The last step, where the model turns rows into a sentence, is checked too. Every numeral
in the answer must be a value in the result (exactly, rounded to the precision written,
with a stated scale such as "98.8 thousand" or "2.4M", or a fraction written as a
percentage), the row count, or a number from the question.
Anything else is flagged on the answer as `unsupported_number` and recorded in the
trace: "10 cases, up from 8 last year (25% more)" over a result that holds only the 10
is flagged for 8 and 25%. The check is on transcription, not reasoning, so a total the
model added up correctly is flagged as well; the remedy is to ask the query for it.
A flagged answer gets one rewrite: the model is shown its own answer and the
numbers that could not be traced, and asked to answer again using only what the query
returned. The rewrite replaces the answer only if it passes the same check, and the
answer is then marked `answer_rewritten`; otherwise the first answer stands, flagged.
An answer that passes the first time costs no extra model call. `analyst bench` counts these per suite, next to execution
accuracy, because accuracy grades the rows a query returned and cannot see a figure
invented in the sentence written from them.

A score says how many answers were right. `analyst trace` reads the JSONL traces of a
run back and says what happened on the way, without running anything:

```text
4 questions: 3 answered (2 on the first query, 1 after a repair), 1 failed, 0 unfinished
7 queries attempted, 4 refused by the guardrails, 0 failed in the warehouse
Answers written over a result with a warning: empty (1)
Most common reasons a query was lost:
  4 x schema raw is not one of the allowed schemas

answered: how many cases, second try?
  query 1 refused: schema raw is not one of the allowed schemas
  query 2 returned 1 rows: select count(*) n from marts.cases

answered: cases in the north?
  query 1 returned 0 rows: select id from marts.cases where region = 'north'
  warning: empty
...
```

with one block per question: each lost query and why, the query the answer was written
from, and any warning raised on its result. This example is four scripted runs from the
tests, not a model's results.

`analyst trace NEW --against OLD` compares two runs of the same questions, matched by
question text, after a prompt or model change. Each question is answered on the first
try, answered after a repair, failed or unfinished, and only the ones whose state moved
are listed, worse first:

```text
4 questions in both: 1 unchanged, 2 better, 1 worse
  worse   first try -> repaired: a
  better  repaired -> first try: c
  better  failed -> first try: b
1 questions only in the first set, 1 only in the second
```

This is the output of a test on made-up runs.

Add `--fail-on-worse` and the command exits with status 1 when any question got worse,
so a CI job that reruns the benchmark after a prompt change can block the merge.
With `--json` the comparison comes out as counts plus one entry per changed question
(its state before and after, and whether it got better or worse), for a dashboard.

The gold run scores 12 of 12 on each suite's warehouse, which checks the suites and
the harness, not any model. No model has been scored yet; results
will be reported by model, with latency per question, once they have been measured.

## Documentation

- [Design doc](docs/design.md): goals, non-goals, design, alternatives, safety, testing plan
- [Roadmap](docs/ROADMAP.md): milestones and dates

## Development

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT
