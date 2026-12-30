# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- `analyst trace --question TEXT`: show only questions containing TEXT, case ignored; with
  `--against`, both sets are filtered before they are compared.
- `analyst trace --outcome answered|repaired|failed|unfinished`: show only those runs.
- `analyst trace NEW --against OLD --json`: the comparison as JSON.
- `analyst trace NEW --against OLD --fail-on-worse`: exit status 1 when any question got
  worse, for a CI check.
- `analyst trace NEW --against OLD`: which questions got better or worse between two
  runs, worse first.
- `analyst trace --json`: the totals and every run as one JSON document.
- The answer check follows a stated scale: "98.8 thousand", "98.8k" and "2.4M" are
  traced to the result, and a wrong scale is reported with its unit.
- A flagged answer is rewritten once from the query result alone. The rewrite is used
  only if it passes the number check, and is marked `answer_rewritten`.
- `analyst bench` reports how many answers stated a number the query result does not
  contain, which execution accuracy cannot see.
- Answer check: numerals in an answer that are not in the query result, its row count
  or the question are flagged as `unsupported_number`, traced, and printed by
  `analyst ask`.
- `analyst trace`: reads run traces back and reports answers, repairs, refusals, query
  errors and result warnings per question and in total.
- `analyst bench` records model calls and tokens per question and reports the median
  time per question; with `--price-in` and `--price-out` it reports cost per question
  and per correct answer.

### Fixed
- `analyst bench` reports a missing suite file as an error instead of a traceback, and
  refuses unknown top-level keys in a suite file.
- `analyst bench --out` creates the report's folder before the run, and stops with an
  error before running if it cannot, instead of failing after a long, possibly billed run.
- `analyst ask` and `analyst bench` refuse limits that cannot work, with a usage error:
  `--max-repairs` below 0, `--max-rows` below 1, a `--query-timeout` of 0 or less, and
  negative prices. A negative `--max-repairs` used to give up before the first attempt.
- `analyst trace --outcome` with `--against` was silently ignored; it is now refused with
  a message pointing to `--question`.

## [0.2.0] - 2026-11-27

### Added
- Execution-accuracy scoring: results compared as values, ignoring column names,
  column order and (unless the question asks for one) row order, with a numeric
  tolerance of 1e-6.
- Benchmark suites in TOML, checked on load (every gold query must pass the agent's
  own guardrails), and a first suite of 12 questions over the commerce marts.
- `analyst bench`: asks every question of a suite, scores each answer against its
  gold query and writes a Markdown report with accuracy per tag. `--gold` answers
  with the gold queries to check a suite and the harness.
- A support-bi suite of 12 questions over cloud-support-bi's marts, including type 2
  customer history and the daily backlog.
- `--dbt-manifest` on `ask` and `bench`: model and column descriptions from a dbt
  project's `manifest.json` are put in the prompt next to the tables they describe.
- Result checks: an empty result, an all-null column, a result cut at the row limit
  and repeated rows are flagged, recorded in the trace and passed to the answer so it
  says what is doubtful.

### Fixed
- The answer prompt now includes the question; before, it asked the model to answer
  "the original question" without showing it.

## [0.1.0] - 2026-11-17

### Added
- SQL guardrails: a model-written query must parse as one read-only statement, read only
  from allowed schemas and carry a row limit; file-reading functions are refused.
- A read-only DuckDB warehouse with schema introspection and a query time budget.
- A model provider interface with a scripted provider for tests and a client for any
  OpenAI-compatible chat endpoint, configured from the environment.
- The agent loop: write a query, check it, run it, answer from the result, with a
  bounded repair loop that feeds refusals and errors back, and a JSONL trace per run.
- `analyst ask`, which answers one question against a DuckDB file.
- Project foundation: package layout, CI, contribution and security guides, design doc
  and roadmap.
