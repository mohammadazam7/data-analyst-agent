"""Does every number in the answer come from the result?

The guardrails check the query and the result checks look at the rows. Neither looks at
the last step, where a model turns rows into a sentence, and that is where a figure can
appear that no query produced: a total nobody computed, a percentage worked out in the
model's head, a number remembered from somewhere else.

``unsupported_numbers`` reads the numerals in an answer and reports those it cannot
trace. A number is supported when it is

- a value in the result, exactly or rounded to the precision the answer wrote
  (``1,234.5`` supports "1,235");
- a value in the result written with a scale word or suffix: ``98,765.43`` supports
  "98.8 thousand" and "98.8k", and ``2,400,000`` supports "2.4 million" and "2.4M".
  The scale has to be stated: a bare "98.8" is not accepted for 98,765;
- a fraction in the result written as a percentage (``0.153`` supports "15.3%");
- the number of rows in the result;
- a number the question itself contained ("top 5", "since 2024").

Anything else is reported. This is a check on transcription, not on reasoning: a
difference or a ratio the model computed correctly from two cells is still flagged,
because the query did not produce it and nothing here can vouch for it. The remedy is to
ask the query for that number.

Only the rows the model was shown are searched, so an answer about a truncated result
cannot cite a value from a row that was cut.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from numbers import Real

from data_analyst_agent.warehouse import Result

# A numeral with optional thousands separators and decimals, optionally a percentage.
_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def _numerals(text: str) -> list[str]:
    return [match.group(0) for match in _NUMBER.finditer(text)]


def _parse(numeral: str) -> tuple[Decimal, int]:
    """The value and the number of decimal places it was written with."""
    plain = numeral.rstrip("%").replace(",", "")
    places = len(plain.split(".")[1]) if "." in plain else 0
    return Decimal(plain), places


def _matches(written: Decimal, places: int, cell: Decimal) -> bool:
    step = Decimal(1).scaleb(-places)
    try:
        return cell.quantize(step, rounding=ROUND_HALF_UP) == written or (
            # Half-even is what most tools print; accept either rounding of a tie.
            cell.quantize(step) == written
        )
    except InvalidOperation:
        return False


def _cells(result: Result, shown: int) -> list[Decimal]:
    cells: list[Decimal] = []
    for row in result.rows[:shown]:
        for value in row:
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, Real | Decimal):
                try:
                    cell = Decimal(str(value))
                except InvalidOperation:
                    continue
                if cell.is_finite():
                    cells.append(cell)
            elif isinstance(value, str):
                # Numbers inside text cells ("Q3 2025", an order ID) may be quoted too.
                cells += [_parse(n)[0] for n in _numerals(value)]
            else:
                # Dates and times: their parts are what an answer would repeat.
                cells += [_parse(n)[0] for n in _numerals(str(value).replace("-", " "))]
    return cells


# A scale after a numeral: a word after a space, or a suffix attached to the digits.
_SCALE = re.compile(r"\s?(thousand|million|billion)\b|(k|m|bn)\b", re.IGNORECASE)
_SCALES = {
    "thousand": Decimal(1000),
    "k": Decimal(1000),
    "million": Decimal(10**6),
    "m": Decimal(10**6),
    "billion": Decimal(10**9),
    "bn": Decimal(10**9),
}


def _scaled(answer: str) -> list[tuple[str, Decimal | None]]:
    """Each numeral in ``answer`` with the scale stated right after it, if any. The
    numeral is returned with its scale attached ("98.8 thousand") so that a report
    names what the answer actually said."""
    found: list[tuple[str, Decimal | None]] = []
    for match in _NUMBER.finditer(answer):
        numeral = match.group(0)
        scale = None if numeral.endswith("%") else _SCALE.match(answer, match.end())
        if scale is None:
            found.append((numeral, None))
        else:
            unit = (scale.group(1) or scale.group(2)).lower()
            found.append((numeral + scale.group(0), _SCALES[unit]))
    return found


def unsupported_numbers(
    answer: str, result: Result, question: str = "", shown: int = 20
) -> list[str]:
    """The numerals in ``answer`` that cannot be traced, in order, without repeats.

    ``shown`` is how many rows the model saw, which is all an answer may cite.
    """
    cells = _cells(result, shown)
    allowed = {_parse(n)[0] for n in _numerals(question)}
    allowed.add(Decimal(len(result.rows)))
    missing: list[str] = []
    for numeral, scale in _scaled(answer):
        written, places = _parse(numeral.split()[0].rstrip("kKmMbBnN") if scale else numeral)
        candidates = [written, -written] if written >= 0 else [written]
        if scale is not None:
            # Only the scaled reading counts: "98.8 thousand" is a claim about 98,800.
            found = any(_matches(c, places, cell / scale) for c in candidates for cell in cells)
            found = found or written * scale in allowed
            if not found and numeral not in missing:
                missing.append(numeral)
            continue
        if written in allowed or abs(written) in allowed:
            continue
        found = any(_matches(c, places, cell) for c in candidates for cell in cells)
        if not found and numeral.endswith("%"):
            found = any(_matches(c, places, cell * 100) for c in candidates for cell in cells)
        if not found and numeral not in missing:
            missing.append(numeral)
    return missing
