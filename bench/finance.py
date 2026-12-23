"""Bounded decimal arithmetic and table operations."""

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from bench.data import Evidence

OPS = {"add", "subtract", "multiply", "divide", "percent_change", "greater",
       "table_sum", "table_average", "table_min", "table_max"}
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
PATTERN = re.compile(rf"(?P<currency>[$€£])?\s*(?P<sign>[+-])?\s*(?P<number>{NUMBER})(?P<percent>\s*%)?")


@dataclass(frozen=True)
class Quantity:
    value: Decimal
    unit: str = "number"


def number(raw: str, heading: str = "") -> Quantity:
    raw = raw.strip().replace("−", "-")
    negative = raw.startswith("(") and raw.endswith(")")
    if negative:
        raw = raw[1:-1].strip()
    if raw.startswith(("-$", "+$", "-€", "+€", "-£", "+£")):
        raw = raw[1] + raw[0] + raw[2:]
    match = PATTERN.fullmatch(raw)
    if not match or len(raw) > 35 or (negative and match["sign"]):
        raise ValueError("Unsupported or missing financial number")
    value = Decimal(match["number"].replace(",", ""))
    if negative or match["sign"] == "-":
        value = -value
    heading = heading.lower()
    currency = {"$": "USD", "€": "EUR", "£": "GBP"}.get(match["currency"])
    if currency is None:
        currency_match = re.search(r"\b(usd|eur|gbp|dollars|euros)\b", heading)
        if currency_match:
            currency = {"dollars": "USD", "euros": "EUR"}.get(
                currency_match[0], currency_match[0].upper(),
            )
    rate = match["percent"] or "%" in heading or "percent" in heading
    if rate:
        if currency:
            raise ValueError("Currency cannot also be a rate")
        return Quantity(value / 100, "ratio")
    unit = currency or "number"
    scale = re.search(r"\b(thousand|million|billion)s?\b", heading)
    if scale:
        # Preserve the displayed financial scale in outputs; prevent mixing unlike scales.
        unit += f"/{scale[1]}"
    return Quantity(value, unit)


def arithmetic(op: str, a: Quantity, b: Quantity) -> Quantity | str:
    if op in {"add", "subtract", "percent_change", "greater"} and a.unit != b.unit:
        raise ValueError("Incompatible units")
    if op in {"divide", "percent_change"} and not b.value:
        raise ValueError("Division by zero")
    if op == "add":
        return Quantity(a.value + b.value, a.unit)
    if op == "subtract":
        return Quantity(a.value - b.value, a.unit)
    if op == "multiply":
        if a.unit not in {"number", "ratio"} and b.unit not in {"number", "ratio"}:
            raise ValueError("Multiplication needs a scalar")
        return Quantity(a.value * b.value, b.unit if a.unit == "number" else a.unit if b.unit == "number" else next(
            (unit for unit in (a.unit, b.unit) if unit != "ratio"), "ratio",
        ))
    if op == "divide":
        if a.unit == b.unit:
            return Quantity(a.value / b.value, "ratio" if a.unit != "number" else "number")
        if b.unit in {"number", "ratio"}:
            return Quantity(a.value / b.value, a.unit)
        raise ValueError("Incompatible division units")
    if op == "percent_change":
        return Quantity((a.value - b.value) / b.value, "ratio")
    if op == "greater":
        return "yes" if a.value > b.value else "no"
    raise ValueError("Unsupported arithmetic operation")


def rendered(answer: Quantity | str) -> str:
    if isinstance(answer, str):
        return answer
    if answer.unit == "ratio":
        return f"{answer.value * 100:.8f}".rstrip("0").rstrip(".") + "%"
    return format(answer.value.normalize(), "f")


def table_data(items: list[Evidence]) -> dict[str, tuple[str, Quantity]]:
    cells = {}
    for item in items:
        if not item.cells:
            continue
        fields = item.text.partition(" | ")[2].split("; ")
        for identifier, field in zip(item.cells, fields, strict=False):
            heading, _, raw = field.partition(" = ")
            try:
                cells[identifier] = (item.id, number(raw, heading))
            except ValueError:
                continue
    return cells


def read_only_cells(items: list[Evidence], row: str) -> list[Quantity]:
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as connection:
        connection.execute("CREATE TABLE cells (source TEXT, value TEXT, unit TEXT)")
        connection.executemany("INSERT INTO cells VALUES (?, ?, ?)", [
            (source, str(value.value), value.unit) for source, value in table_data(items).values()
        ])
        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(
            lambda action, table, *_: sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_SELECT or (action == sqlite3.SQLITE_READ and table == "cells")
            else sqlite3.SQLITE_DENY,
        )
        return [Quantity(Decimal(value), unit) for value, unit in connection.execute(
            "SELECT value, unit FROM cells WHERE source = ?", (row,),
        )]


def aggregate(op: str, quantities: list[Quantity]) -> Quantity:
    if not quantities or len({item.unit for item in quantities}) != 1:
        raise ValueError("Missing or incompatible table values")
    values = [item.value for item in quantities]
    if op == "table_min":
        value = min(values)
    elif op == "table_max":
        value = max(values)
    elif op == "table_sum":
        value = sum(values, Decimal(0))
    elif op == "table_average":
        value = sum(values, Decimal(0)) / len(values)
    else:
        raise ValueError("Unsupported table operation")
    return Quantity(value, quantities[0].unit)


def finqa_program(program: str, table: list[list[str]]) -> Quantity | str:
    """Replay the documented subset of official FinQA's program vocabulary."""
    if len(program) > 1800:
        raise ValueError("Program too long")
    matches = list(re.finditer(r"\s*([a-z_]+)\(([^(),]+),\s*([^(),]+)\)\s*(,|$)", program.lower()))
    if (not matches or len(matches) > 8 or "".join(item[0] for item in matches) != program.lower()
            or matches[-1][4]):
        raise ValueError("Malformed FinQA program")
    values: list[Quantity | str] = []

    def arg(token: str) -> Quantity:
        token = token.strip()
        if re.fullmatch(r"#[0-7]", token):
            index = int(token[1:])
            if index < len(values) and isinstance(values[index], Quantity):
                return values[index]
            raise ValueError("Missing numeric intermediate")
        if token == "const_m1":
            return Quantity(Decimal(-1))
        if token.startswith("const_"):
            token = token[6:].replace("_", ".")
        value = number(token)
        return Quantity(value.value)

    for match in matches:
        op, lhs, rhs, _ = match.groups()
        if op.startswith("table_"):
            rows = [row for row in table[1:] if row[0].strip().lower() == lhs.strip()]
            if len(rows) != 1 or rhs.strip() != "none":
                raise ValueError("Unsupported table reference")
            value = aggregate(op, [Quantity(number(cell).value) for cell in rows[0][1:]])
        elif op == "exp":
            a, b = arg(lhs), arg(rhs)
            if b.value != int(b.value) or abs(b.value) > 8 or abs(a.value) > Decimal("1e12"):
                raise ValueError("Exponent out of range")
            value = Quantity(a.value ** int(b.value))
        else:
            value = arithmetic(op, arg(lhs), arg(rhs))
        values.append(value)
    return values[-1]


def compare_answer(prediction: str | None, reference) -> bool:
    if prediction is None:
        return False
    if isinstance(reference, str) and reference.lower() in {"yes", "no"}:
        return prediction.strip().lower() == reference.lower()
    try:
        value = number(prediction).value
        gold = number(str(reference)).value
        return abs(value - gold) <= max(Decimal("0.00005"), abs(gold) * Decimal("0.000001"))
    except (ValueError, InvalidOperation):
        return False
