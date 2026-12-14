"""Built-in ``sql-exec`` RL environment: in-memory SQLite execution + result-set equivalence.

Stdlib-only (``sqlite3``). Creates a fresh in-memory database per episode, enforces a
SQLite VM step limit via ``set_progress_handler`` to prevent runaway queries, accepts
read-only ``SELECT`` / ``WITH`` queries, and compares result sets against the reference
SQL query (with configurable row-order sensitivity and float tolerance).
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    given_reference,
    strip_think_block,
    task_row,
)

__all__ = [
    "SQLExecEnvironment",
    "SQLOutcome",
    "evaluate_sql",
    "extract_sql_query",
]

_READONLY_PREFIX = re.compile(r"^\s*(?:SELECT|WITH)\b", re.IGNORECASE)
_FORBIDDEN_SQL = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SQLOutcome:
    """Result of executing a candidate SQL query against the task's in-memory database."""

    valid: bool
    matched: bool
    reward: float
    error: str = ""
    rows: tuple[tuple[Any, ...], ...] = ()


def extract_sql_query(completion: str) -> str | None:
    """Extract a SQL query from ``completion`` (preferring ``sql`` fenced blocks)."""
    cleaned = strip_think_block(completion)
    if cleaned is None or not cleaned:
        return None
    fenced = extract_fenced_block(cleaned, languages=("sql", "sqlite"))
    candidate = fenced if fenced is not None else cleaned
    candidate = candidate.strip()
    # Keep only the first statement if multiple semicolon-separated statements appear.
    parts = [part.strip() for part in candidate.split(";") if part.strip()]
    return parts[0] if parts else None


def _normalize_cell(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return round(value, 5)
    if isinstance(value, str):
        return value.strip()
    return value


def _rows_equal(
    actual: Sequence[tuple[Any, ...]],
    expected: Sequence[tuple[Any, ...]],
    *,
    order_sensitive: bool,
) -> bool:
    if len(actual) != len(expected):
        return False
    norm_a = [tuple(_normalize_cell(cell) for cell in row) for row in actual]
    norm_e = [tuple(_normalize_cell(cell) for cell in row) for row in expected]
    if order_sensitive:
        return norm_a == norm_e
    key = lambda row: tuple((type(c).__name__, str(c)) for c in row)  # noqa: E731
    return sorted(norm_a, key=key) == sorted(norm_e, key=key)


def _execute_query(
    conn: sqlite3.Connection,
    sql: str,
    *,
    max_vm_steps: int = 200_000,
) -> tuple[list[tuple[Any, ...]], int]:
    steps = 0

    def _guard() -> int:
        nonlocal steps
        steps += 1000
        return 1 if steps > max_vm_steps else 0

    conn.set_progress_handler(_guard, 1000)
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
        ncols = len(cursor.description) if cursor.description else 0
        return rows, ncols
    finally:
        conn.set_progress_handler(None, 0)


def evaluate_sql(
    candidate_sql: str,
    setup_sql: str,
    expected_sql: str,
    *,
    order_sensitive: bool = False,
    max_vm_steps: int = 200_000,
) -> SQLOutcome:
    """Execute ``candidate_sql`` and ``expected_sql`` in fresh in-memory SQLite DBs."""
    if not candidate_sql or not _READONLY_PREFIX.match(candidate_sql):
        return SQLOutcome(valid=False, matched=False, reward=0.0, error="not a SELECT/WITH query")
    if _FORBIDDEN_SQL.search(candidate_sql):
        return SQLOutcome(valid=False, matched=False, reward=0.0, error="forbidden SQL statement")

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup_sql)
        expected_rows, expected_cols = _execute_query(conn, expected_sql, max_vm_steps=max_vm_steps)
        try:
            actual_rows, actual_cols = _execute_query(conn, candidate_sql, max_vm_steps=max_vm_steps)
        except sqlite3.Error as exc:
            return SQLOutcome(valid=False, matched=False, reward=0.0, error=str(exc))

        if _rows_equal(actual_rows, expected_rows, order_sensitive=order_sensitive):
            return SQLOutcome(
                valid=True,
                matched=True,
                reward=1.0,
                rows=tuple(tuple(r) for r in actual_rows),
            )
        partial = 0.25 if actual_cols == expected_cols else 0.1
        return SQLOutcome(
            valid=True,
            matched=False,
            reward=partial,
            error="result set mismatch",
            rows=tuple(tuple(r) for r in actual_rows),
        )
    finally:
        conn.close()


_SHOP_SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, tier TEXT, city TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER, qty INTEGER, order_month TEXT);
INSERT INTO customers VALUES
  (1, 'Ada', 'gold', 'Boston'),
  (2, 'Bruno', 'silver', 'Austin'),
  (3, 'Clara', 'gold', 'Boston'),
  (4, 'Devon', 'bronze', 'Denver'),
  (5, 'Esha', 'silver', 'Seattle');
INSERT INTO products VALUES
  (10, 'Keyboard', 'hardware', 120.0),
  (11, 'Mouse', 'hardware', 45.0),
  (12, 'Monitor', 'hardware', 310.0),
  (13, 'Notebook', 'office', 12.0),
  (14, 'Lamp', 'office', 60.0);
INSERT INTO orders VALUES
  (100, 1, 10, 2, 'Jan'),
  (101, 1, 12, 1, 'Jan'),
  (102, 2, 11, 3, 'Jan'),
  (103, 3, 13, 5, 'Feb'),
  (104, 3, 14, 2, 'Feb'),
  (105, 4, 11, 1, 'Feb'),
  (106, 1, 13, 4, 'Feb');
"""

_HR_SCHEMA = """
CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT, budget REAL);
CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, salary REAL, hired_year INTEGER);
INSERT INTO departments VALUES
  (1, 'Engineering', 900000),
  (2, 'Design', 350000),
  (3, 'Sales', 500000),
  (4, 'Legal', 250000);
INSERT INTO employees VALUES
  (1, 'Lin', 1, 165000, 2021),
  (2, 'Omar', 1, 142000, 2022),
  (3, 'Priya', 1, 180000, 2020),
  (4, 'Nora', 2, 118000, 2021),
  (5, 'Sam', 2, 124000, 2023),
  (6, 'Tessa', 3, 130000, 2022),
  (7, 'Vic', 3, 110000, 2024);
"""

_SYSTEM_PROMPT = (
    "Write a single valid SQLite SELECT query that answers the user's question against the "
    "described schema. Return your query inside a ```sql ... ``` code block."
)

_STARTER_SQL_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "sql_01",
        "prompt": "Schema: customers(id, name, tier, city). Return the names of all 'gold' tier customers.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT name FROM customers WHERE tier = 'gold'",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_02",
        "prompt": "Schema: products(id, name, category, price). Return product name and price for all 'hardware' items sorted by price descending.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT name, price FROM products WHERE category = 'hardware' ORDER BY price DESC",
        "order_sensitive": True,
    },
    {
        "task_id": "sql_03",
        "prompt": "Schema: products(id, name, category, price). Return each category and the number of products in it.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT category, COUNT(*) FROM products GROUP BY category",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_04",
        "prompt": "Schema: customers(id, name, tier, city), orders(id, customer_id, product_id, qty, order_month). Return each customer name who placed at least one order and their order count.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT c.name, COUNT(o.id) FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.id, c.name",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_05",
        "prompt": "Schema: customers(id, name, tier, city), orders(id, customer_id, product_id, qty, order_month). Return the names of customers who have never placed an order.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT c.name FROM customers c LEFT JOIN orders o ON c.id = o.customer_id WHERE o.id IS NULL",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_06",
        "prompt": "Schema: orders(id, customer_id, product_id, qty, order_month), products(id, name, category, price). Return the total revenue SUM(qty * price) across all orders.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT SUM(o.qty * p.price) FROM orders o JOIN products p ON o.product_id = p.id",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_07",
        "prompt": "Schema: customers(id, name, tier, city), orders(id, customer_id, product_id, qty, order_month), products(id, name, category, price). Return customer name and total spend sorted by total spend descending, top 2 only.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT c.name, SUM(o.qty * p.price) AS spend FROM customers c JOIN orders o ON c.id = o.customer_id JOIN products p ON o.product_id = p.id GROUP BY c.id, c.name ORDER BY spend DESC LIMIT 2",
        "order_sensitive": True,
    },
    {
        "task_id": "sql_08",
        "prompt": "Schema: orders(id, customer_id, product_id, qty, order_month), products(id, name, category, price). Return each product category and total units sold (SUM(qty)) for categories with more than 5 units sold.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT p.category, SUM(o.qty) FROM orders o JOIN products p ON o.product_id = p.id GROUP BY p.category HAVING SUM(o.qty) > 5",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_09",
        "prompt": "Schema: customers(id, name, tier, city). Return distinct cities in alphabetical order.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT DISTINCT city FROM customers ORDER BY city ASC",
        "order_sensitive": True,
    },
    {
        "task_id": "sql_10",
        "prompt": "Schema: orders(id, customer_id, product_id, qty, order_month). Return the count of orders placed in 'Feb'.",
        "setup_sql": _SHOP_SCHEMA,
        "expected_sql": "SELECT COUNT(*) FROM orders WHERE order_month = 'Feb'",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_11",
        "prompt": "Schema: departments(id, name, budget), employees(id, name, dept_id, salary, hired_year). Return each department name and average employee salary (only departments with employees).",
        "setup_sql": _HR_SCHEMA,
        "expected_sql": "SELECT d.name, AVG(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.name",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_12",
        "prompt": "Schema: departments(id, name, budget), employees(id, name, dept_id, salary, hired_year). Return names of departments that currently have zero employees.",
        "setup_sql": _HR_SCHEMA,
        "expected_sql": "SELECT d.name FROM departments d LEFT JOIN employees e ON d.id = e.dept_id WHERE e.id IS NULL",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_13",
        "prompt": "Schema: employees(id, name, dept_id, salary, hired_year). Return the name and salary of the highest-paid employee.",
        "setup_sql": _HR_SCHEMA,
        "expected_sql": "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 1",
        "order_sensitive": True,
    },
    {
        "task_id": "sql_14",
        "prompt": "Schema: employees(id, name, dept_id, salary, hired_year). Return names of employees whose salary is strictly above the overall company average salary.",
        "setup_sql": _HR_SCHEMA,
        "expected_sql": "SELECT name FROM employees WHERE salary > (SELECT AVG(salary) FROM employees)",
        "order_sensitive": False,
    },
    {
        "task_id": "sql_15",
        "prompt": "Schema: departments(id, name, budget), employees(id, name, dept_id, salary, hired_year). Return each department name and headcount (including 0 for empty departments) ordered by department name ascending.",
        "setup_sql": _HR_SCHEMA,
        "expected_sql": "SELECT d.name, COUNT(e.id) FROM departments d LEFT JOIN employees e ON d.id = e.dept_id GROUP BY d.id, d.name ORDER BY d.name ASC",
        "order_sensitive": True,
    },
    {
        "task_id": "sql_16",
        "prompt": "Schema: employees(id, name, dept_id, salary, hired_year). Return hired_year and total salary payroll for years with at least 2 hires.",
        "setup_sql": _HR_SCHEMA,
        "expected_sql": "SELECT hired_year, SUM(salary) FROM employees GROUP BY hired_year HAVING COUNT(*) >= 2",
        "order_sensitive": False,
    },
)


class SQLExecEnvironment(RolloutEnvironment):
    """In-memory SQLite execution + result-set equivalence RL environment."""

    name = "sql-exec"
    title = "SQL Queries"
    description = "In-memory SQLite execution scored by exact result-set equivalence."
    multi_turn = False
    max_turns = 1

    def __init__(self, *, max_vm_steps: int = 200_000) -> None:
        self.max_vm_steps = max_vm_steps

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=row["task_id"],
                prompt=row["prompt"],
                answer=row["expected_sql"],
                metadata={
                    "setup_sql": row["setup_sql"],
                    "expected_sql": row["expected_sql"],
                    "order_sensitive": row["order_sensitive"],
                },
                system_prompt=_SYSTEM_PROMPT,
            )
            for row in _STARTER_SQL_TASKS
        ]

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        query = extract_sql_query(text)
        if query is None:
            return 0.0
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        if isinstance(target, EnvironmentTask):
            setup_sql = str(target.metadata.get("setup_sql", ""))
            expected_sql = str(target.metadata.get("expected_sql") or target.answer or "")
            order_sensitive = bool(target.metadata.get("order_sensitive", False))
        elif isinstance(target, Mapping):
            setup_sql = str(target.get("setup_sql", ""))
            expected_sql = str(target.get("expected_sql") or target.get("answer") or "")
            order_sensitive = bool(target.get("order_sensitive", False))
        else:
            return 0.0
        if not expected_sql:
            return 0.0
        outcome = evaluate_sql(
            query,
            setup_sql,
            expected_sql,
            order_sensitive=order_sensitive,
            max_vm_steps=self.max_vm_steps,
        )
        return outcome.reward

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        """A complete answer the task carries (:func:`given_reference`), else its reference
        query (``expected_sql``, else ``answer``, as :meth:`score` reads it) in the fenced ``sql``
        block this environment asks for. ``None`` when it has neither."""
        row = task_row(task)
        given = given_reference(row)
        if given is not None:
            return given
        query = str(row.get("expected_sql") or row.get("answer") or "").strip()
        return f"```sql\n{query}\n```" if query else None
