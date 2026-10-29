import logging
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from expf.core import assign_splits
from expf.datasets import write_jsonl

logger = logging.getLogger(__name__)

SPLIT_SEED = 1
# The plan's "Tuning data": the 10 questions per test set of the idea's RQ5,
# which are also the only ones the pilot runs on.
TEST_SET_TUNING = 10


class Column(TypedDict):
    """One column of a table, as R1 shows it."""

    name: str
    type: str


class ForeignKey(TypedDict):
    """A declared foreign key; `ref_table` is a table id of the same source."""

    columns: list[str]
    ref_table: str
    ref_columns: list[str]


class Table(TypedDict):
    """One candidate table, written to `tables.jsonl`."""

    id: str
    db: str
    name: str
    columns: list[Column]
    primary_key: list[str]
    foreign_keys: list[ForeignKey]


class Question(TypedDict):
    """One question, written to `questions.jsonl`.

    `gold_tables` and `db` are for scoring and analysis only: neither may
    reach a linker's input.
    """

    id: str
    question: str
    pool: list[str]
    gold_tables: list[str]
    db: str
    split: NotRequired[str]


class ItemDropped(Exception):
    """A raw item that cannot become a record; the message is the reason."""


class LinkingDataError(ValueError):
    """A written record breaks the format: a preparer bug, not a data issue."""


def table_id(db: str, name: str) -> str:
    """Build the id of a table, unique across a pooled source.

    Args:
        db: The table's database.
        name: The table's name, as declared.

    Returns:
        `<db>.<name>`.
    """
    return f"{db}.{name}"


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_sqlite_tables(path: Path, db: str) -> tuple[list[Table], list[str]]:
    """Read the R1 schema of every table and view of a SQLite database.

    Views are candidates too: Spider 2.0's own schema metadata lists them as
    tables, and its gold names one. Columns, declared types and the primary
    key come from `PRAGMA table_info`; foreign keys from
    `PRAGMA foreign_key_list`. Left out and reported: a view whose definition
    does not compile (it cannot be queried), and a foreign key whose target is
    missing or that points at an implicit primary key the target lacks.

    Args:
        path: The `.sqlite` file, opened read-only.
        db: The database name the table ids use.

    Returns:
        The tables and views sorted by name, and one line per view or foreign
        key left out, with its reason.
    """
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        primary_keys: dict[str, list[str]] = {}
        columns: dict[str, list[Column]] = {}
        dropped: list[str] = []
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall():
            try:
                info = conn.execute(f"PRAGMA table_info({_quoted(name)})").fetchall()
            except sqlite3.OperationalError as exc:
                dropped.append(f"{db}.{name}: definition does not compile ({exc})")
                continue
            columns[name] = [{"name": row[1], "type": row[2]} for row in info]
            primary_keys[name] = [
                row[1] for row in sorted(info, key=lambda row: row[5]) if row[5] > 0
            ]
        names = list(columns)
        by_lower = {name.lower(): name for name in names}
        tables: list[Table] = []
        for name in names:
            grouped: dict[int, list[tuple]] = defaultdict(list)
            for row in conn.execute(f"PRAGMA foreign_key_list({_quoted(name)})"):
                grouped[row[0]].append(row)
            foreign_keys: list[ForeignKey] = []
            for rows in grouped.values():
                rows.sort(key=lambda row: row[1])
                target = by_lower.get(rows[0][2].lower())
                if target is None:
                    dropped.append(f"{db}.{name}: foreign key to missing {rows[0][2]}")
                    continue
                ref_columns = [row[4] for row in rows]
                if any(column is None for column in ref_columns):
                    ref_columns = primary_keys[target]
                if len(ref_columns) != len(rows):
                    dropped.append(
                        f"{db}.{name}: foreign key to {target} without its columns"
                    )
                    continue
                foreign_keys.append(
                    {
                        "columns": [row[3] for row in rows],
                        "ref_table": table_id(db, target),
                        "ref_columns": ref_columns,
                    }
                )
            tables.append(
                {
                    "id": table_id(db, name),
                    "db": db,
                    "name": name,
                    "columns": columns[name],
                    "primary_key": primary_keys[name],
                    "foreign_keys": foreign_keys,
                }
            )
    for line in dropped:
        logger.warning("Schema item left out: %s", line)
    return tables, dropped


def tables_in_sql(sql: str) -> list[str]:
    """List the tables a SQL query reads, CTE names excluded.

    Args:
        sql: The gold query, in SQLite's dialect.

    Returns:
        The table names as written in the query, sorted and deduplicated.

    Raises:
        ItemDropped: If the query does not parse.
    """
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError as exc:
        raise ItemDropped(f"gold SQL does not parse ({exc})") from exc
    ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    return sorted(
        {
            table.name
            for table in tree.find_all(exp.Table)
            if table.name and table.name.lower() not in ctes
        }
    )


def make_question(
    qid: str, question: str, db: str, gold_names: list[str], pool: list[Table]
) -> Question:
    """Build a question record, resolving its gold table names in its database.

    Names match case-insensitively, since gold annotations and SQL do not
    always keep the declared case.

    Args:
        qid: The question's id.
        question: The natural-language question.
        db: The question's own database.
        gold_names: The gold table names, as annotated or parsed.
        pool: The candidate tables the question is linked over.

    Returns:
        The record, without its split.

    Raises:
        ItemDropped: If there is no gold table, or one is not in the database
            or not in the pool.
    """
    if not gold_names:
        raise ItemDropped("no gold table")
    in_db = {table["name"].lower(): table["id"] for table in pool if table["db"] == db}
    missing = sorted(name for name in gold_names if name.lower() not in in_db)
    if missing:
        raise ItemDropped(f"gold tables not in {db}: {', '.join(missing)}")
    return {
        "id": qid,
        "question": question,
        "pool": [table["id"] for table in pool],
        "gold_tables": sorted({in_db[name.lower()] for name in gold_names}),
        "db": db,
    }


def check_records(tables: list[Table], questions: list[Question]) -> None:
    """Check the written format: unique ids, pools and gold that exist.

    Args:
        tables: Every table of the source.
        questions: Every question of the source, with its split.

    Raises:
        LinkingDataError: On the first record that breaks the format.
    """
    table_ids = [table["id"] for table in tables]
    known = set(table_ids)
    if len(known) != len(table_ids):
        raise LinkingDataError("duplicate table ids")
    for table in tables:
        for foreign_key in table["foreign_keys"]:
            if foreign_key["ref_table"] not in known:
                raise LinkingDataError(f"{table['id']}: unknown foreign key target")
    question_ids = [question["id"] for question in questions]
    if len(set(question_ids)) != len(question_ids):
        raise LinkingDataError("duplicate question ids")
    for question in questions:
        pool = set(question["pool"])
        if not pool or len(pool) != len(question["pool"]) or not pool <= known:
            raise LinkingDataError(f"{question['id']}: bad pool")
        if not question["gold_tables"] or not set(question["gold_tables"]) <= pool:
            raise LinkingDataError(f"{question['id']}: gold tables outside the pool")
        if question.get("split") not in {"tuning", "evaluation"}:
            raise LinkingDataError(f"{question['id']}: no split")


def write_source(
    data_dir: Path, tables: list[Table], questions: list[Question], n_tuning: int
) -> dict[str, int]:
    """Draw the split, check every record and write the two files.

    Args:
        data_dir: The source's directory; `tables.jsonl` and `questions.jsonl`
            are written into it.
        tables: Every table of the source.
        questions: Every question kept.
        n_tuning: How many questions go to tuning, drawn with `SPLIT_SEED`.

    Returns:
        The counts written: tables, questions, tuning, evaluation, and the
        largest pool and gold set.
    """
    split = cast(
        list[Question],
        assign_splits(cast(list[dict[str, Any]], questions), n_tuning, seed=SPLIT_SEED),
    )
    check_records(tables, split)
    write_jsonl(data_dir / "tables.jsonl", tables)
    write_jsonl(data_dir / "questions.jsonl", split)
    n_tuning_written = sum(question["split"] == "tuning" for question in split)
    return {
        "tables": len(tables),
        "questions": len(split),
        "tuning": n_tuning_written,
        "evaluation": len(split) - n_tuning_written,
        "max_pool": max(len(question["pool"]) for question in split),
        "max_gold": max(len(question["gold_tables"]) for question in split),
    }
