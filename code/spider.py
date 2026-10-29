import json
import logging
import sys
from pathlib import Path

from lab.linking_data import (
    ItemDropped,
    Question,
    Table,
    make_question,
    read_sqlite_tables,
    tables_in_sql,
    write_source,
)

logger = logging.getLogger(__name__)


def prepare(data_dir: Path) -> dict[str, int | list[str]]:
    """Write Spider dev, its 20 databases pooled, for development.

    Spider is the branch's development set, never a test set, so every
    question goes to `tuning`. The pool of each question is all 81 dev tables;
    gold tables are parsed from the gold SQL.

    Args:
        data_dir: holds `raw/spider_data/`, unpacked from `spider_data.zip`.

    Returns:
        The counts of `write_source`, the questions dropped and the schema
        items left out, each with its reason.
    """
    raw = data_dir / "raw" / "spider_data"
    rows = json.loads((raw / "dev.json").read_text(encoding="utf-8"))
    tables: list[Table] = []
    dropped_schema: list[str] = []
    for db in sorted({row["db_id"] for row in rows}):
        db_tables, db_dropped = read_sqlite_tables(
            raw / "database" / db / f"{db}.sqlite", db
        )
        tables += db_tables
        dropped_schema += db_dropped
    questions: list[Question] = []
    dropped: list[str] = []
    for index, row in enumerate(rows):
        qid = f"spider-{index:04d}"
        try:
            gold = tables_in_sql(row["query"])
            questions.append(
                make_question(qid, row["question"], row["db_id"], gold, tables)
            )
        except ItemDropped as exc:
            logger.error("Question %s dropped: %s", qid, exc)
            dropped.append(f"{qid}: {exc}")
    report = write_source(data_dir, tables, questions, n_tuning=len(questions))
    return {**report, "dropped": dropped, "dropped_schema": dropped_schema}


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/spider")))
