import json
import logging
import sys
from pathlib import Path

from lab.linking_data import (
    TEST_SET_TUNING,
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
    """Write BIRD dev (`dev_20240627`), its 11 databases pooled into one catalog.

    The pool of each question is all 75 dev tables; gold tables are parsed
    from the gold SQL. `TEST_SET_TUNING` questions go to `tuning`: the pilot
    runs only on them, so the main stage's evaluation never holds a question
    the pilot saw.

    Args:
        data_dir: holds `raw/dev_20240627/`, unpacked from `dev.zip`, with its
            nested `dev_databases.zip` unpacked in place.

    Returns:
        The counts of `write_source`, the questions dropped and the schema
        items left out, each with its reason.
    """
    raw = data_dir / "raw" / "dev_20240627"
    rows = json.loads((raw / "dev.json").read_text(encoding="utf-8"))
    tables: list[Table] = []
    dropped_schema: list[str] = []
    for db in sorted({row["db_id"] for row in rows}):
        db_tables, db_dropped = read_sqlite_tables(
            raw / "dev_databases" / db / f"{db}.sqlite", db
        )
        tables += db_tables
        dropped_schema += db_dropped
    questions: list[Question] = []
    dropped: list[str] = []
    for row in rows:
        qid = f"bird-{row['question_id']:04d}"
        try:
            gold = tables_in_sql(row["SQL"])
            questions.append(
                make_question(qid, row["question"], row["db_id"], gold, tables)
            )
        except ItemDropped as exc:
            logger.error("Question %s dropped: %s", qid, exc)
            dropped.append(f"{qid}: {exc}")
    report = write_source(data_dir, tables, questions, n_tuning=TEST_SET_TUNING)
    return {**report, "dropped": dropped, "dropped_schema": dropped_schema}


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/bird")))
