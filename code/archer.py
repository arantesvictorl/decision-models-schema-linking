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

SPLITS = ("dev", "train")


def prepare(data_dir: Path) -> dict[str, int | list[str]]:
    """Write Archer's public English questions, its 10 databases pooled.

    Nothing is trained, so the official train and dev questions are both
    linked; their 10 databases ship with the data, the blind test's do not.
    Each question's pool is all 66 tables, as in BIRD: a database alone has
    3-15 tables, which saturates SRR@5 and SRR@10. Gold tables are parsed
    from the gold SQL. `TEST_SET_TUNING` questions go
    to `tuning`: the pilot runs only on them.

    Args:
        data_dir: holds `raw/train.json`, `raw/dev.json` and
            `raw/<db>/<db>.sqlite`, unpacked from `en_data.zip` and
            `database.zip`.

    Returns:
        The counts of `write_source`, the questions dropped and the schema
        items left out, each with its reason.
    """
    raw = data_dir / "raw"
    rows_by_split = {
        split: json.loads((raw / f"{split}.json").read_text(encoding="utf-8"))
        for split in SPLITS
    }
    dbs = sorted({row["db_id"] for rows in rows_by_split.values() for row in rows})
    tables_by_db: dict[str, list[Table]] = {}
    dropped_schema: list[str] = []
    for db in dbs:
        tables_by_db[db], db_dropped = read_sqlite_tables(raw / db / f"{db}.sqlite", db)
        dropped_schema += db_dropped
    tables = [table for db in dbs for table in tables_by_db[db]]
    questions: list[Question] = []
    dropped: list[str] = []
    for split, rows in rows_by_split.items():
        for index, row in enumerate(rows):
            qid = f"archer-{split}-{index:03d}"
            try:
                gold = tables_in_sql(row["query"])
                questions.append(
                    make_question(qid, row["question"], row["db_id"], gold, tables)
                )
            except ItemDropped as exc:
                logger.error("Question %s dropped: %s", qid, exc)
                dropped.append(f"{qid}: {exc}")
    report = write_source(data_dir, tables, questions, n_tuning=TEST_SET_TUNING)
    return {**report, "dropped": dropped, "dropped_schema": dropped_schema}


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/archer")))
