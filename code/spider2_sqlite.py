import logging
import sys
from pathlib import Path

import orjson

from lab.linking_data import (
    TEST_SET_TUNING,
    ItemDropped,
    Question,
    Table,
    make_question,
    read_sqlite_tables,
    write_source,
)

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> list[dict]:
    return [orjson.loads(line) for line in path.read_bytes().splitlines() if line]


def prepare(data_dir: Path) -> dict[str, int | list[str]]:
    """Write the Spider 2.0-Lite SQLite tasks, each over its own database.

    The tasks are the Lite's `local*` instances; the gold tables come from
    the benchmark's `methods/gold-tables` annotation, not from SQL (only part
    of the gold SQL is public). `TEST_SET_TUNING` tasks go to `tuning`: the
    pilot runs only on them.

    Args:
        data_dir: holds `raw/spider2-lite.jsonl`,
            `raw/spider2-lite-gold-tables.jsonl` and `raw/local_sqlite/`,
            unpacked from `local_sqlite.zip`.

    Returns:
        The counts of `write_source`, the tasks dropped and the schema items
        left out, each with its reason.
    """
    raw = data_dir / "raw"
    tasks = [
        task
        for task in _read_jsonl(raw / "spider2-lite.jsonl")
        if task["instance_id"].startswith("local")
    ]
    gold_by_task = {
        row["instance_id"]: row["gold_tables"]
        for row in _read_jsonl(raw / "spider2-lite-gold-tables.jsonl")
    }
    dbs = sorted({task["db"] for task in tasks})
    tables_by_db: dict[str, list[Table]] = {}
    dropped_schema: list[str] = []
    for db in dbs:
        tables_by_db[db], db_dropped = read_sqlite_tables(
            raw / "local_sqlite" / f"{db}.sqlite", db
        )
        dropped_schema += db_dropped
    questions: list[Question] = []
    dropped: list[str] = []
    for task in tasks:
        qid = task["instance_id"]
        try:
            gold = gold_by_task.get(qid, [])
            pool = tables_by_db[task["db"]]
            questions.append(
                make_question(qid, task["question"], task["db"], gold, pool)
            )
        except ItemDropped as exc:
            logger.error("Task %s dropped: %s", qid, exc)
            dropped.append(f"{qid}: {exc}")
    tables = [table for db in dbs for table in tables_by_db[db]]
    report = write_source(data_dir, tables, questions, n_tuning=TEST_SET_TUNING)
    return {**report, "dropped": dropped, "dropped_schema": dropped_schema}


if __name__ == "__main__":
    print(
        prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/spider2_sqlite"))
    )
