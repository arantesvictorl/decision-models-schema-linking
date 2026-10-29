import logging
import sys
from pathlib import Path

import orjson
import pyarrow.parquet as pq

from lab.linking_data import (
    TEST_SET_TUNING,
    ItemDropped,
    Question,
    Table,
    make_question,
    table_id,
    write_source,
)

logger = logging.getLogger(__name__)

QUERIES = Path("beaver-query/data/dw_real-00000-of-00001.parquet")
SCHEMA = Path("beaver-table/data/dw-00000-of-00001.parquet")


def prepare(data_dir: Path) -> dict[str, int | list[str]]:
    """Write BEAVER's `dw_real` questions over the 97-table DW warehouse.

    The schema comes from `beaver-table`'s `dw` split, which declares no keys,
    so `primary_key` and `foreign_keys` stay empty. The gold tables are the
    benchmark's own `tables` annotation; `join_keys` and `column_mapping` are
    gold-side and are not kept. `TEST_SET_TUNING` questions go to `tuning`:
    the pilot runs only on them.

    Args:
        data_dir: holds the two parquet files under `raw/`, as downloaded
            from Hugging Face.

    Returns:
        The counts of `write_source` and the questions dropped, each with its
        reason.
    """
    raw = data_dir / "raw"
    tables: list[Table] = []
    for row in pq.read_table(raw / SCHEMA).to_pylist():
        names = orjson.loads(row["column_names"])
        types = orjson.loads(row["column_types"])
        tables.append(
            {
                "id": table_id(row["db"], row["table_name"]),
                "db": row["db"],
                "name": row["table_name"],
                "columns": [
                    {"name": name, "type": type_}
                    for name, type_ in zip(names, types, strict=True)
                ],
                "primary_key": [],
                "foreign_keys": [],
            }
        )
    tables.sort(key=lambda table: table["id"])
    questions: list[Question] = []
    dropped: list[str] = []
    for row in pq.read_table(raw / QUERIES).to_pylist():
        split_name, _, number = row["id"].rpartition("_")
        qid = f"beaver-{split_name}_{int(number):03d}"
        try:
            gold = orjson.loads(row["tables"])
            questions.append(
                make_question(qid, row["question"], row["db"], gold, tables)
            )
        except ItemDropped as exc:
            logger.error("Question %s dropped: %s", qid, exc)
            dropped.append(f"{qid}: {exc}")
    report = write_source(data_dir, tables, questions, n_tuning=TEST_SET_TUNING)
    return {**report, "dropped": dropped}


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/beaver")))
