# Spider 1.0 — the dev split, pooled, for development

- **What it is:** a cross-domain Text-to-SQL benchmark over small multi-table databases.
- **Size:** dev 1 034 questions over 20 databases, 81 tables; `tables.json` covers 166 databases (counted 2026-10-12; 81 tables also in kim2026retrieve, Table 6).
- **License:** CC BY-SA 4.0 (https://yale-lily.github.io/spider); code Apache-2.0; not gated.
- **How to obtain:** `spider_data.zip` from the Google Drive link on https://yale-lily.github.io/spider (205 800 266 B, repacked 2024-09-11; direct: `https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t`). It holds `spider_data/dev.json` (with the parsed `sql`), `dev_gold.sql`, `tables.json` (with primary and foreign keys) and `database/<db>/<db>.sqlite`. Last data fix 2020-08-03. The Hugging Face copy `xlangai/spider` lacks the parsed SQL, `tables.json` and the databases, so the zip is needed.
- **Known issues:**
  - saturated for per-database linking (~5 tables per database); here the 20 dev schemas are pooled;
  - the zip carries `__MACOSX/` entries and a `.DS_Store`, to skip;
  - the dev databases `concert_singer` and `world_1` are also Archer's dev databases (byte-identical files), so the two sets share schemas;
  - public since 2018: contamination of the models is possible, not measured.
- **Where it lives:** `data/spider/raw/spider_data.zip` (sha256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`), fetched 2026-10-12 with `curl -sSfL -o data/spider/raw/spider_data.zip "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"`, unpacked in place without `__MACOSX/`; prepared files `data/spider/tables.jsonl`, `data/spider/questions.jsonl`.
- **Preprocessing:** `uv run python -m lab.spider`. Every source writes the same two files (`src/lab/linking_data.py`): `tables.jsonl`, one R1 record per candidate table or view (`id` = `<db>.<name>`, `db`, `name`, `columns` with declared types, `primary_key`, `foreign_keys`), and `questions.jsonl` (`id`, `question`, `pool` as table ids, `gold_tables`, `db`, `split`); `gold_tables` and `db` never reach a linker's input. Schema read from the 20 dev SQLite files; gold tables parsed from `query` with sqlglot — identical to the tables of Spider's own parsed `sql` on all 1 034 questions (checked 2026-10-12). Pool: all dev tables. Written 80 tables, not the 81 of `tables.json`: its 81st is `world_1.sqlite_sequence`, SQLite's internal table, left out. 1 034 questions; nothing dropped. Ceiling of SRR@3 0.994; gold tables 1 / 2 / 3+: 575 / 393 / 66.
- **Splits:** every question is `tuning` (1 034): Spider is development, never evaluation.
