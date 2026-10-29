# Typed decision models as zero-shot schema linkers: run outputs

This repository holds the per-question outputs, the prompts and the
experiment code behind the paper *Typed Decision Models for Schema Linking in
Text-to-SQL: A Zero-Shot Evaluation*. Every number in the paper is computed from
the outputs in `runs/`.

```
.
├── runs/        # 134 runs: one manifest and the per-question outputs each (runs/README.md)
├── results/     # results.csv, rq5_curves.csv, ranker_comparison.csv
├── configs/     # prompts/ (the instructions sent) and pricing.yaml (USD per 1M tokens)
├── datasets/    # how each benchmark was obtained and prepared (no data)
└── code/        # the experiment's code: preparers, linkers, the ranker bootstrap
```

## The experiment

- **Decision linkers:** Jev (`jev-1.13.0`), OpenAI Decisions
  (`openai/gpt-6-luna-decisions`), Clef (`cloudflare/clef`) and Clef-Flash
  (`cloudflare/clef-flash`), each read out two ways:
  - **Choice:** one distribution over every candidate table, one call per
    question;
  - **Noul:** one yes/no probability per table, one call per candidate.
- **Generative linkers:** GPT-6 Luna, Qwen3.8-27B and Qwen3.5-9B, paired with
  OpenAI Decisions, Clef and Clef-Flash; reasoning off, temperature 0, asked
  for a JSON array of table ids.
- **Other rankers:** Gemini Embedding 2 and Qwen3-Embedding-8B (embedders),
  Cohere Rerank 4 Pro and Qwen3-Reranker-8B (rerankers), and BM25.
- **Test sets** (2,268 evaluation questions; 10 more per test set held out for
  tuning):

  | Test set | Candidate pool | Evaluation questions |
  |----------|----------------|----------------------|
  | BIRD dev | 11 databases pooled, 75 tables | 1,524 |
  | BEAVER `dw_real` | one warehouse, 97 tables | 111 |
  | Spider 2.0-Lite, SQLite tasks | each task's own database, 8–48 tables | 125 |
  | Archer, English | 10 databases pooled, 66 tables | 508 |

- **Protocol:** zero-shot, one seed. Every linker sees each table as its name,
  columns, types and keys, in the same shuffled candidate order. The runs took
  place on 12–13 October 2026 through hosted APIs: Jev on its vendor's API,
  every other model through OpenRouter.

**The archived outputs are the record.** The hosted models are not pinned
snapshots (GPT-6 Luna has no dated snapshot, the Decisions endpoints were in
beta or alpha, the Cloudflare models carry no version, and Jev does not repeat
its probabilities exactly), so sending the requests again gives new outputs.

## Runs

`runs/<run_id>/` holds:

- `manifest.json`: the run's full configuration and its hash (model id,
  pinned provider, prompt file, split), the inputs' sha256, the start and end
  times and the status;
- `results.jsonl` (or `results.jsonl.gz`): one line per question, with
  - `output`: the full `ranking` with every candidate's score, or the generated
    `tables` and the raw `answer`;
  - `metrics`: the per-question metrics (SRR@k, recall, precision, mAP,
    nDCG@10, schema reduction), tie-aware;
  - `llm`: calls, input and output tokens, and cost;
  - `success` and `error`: a refusal or an answer without a JSON array is a
    failed task, scored as a miss;
  - `task_metadata`: the question, its gold tables and the candidate order
    shown (for BEAVER, only the candidate order; see below).

`runs/README.md` sorts the runs into evaluation, tuning and pilot runs. The 17
outputs over 5 MB are gzipped; read them with
`zcat runs/<run_id>/results.jsonl.gz` or
`gzip.open(path, "rt")` in Python.

The runs recorded absolute paths of the original machine (in the manifests'
input paths and in a few error tracebacks); the machine-specific prefix was
removed, so they read relative to the repository root. The `git_sha` in each
manifest refers to a development history that is not part of this release.

## Results

- `results/results.csv`: one row per condition and metric, with the `run_id`,
  `config_hash` and `git_sha` it comes from.
- `results/rq5_curves.csv`: SRR@k and schema reduction@k for k = 1 to the pool
  size, per ranker and test set (exact under ties); the generative linkers have
  one point, their own set.
- `results/ranker_comparison.csv`: the paired bootstrap of Clef's and
  Clef-Flash's Choice against every other ranker (tables kept for SRR ≥ 0.90,
  SRR@5 and SRR at the focal ranker's own k), with 95% intervals and both
  `run_id`s.

Confidence intervals are paired percentile bootstrap intervals over questions,
10,000 resamples, seed 0, not adjusted for multiple comparisons.

## Benchmarks

The benchmark files are not included; `datasets/<set>.md` gives each one's
source, license, the raw files' sha256 and how it was prepared. The prepared
files the runs read have these sha256 (also in each manifest):

| File | sha256 |
|------|--------|
| `data/bird/questions.jsonl` | `583faff9b9f144f2158bb862b743c62e9f15e62754ff9245ae03d134419acb79` |
| `data/beaver/questions.jsonl` | `a21fe32100ff18fdd7c29f37c66f12148c0df3f07f8ca0a95cb9f98c5e4a44b6` |
| `data/spider2_sqlite/questions.jsonl` | `3be42a9d52c48242c1d3cc80b7f7adbef12d9dae4456cd5aa40060238b243dc0` |
| `data/archer/questions.jsonl` | `678ce0e85af2a8bc3c975e8ab9653d124f1c772479f887a9a84802462465977a` |

The outputs of BIRD (CC BY-SA 4.0), Spider 2.0 (MIT), Archer (CC BY 4.0) and
Spider (CC BY-SA 4.0) carry their question text and gold tables, under those
terms.

**BEAVER questions and gold tables are removed.** BEAVER is gated, so this
release does not redistribute its content: in every BEAVER run,
`task_metadata.question` and `task_metadata.gold_tables` were deleted from each
output line. Nothing else changed, so the rankings, the per-question metrics
and the candidate order are as recorded. To see them, obtain BEAVER from its
source (`datasets/beaver.md`), prepare it, and join the questions to the runs on
`task_id` (`beaver-dw_real_NNN`).

## Code

`code/` is the experiment's own code, as it ran. It runs inside an experiment
harness (task runner, persistence, model clients) that is not part of this
release, so it is here to be read, not run as a package.

| File | What it does |
|------|--------------|
| `bird.py`, `beaver.py`, `spider2_sqlite.py`, `archer.py`, `spider.py` | turn each benchmark's raw files into the candidate tables and questions the linkers read |
| `linking_data.py` | the table representation, the schema read from SQLite, gold tables parsed from SQL, the tuning/evaluation split |
| `strategies/jev_linking.py`, `jev.py` | Jev's Choice and Noul requests, the gates, and the tie-aware ranking metrics |
| `strategies/decision_linking.py`, `openrouter.py` | the same for OpenAI Decisions, Clef and Clef-Flash, through OpenRouter |
| `strategies/generative_linking.py` | the generative linkers and the parsing of their answers |
| `strategies/retrieval_linking.py` | BM25, the embedders and the rerankers |
| `ranker_comparison.py` | the paired bootstrap between rankers, exact SRR@k under ties |

## Not included

- the benchmark data, and BEAVER's questions and gold tables;
- the experiment harness, per-call traces and raw provider payloads;
- twelve smoke-test runs and two runs replaced by a full rerun, which feed no
  reported number.
