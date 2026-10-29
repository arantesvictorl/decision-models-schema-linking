# runs/

One directory per run, 134 in all. A run id reads
`<strategy>_<condition>_seed<seed>_<YYYYMMDD_HHMMSS>_<short>`; the time is the
run's start, in UTC, and every run used seed 1. `<set>` is `bird`, `beaver`,
`spider2_sqlite` or `archer`.

| Group | Directory pattern | Questions | Runs |
|---|---|---|---|
| Evaluation: decision linkers | `jev_linking_jev.{choice,noul}.<set>_…`, `decision_linking_<model>.{choice,noul}.<set>_…` | evaluation (1,524 / 111 / 125 / 508) | 32 |
| Evaluation: embedders, rerankers, BM25 | `retrieval_linking_<linker>.<set>_…` | evaluation | 20 |
| Evaluation: generative linkers | `generative_linking_<generator>.<set>_…` | evaluation | 12 |
| Tuning: Noul wording (question vs. statement) | `*.noul_question.<set>_…`, `*.noul_statement.<set>_…` | 10 tuning per set | 32 |
| Tuning: generative answer format | `generative_linking_<generator>.tuning.<set>_…` | 10 tuning per set | 12 |
| Tuning: Choice, for the fitted thresholds | `*.choice.tuning.<set>_…` | 10 tuning per set | 16 |
| Pilot: Jev alone | `jev_linking_<set>.{choice,noul}_seed1_20261012_07…` | 10 tuning per set, and Spider dev | 10 |

Tuning and pilot runs read only each test set's 10 tuning questions, which are
never evaluation questions. The pilot also ran on Spider's development set.
