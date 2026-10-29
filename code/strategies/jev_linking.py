import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from typing import Protocol

from expf.core import Task, TaskResult, register
from expf.core.task import MetricValue
from expf.evaluation import (
    average_precision,
    complete_recall_at_k,
    f1_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from expf.llm import LlmStrategy, Turn
from expf.models import Chooser, Scorer, Usage
from lab.jev import JevModel
from lab.linking_data import Table

READOUTS = ("choice", "noul")
KS = (3, 5, 10)
# Jev's API returns probabilities with 2 decimals, so a Choice sums to 1 only
# within the rounding of its options.
SUM_TOLERANCE = 0.05
# Many candidates share a rounded probability; each metric is its mean over
# this many random orders of the tied candidates.
TIE_ORDERS = 100


class DecisionModel(Chooser, Scorer, Protocol):
    """A decision model with both readouts: Choice (`choose`), Noul (`score`)."""


@dataclass
class JevLinkingParams:
    """Parameters of `jev_linking`, from the config's `params`.

    Attributes:
        readout: `choice`, one Choice over the whole pool per question; `noul`,
            one Noul per candidate table.
        split: The questions to link; the pilot runs only on `tuning`.
    """

    readout: str
    split: str = "tuning"

    def __post_init__(self) -> None:
        if self.readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, not {self.readout!r}")


def render_r1(table: Table) -> str:
    """Render a table as R1: its id, columns with types, and keys.

    Args:
        table: A record of `tables.jsonl`.

    Returns:
        One line, e.g. `db.orders(id INTEGER, customer_id INTEGER); primary key
        (id); foreign key (customer_id) references db.customers(id)`.
    """
    columns = ", ".join(
        f"{column['name']} {column['type']}".strip() for column in table["columns"]
    )
    parts = [f"{table['id']}({columns})"]
    if table["primary_key"]:
        parts.append(f"primary key ({', '.join(table['primary_key'])})")
    parts += [
        f"foreign key ({', '.join(key['columns'])}) references "
        f"{key['ref_table']}({', '.join(key['ref_columns'])})"
        for key in table["foreign_keys"]
    ]
    return "; ".join(parts)


def choice_state(question: str, lines: list[str]) -> str:
    """Lay out a Choice state: the question and every candidate.

    Args:
        question: The natural-language question.
        lines: Every candidate, rendered, in the order shown.

    Returns:
        The state text.
    """
    return f"Question: {question}\n\nTables:\n" + "\n".join(lines)


def ranking_metrics(
    ranking: list[str], gold: list[str], pool_size: int
) -> dict[str, float]:
    """Score a ranking of the pool against the gold tables.

    Args:
        ranking: Every candidate id, best first.
        gold: The gold table ids.
        pool_size: How many candidates the question had.

    Returns:
        SRR, recall, precision, F1 and schema reduction at each k of `KS`,
        mAP and nDCG@10.
    """
    metrics: dict[str, float] = {}
    for k in KS:
        metrics[f"srr_at_{k}"] = complete_recall_at_k(ranking, gold, k)
        metrics[f"recall_at_{k}"] = recall_at_k(ranking, gold, k)
        metrics[f"precision_at_{k}"] = precision_at_k(ranking, gold, k)
        metrics[f"f1_at_{k}"] = f1_at_k(ranking, gold, k)
        metrics[f"schema_reduction_at_{k}"] = 1 - min(k, pool_size) / pool_size
    metrics["map"] = average_precision(ranking, gold)
    metrics["ndcg_at_10"] = ndcg_at_k(ranking, gold, 10)
    return metrics


def tie_aware_metrics(
    scored: list[tuple[str, float]], gold: list[str], pool_size: int, seed: str
) -> dict[str, float]:
    """Score a ranking whose ties are broken at random, in expectation.

    Candidates with the same probability form a block; each metric is the
    mean of `ranking_metrics` over `TIE_ORDERS` orders that shuffle every
    block, so no number depends on the order the candidates were shown in.

    Args:
        scored: Every candidate id with its probability.
        gold: The gold table ids.
        pool_size: How many candidates the question had.
        seed: Seeds the shuffles, so the same task gives the same numbers.

    Returns:
        The expected value of every metric of `ranking_metrics`.
    """
    ordered = sorted(scored, key=lambda pair: -pair[1])
    blocks = [
        [table_id for table_id, _ in block]
        for _, block in groupby(ordered, key=lambda pair: pair[1])
    ]
    if all(len(block) == 1 for block in blocks):
        return ranking_metrics([block[0] for block in blocks], gold, pool_size)
    rng = random.Random(seed)
    totals: dict[str, float] = defaultdict(float)
    for _ in range(TIE_ORDERS):
        ranking: list[str] = []
        for block in blocks:
            ranking += rng.sample(block, len(block))
        for name, value in ranking_metrics(ranking, gold, pool_size).items():
            totals[name] += value
    return {name: total / TIE_ORDERS for name, total in totals.items()}


def linking_tasks(
    questions: list[dict], split: str, n_tasks: int, rng: random.Random, task_type: str
) -> list[Task]:
    """Build one task per question of a split, with its candidate order.

    When the split holds more questions than `n_tasks`, `n_tasks` of them are
    drawn with `rng`; then each question's pool is shuffled with it, in id
    order. So every linker of a run with the same seed gets the same questions
    in the same candidate order.

    Args:
        questions: The records of `questions.jsonl`.
        split: The split to keep, e.g. `tuning`.
        n_tasks: How many questions at most.
        rng: The run's random generator.
        task_type: The type every task carries.

    Returns:
        The tasks, sorted by question id; the same for the same seed.
    """
    kept = sorted(
        (question for question in questions if question["split"] == split),
        key=lambda question: question["id"],
    )
    if n_tasks < len(kept):
        kept = sorted(rng.sample(kept, n_tasks), key=lambda question: question["id"])
    tasks: list[Task] = []
    for question in kept:
        order = list(question["pool"])
        rng.shuffle(order)
        tasks.append(
            Task(
                task_id=question["id"],
                task_type=task_type,
                metadata={
                    "question": question["question"],
                    "db": question["db"],
                    "gold_tables": question["gold_tables"],
                    "order": order,
                },
            )
        )
    return tasks


@register("jev_linking")
class JevLinking(LlmStrategy[JevLinkingParams]):
    """Jev as a zero-shot table-level schema linker, through Choice or Noul.

    Each task is one question. Its candidates are shown in an order shuffled
    with the run's seed and recorded in the task; the readout's probabilities
    rank them (never cut at the argmax). Jev rounds probabilities, so ties are
    common: the metrics are their expectation over random tie orders.
    """

    params_class = JevLinkingParams

    @cached_property
    def tables(self) -> dict[str, Table]:
        """Every candidate table of the run's source, by id."""
        return {table["id"]: table for table in self.ctx.load_input("tables")}

    def build_client(self) -> DecisionModel:
        """Build the Jev adapter, pinned to the run's model and prompt.

        Returns:
            The adapter, asking the question in the run's prompt file.

        Raises:
            ValueError: If the config names no model.
        """
        if not self.model_id:
            raise ValueError("jev_linking needs config.model.id, e.g. jev-1.13.0")
        instructions = "\n".join(self.config.prompt.load(self.ctx.root)).strip()
        return JevModel(self.model_id, instructions)

    def build_tasks(self) -> list[Task]:
        """Build one task per question of the split, with its candidate order.

        Returns:
            The tasks of `linking_tasks`, typed by the readout.
        """
        return linking_tasks(
            self.ctx.load_input("questions"),
            self.params.split,
            self.config.n_tasks,
            self.ctx.rng,
            self.params.readout,
        )

    def run_task(self, task: Task) -> TaskResult:
        """Link one question: score every candidate, rank, and score the ranking.

        Args:
            task: One question, with its candidate order.

        Returns:
            The tie-aware ranking metrics, the calls made, how many gold
            tables share their probability with another candidate, and the
            ranking with its probabilities; failed when Choice probabilities
            do not sum to 1 within `SUM_TOLERANCE`.
        """
        result, tracker = TaskResult.start(task), self.tracker()
        question = task.metadata["question"]
        order: list[str] = task.metadata["order"]
        lines = [render_r1(self.tables[table_id]) for table_id in order]
        if self.params.readout == "choice":
            with tracker.timed_turn() as turn:
                choice = self.client.choose(choice_state(question, lines), order)
                fill_turn(turn, choice.usage)
            scores = list(choice.scores or [])
            total = sum(scores)
            if abs(total - 1) > SUM_TOLERANCE:
                return tracker.attach(
                    result.fail(
                        f"Choice probabilities sum to {total:.6f}, not 1 "
                        f"(tolerance {SUM_TOLERANCE}) over {len(order)} options"
                    )
                )
        else:
            scores = []
            for line in lines:
                with tracker.timed_turn() as turn:
                    noul = self.client.score(question, [line])
                    fill_turn(turn, noul.usage)
                scores += noul.values
        metrics, output = score_ranking(
            order,
            scores,
            task.metadata["gold_tables"],
            f"{self.config.seed}:{task.task_id}",
        )
        metrics["score_sum"] = sum(scores)
        metrics["calls"] = 1 if self.params.readout == "choice" else len(order)
        result.finish(metrics=metrics, output=output)
        return tracker.attach(result)


def score_ranking(
    order: list[str], scores: list[float], gold: list[str], seed: str
) -> tuple[dict[str, MetricValue], dict[str, list[list[str | float]]]]:
    """Rank the candidates by score and measure the ranking against the gold.

    Args:
        order: The candidate ids, in the order shown.
        scores: One score per candidate, in that order; higher is better.
        gold: The gold table ids.
        seed: Seeds the tie orders, e.g. `<seed>:<task_id>`.

    Returns:
        The tie-aware metrics of `tie_aware_metrics`, how many gold tables
        share their score with another candidate (`gold_tied`), the pool size
        and the number of gold tables; and the output, the ranking best first
        with each candidate's score.
    """
    ranked = sorted(zip(order, scores, strict=True), key=lambda pair: -pair[1])
    by_id = dict(ranked)
    counts = Counter(scores)
    metrics: dict[str, MetricValue] = {
        **tie_aware_metrics(ranked, gold, len(order), seed),
        "gold_tied": sum(counts[by_id[table_id]] > 1 for table_id in gold),
        "pool_size": len(order),
        "n_gold": len(gold),
    }
    return metrics, {"ranking": [[table_id, score] for table_id, score in ranked]}


def fill_turn(turn: Turn, usage: Usage | None) -> None:
    """Copy a model's reported usage into the turn that timed its call.

    Args:
        turn: The turn of `UsageTracker.timed_turn()`.
        usage: The call's usage; None leaves the turn at zero tokens.
    """
    if usage is not None:
        turn.input_tokens = usage.input_tokens
        turn.output_tokens = usage.output_tokens
        turn.cached_tokens = usage.cached_tokens
