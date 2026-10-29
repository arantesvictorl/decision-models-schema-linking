import re
from dataclasses import dataclass
from functools import cached_property

import orjson

from expf.core import Task, TaskResult, register
from expf.core.task import MetricValue
from expf.llm import LlmStrategy
from expf.models import GenerationRequest, Message
from lab.linking_data import Table
from lab.openrouter import OpenRouterChat
from lab.strategies.jev_linking import (
    choice_state,
    fill_turn,
    linking_tasks,
    render_r1,
)

JSON_ARRAY = re.compile(r"\[[^\[\]]*\]")


@dataclass
class GenerativeLinkingParams:
    """Parameters of `generative_linking`, from the config's `params`.

    Attributes:
        split: The questions to link.
    """

    split: str = "tuning"


def parse_tables(text: str, pool: list[str]) -> tuple[list[str], list[str]]:
    """Read a generated answer as a set of table ids.

    The answer's last JSON array of strings is the set. Each name is matched
    to the pool's ids ignoring case; a name that matches none is kept apart.

    Args:
        text: The generated answer.
        pool: The candidate ids of the question.

    Returns:
        The ids named, in the pool's spelling and the answer's order, without
        repeats; and the names that are not in the pool.

    Raises:
        ValueError: If the answer holds no JSON array of strings.
    """
    by_name = {table_id.lower(): table_id for table_id in pool}
    for match in reversed(JSON_ARRAY.findall(text)):
        try:
            names = orjson.loads(match)
        except orjson.JSONDecodeError:
            continue
        if not all(isinstance(name, str) for name in names):
            continue
        selected: list[str] = []
        outside: list[str] = []
        for name in names:
            table_id = by_name.get(name.strip().strip("`").lower())
            if table_id is None:
                outside.append(name)
            elif table_id not in selected:
                selected.append(table_id)
        return selected, outside
    raise ValueError("the answer holds no JSON array of table ids")


def set_metrics(
    selected: list[str], gold: list[str], pool_size: int
) -> dict[str, float]:
    """Score a set of tables against the gold tables.

    Args:
        selected: The ids the linker named.
        gold: The gold table ids.
        pool_size: How many candidates the question had.

    Returns:
        `srr` (every gold table named), recall, precision (0 for an empty
        set), F1, the set's size and the schema reduction it gives.
    """
    hits = len(set(selected) & set(gold))
    recall = hits / len(gold)
    precision = hits / len(selected) if selected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return {
        "srr": float(hits == len(gold)),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "set_size": float(len(selected)),
        "schema_reduction": 1 - len(selected) / pool_size,
    }


@register("generative_linking")
class GenerativeLinking(LlmStrategy[GenerativeLinkingParams]):
    """A chat model behind OpenRouter as a zero-shot generative table linker.

    Each task is one question, built as `jev_linking` builds it, so a run with
    the same seed links the same questions over the same candidate order. The
    model reads the question and every candidate in one request and writes
    the ids of the tables needed; that set is scored as it is. Matching a
    decision linker's top k to its size is the analysis' job.
    `config.model.params` carries `provider`, OpenRouter's provider
    preferences, and `reasoning`, OpenRouter's reasoning setting (the
    provider's default when absent).
    """

    params_class = GenerativeLinkingParams

    @cached_property
    def tables(self) -> dict[str, Table]:
        """Every candidate table of the run's source, by id."""
        return {table["id"]: table for table in self.ctx.load_input("tables")}

    @cached_property
    def instructions(self) -> str:
        """The instruction that follows the question and the tables."""
        return "\n".join(self.config.prompt.load(self.ctx.root)).strip()

    def build_client(self) -> OpenRouterChat:
        """Build the OpenRouter adapter, pinned to the run's model and provider.

        Returns:
            The adapter.

        Raises:
            ValueError: If the config names no model or no provider.
        """
        params = self.config.model.params
        if not self.model_id or "provider" not in params:
            raise ValueError(
                "generative_linking needs config.model.id and "
                "config.model.params['provider']"
            )
        return OpenRouterChat(
            self.model_id, params["provider"], params.get("reasoning")
        )

    def build_tasks(self) -> list[Task]:
        """Build one task per question of the split, with its candidate order.

        Returns:
            The tasks of `linking_tasks`, typed `generate`.
        """
        return linking_tasks(
            self.ctx.load_input("questions"),
            self.params.split,
            self.config.n_tasks,
            self.ctx.rng,
            "generate",
        )

    def run_task(self, task: Task) -> TaskResult:
        """Link one question: ask for the tables needed and score the set.

        Args:
            task: One question, with its candidate order.

        Returns:
            The set's metrics, the names outside the pool and the answer; failed
            when the answer holds no list of table ids.
        """
        result, tracker = TaskResult.start(task), self.tracker()
        order: list[str] = task.metadata["order"]
        lines = [render_r1(self.tables[table_id]) for table_id in order]
        state = choice_state(task.metadata["question"], lines)
        request = GenerationRequest(
            messages=[Message("user", f"{state}\n\n{self.instructions}")],
            temperature=self.config.model.temperature,
            max_output_tokens=self.config.model.max_output_tokens,
        )
        with tracker.timed_turn() as turn:
            generation = self.client.generate(request)
            fill_turn(turn, generation.usage)
            turn.content_preview = generation.text
        try:
            selected, outside = parse_tables(generation.text, order)
        except ValueError as exc:
            return tracker.attach(result.fail(f"{exc}: {generation.text[:300]!r}"))
        gold: list[str] = task.metadata["gold_tables"]
        metrics: dict[str, MetricValue] = {
            **set_metrics(selected, gold, len(order)),
            "names_outside_pool": len(outside),
            "calls": 1,
            "pool_size": len(order),
            "n_gold": len(gold),
        }
        result.finish(
            metrics=metrics,
            output={
                "tables": selected,
                "outside_pool": outside,
                "answer": generation.text,
            },
        )
        return tracker.attach(result)
