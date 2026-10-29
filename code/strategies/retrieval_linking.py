import re
import threading
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from rank_bm25 import BM25Okapi

from expf.core import Task, TaskResult, register
from expf.core.strategy import RunContext
from expf.llm import LlmStrategy, PricingTable, UsageTracker
from lab.linking_data import Table
from lab.openrouter import OpenRouterEmbeddings, OpenRouterRerank
from lab.strategies.jev_linking import (
    fill_turn,
    linking_tasks,
    render_r1,
    score_ranking,
)

METHODS = ("bm25", "embedding", "rerank")
# Words of an identifier: `customer_id` and `CustomerID` both give customer, id.
WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


@dataclass
class RetrievalLinkingParams:
    """Parameters of `retrieval_linking`, from the config's `params`.

    Attributes:
        method: `bm25`, words shared with each table; `embedding`, the cosine
            of question and table vectors; `rerank`, a reranker's score of each
            (question, table) pair.
        split: The questions to link.
    """

    method: str
    split: str = "tuning"

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {self.method!r}")


def words(text: str) -> list[str]:
    """Split a text into lower-case words, identifiers into their parts.

    Args:
        text: A question or a rendered table.

    Returns:
        The words, in order.
    """
    return [word.lower() for word in WORD.findall(text)]


def bm25_scores(query: str, texts: list[str]) -> list[float]:
    """Score each text against the query with BM25 over the texts themselves.

    Args:
        query: The natural-language question.
        texts: The candidate tables, rendered; they are the corpus, so a word's
            rarity is measured within the question's pool.

    Returns:
        One BM25 score per text (rank_bm25's Okapi, k1 = 1.5, b = 0.75).
    """
    return [
        float(s) for s in BM25Okapi([words(t) for t in texts]).get_scores(words(query))
    ]


def unit_rows(vectors: list[list[float]]) -> np.ndarray:
    """Stack vectors into rows of unit length, so a dot product is a cosine.

    Args:
        vectors: The vectors.

    Returns:
        One normalized row per vector.
    """
    matrix = np.asarray(vectors, dtype=float)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@register("retrieval_linking")
class RetrievalLinking(LlmStrategy[RetrievalLinkingParams]):
    """BM25, an embedding model or a reranker as a zero-shot table linker.

    Each task is one question, built as `jev_linking` builds it; every
    candidate gets a score, read as a ranking with the same tie-aware metrics.
    Models go through OpenRouter; `config.model.params` carries `provider`,
    and may carry `served_model` (the provider's own name for the model) and,
    for an embedder, `query_template` and `document_template`, the input format
    its card asks for (`{query}`, `{text}`). Each call's cost is OpenRouter's
    billed cost, which also covers a reranker priced per search.
    """

    params_class = RetrievalLinkingParams

    def __init__(self, ctx: RunContext, pricing: PricingTable | None = None) -> None:
        super().__init__(ctx, pricing)
        self._vectors: dict[str, np.ndarray] | None = None
        self._vectors_lock = threading.Lock()

    @cached_property
    def tables(self) -> dict[str, Table]:
        """Every candidate table of the run's source, by id."""
        return {table["id"]: table for table in self.ctx.load_input("tables")}

    def build_client(self) -> OpenRouterEmbeddings | OpenRouterRerank:
        """Build the OpenRouter adapter of the run's method.

        Returns:
            The embedding or rerank adapter, pinned to the run's model and
            provider.

        Raises:
            ValueError: For `bm25`, which calls no model, or a config with no
                model or no provider.
        """
        params = self.config.model.params
        if self.params.method == "bm25":
            raise ValueError("bm25 calls no model")
        if not self.model_id or "provider" not in params:
            raise ValueError(
                "retrieval_linking needs config.model.id and "
                "config.model.params['provider']"
            )
        adapter = (
            OpenRouterEmbeddings
            if self.params.method == "embedding"
            else (OpenRouterRerank)
        )
        return adapter(self.model_id, params["provider"], params.get("served_model"))

    def build_tasks(self) -> list[Task]:
        """Build one task per question of the split, with its candidate order.

        Returns:
            The tasks of `linking_tasks`, typed by the method.
        """
        return linking_tasks(
            self.ctx.load_input("questions"),
            self.params.split,
            self.config.n_tasks,
            self.ctx.rng,
            self.params.method,
        )

    def table_vectors(self, tracker: UsageTracker) -> dict[str, np.ndarray]:
        """Embed every table of the source once per run.

        The task that gets here first embeds them and records the calls in its
        tracker; the others wait and reuse the vectors.

        Args:
            tracker: The calling task's tracker.

        Returns:
            Each table's unit vector, by id.
        """
        with self._vectors_lock:
            if self._vectors is None:
                template = self.config.model.params.get("document_template", "{text}")
                ids = sorted(self.tables)
                texts = [template.format(text=render_r1(self.tables[i])) for i in ids]
                with tracker.timed_turn() as turn:
                    embeddings = self.client.embed(texts)
                    fill_turn(turn, embeddings.usage)
                turn.cost_usd = embeddings.cost_usd
                self._vectors = dict(
                    zip(ids, unit_rows(embeddings.vectors), strict=True)
                )
        return self._vectors

    def run_task(self, task: Task) -> TaskResult:
        """Link one question: score every candidate, rank, and score the ranking.

        Args:
            task: One question, with its candidate order.

        Returns:
            The tie-aware ranking metrics, the calls made (and, for a reranker,
            the searches billed), and the ranking with its scores.
        """
        result, tracker = TaskResult.start(task), self.tracker()
        question = task.metadata["question"]
        order: list[str] = task.metadata["order"]
        lines = [render_r1(self.tables[table_id]) for table_id in order]
        extra: dict[str, float] = {}
        if self.params.method == "bm25":
            scores = bm25_scores(question, lines)
        elif self.params.method == "embedding":
            vectors = self.table_vectors(tracker)
            template = self.config.model.params.get("query_template", "{query}")
            with tracker.timed_turn() as turn:
                embedded = self.client.embed([template.format(query=question)])
                fill_turn(turn, embedded.usage)
            turn.cost_usd = embedded.cost_usd
            query = unit_rows(embedded.vectors)[0]
            scores = [float(vectors[table_id] @ query) for table_id in order]
        else:
            with tracker.timed_turn() as turn:
                reranked = self.client.score(question, lines)
                fill_turn(turn, reranked.usage)
            turn.cost_usd = reranked.cost_usd
            scores = reranked.values
            extra["search_units"] = reranked.search_units
        metrics, output = score_ranking(
            order,
            scores,
            task.metadata["gold_tables"],
            f"{self.config.seed}:{task.task_id}",
        )
        metrics.update(extra, calls=len(tracker.turns))
        result.finish(metrics=metrics, output=output)
        return tracker.attach(result)
