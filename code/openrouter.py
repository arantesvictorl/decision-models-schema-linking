import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import orjson

from expf.models import Choice, Embeddings, Generation, GenerationRequest, Scores, Usage
from lab.jev import CHOICE_QUESTION, NOUL_QUESTION, noul_state

logger = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai"
DECISIONS_PATH = "/api/alpha/decisions"
CHAT_PATH = "/api/v1/chat/completions"
EMBEDDINGS_PATH = "/api/v1/embeddings"
RERANK_PATH = "/api/v1/rerank"
# Reasoning models can think for minutes before answering.
TIMEOUT_S = 600.0
MAX_ATTEMPTS = 5
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 524, 529})
# A provider's refusal comes as a 502 too, but asking again gets the same answer.
REFUSAL = "refused to answer"
# The densest prepared text, BEAVER's upper-case identifiers, runs ~3.2
# characters per token, so 3 overestimates the size of every request.
CHARS_PER_TOKEN = 3
EMBED_BATCH = 32


class OpenRouterError(RuntimeError):
    """OpenRouter failed, or answered other than the request asked."""


def openrouter_http(api_key: str | None = None) -> httpx.Client:
    """Build the HTTP client for OpenRouter's API.

    Args:
        api_key: The key; `OPENROUTER_API_KEY` from the environment when None.

    Returns:
        A client with OpenRouter's base URL, the key and a long timeout.

    Raises:
        OpenRouterError: If no key is given and none is set.
    """
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set (see .env.example).")
    return httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {key}"},
        timeout=TIMEOUT_S,
    )


def post(http: httpx.Client, path: str, body: Mapping[str, Any]) -> dict[str, Any]:
    """POST a JSON body, retrying the errors that are usually transient.

    Rate limits, timeouts and upstream failures are retried up to
    `MAX_ATTEMPTS` times, waiting 2, 4, 8… seconds; any other error, a
    provider's refusal included, fails at once.

    Args:
        http: The client from `openrouter_http()`.
        path: The endpoint, e.g. `DECISIONS_PATH`.
        body: The request.

    Returns:
        The decoded response.

    Raises:
        OpenRouterError: If the request fails, keeps failing, or the response
            carries an error.
    """
    error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = http.post(
                path,
                content=orjson.dumps(body),
                headers={"Content-Type": "application/json"},
            )
        except httpx.TransportError as exc:
            error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code not in RETRY_STATUSES or REFUSAL in response.text:
                if response.is_error:
                    raise OpenRouterError(
                        f"{path} returned {response.status_code}: {response.text[:500]}"
                    )
                payload = orjson.loads(response.content)
                if "error" in payload:
                    raise OpenRouterError(f"{path} returned {payload['error']}")
                return payload
            error = f"status {response.status_code}: {response.text[:200]}"
        if attempt < MAX_ATTEMPTS:
            logger.warning(f"{path} attempt {attempt} failed ({error}); retrying")
            time.sleep(2**attempt)
    raise OpenRouterError(f"{path} failed {MAX_ATTEMPTS} times; last: {error}")


def _name(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def check_served(
    payload: Mapping[str, Any],
    model_id: str,
    provider: Mapping[str, Any],
    served_model: str | None = None,
) -> None:
    """Check that the model and provider asked for are the ones that answered.

    Providers name themselves and their models their own way (`Google AI
    Studio`, `Qwen/Qwen3-Embedding-8B`), so names are compared without case or
    punctuation, and a model by the last part of its id.

    Args:
        payload: The decoded response.
        model_id: The model requested; a served name may add a date to it.
        provider: The request's provider preferences; `order[0]` is the pin.
        served_model: The name the provider answers with when it is not the
            last part of `model_id`, e.g. Cohere's `rerank-v4.0-pro`.

    Raises:
        OpenRouterError: If another model or provider answered.
    """
    pinned = _name(provider["order"][0].split("/")[0])
    served = _name(str(payload.get("provider", "")))
    if served != pinned:
        raise OpenRouterError(f"{served!r} served the request, not {pinned!r}")
    expected = served_model or model_id.rsplit("/", 1)[-1]
    model = str(payload.get("model", "")).rsplit("/", 1)[-1]
    if not model.lower().startswith(expected.lower()):
        raise OpenRouterError(f"{model!r} answered, not {expected!r}")


def _billed(payload: Mapping[str, Any]) -> float:
    return float((payload.get("usage") or {}).get("cost") or 0.0)


@dataclass(frozen=True)
class BilledEmbeddings(Embeddings):
    """`Embeddings` with what OpenRouter billed for them.

    Attributes:
        cost_usd: The billed cost of every request that made them.
    """

    cost_usd: float = 0.0


@dataclass(frozen=True)
class BilledScores(Scores):
    """`Scores` with what OpenRouter billed for them.

    Attributes:
        cost_usd: The billed cost of the request.
        search_units: The searches billed, for a reranker priced per search.
    """

    cost_usd: float = 0.0
    search_units: int = 0


class OpenRouterDecisions:
    """A decision model behind OpenRouter's Decisions router (alpha).

    A `Chooser` (Choice) and a `Scorer` (Noul), asked as `JevModel` asks Jev.
    Every request pins the model and one provider. One instance is shared by a
    run's threads.

    Args:
        model_id: OpenRouter's model id, e.g. `cloudflare/clef`.
        instructions: The question asked of every request, from the run's
            prompt file.
        provider: OpenRouter's provider preferences, sent with every request;
            `order[0]` names the provider that must serve it.
        max_context_tokens: The model's context, for a model that truncates a
            longer state instead of refusing it; None skips the check.
        http: The HTTP client; one from `openrouter_http()` when None.
    """

    def __init__(
        self,
        model_id: str,
        instructions: str,
        provider: Mapping[str, Any],
        max_context_tokens: int | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self.instructions = instructions
        self.provider = provider
        self.max_context_tokens = max_context_tokens
        self.http = http or openrouter_http()

    def choose(self, context: str, options: Sequence[str]) -> Choice:
        """Ask one Choice over the options, in one request.

        Args:
            context: The state: the question and every candidate.
            options: The option names, in the order shown.

        Returns:
            The probability per option, in the order of `options`, and the
            request's usage.

        Raises:
            OpenRouterError: If an option has no probability, or the request
                fails.
        """
        question = {
            "type": "choice",
            "instructions": self.instructions,
            "criteria": {option: None for option in options},
        }
        answer, usage = self._decide(context, CHOICE_QUESTION, question)
        probabilities = answer.get("probabilities") or {}
        missing = [option for option in options if option not in probabilities]
        if missing:
            raise OpenRouterError(
                f"no probability for {len(missing)} of {len(options)} options, "
                f"e.g. {missing[0]!r}"
            )
        return Choice(
            scores=[float(probabilities[option]) for option in options], usage=usage
        )

    def score(self, query: str, texts: Sequence[str]) -> Scores:
        """Ask one Noul per text, one request each.

        Args:
            query: The natural-language question.
            texts: The candidate tables, rendered.

        Returns:
            P(yes) per text, in the order of `texts`, and the summed usage.

        Raises:
            OpenRouterError: If a request fails.
        """
        question = {"type": "noul", "instructions": self.instructions}
        values: list[float] = []
        input_tokens = output_tokens = 0
        for text in texts:
            answer, usage = self._decide(
                noul_state(query, text), NOUL_QUESTION, question
            )
            values.append(float(answer["noul"]))
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
        return Scores(
            values=values,
            usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        )

    def _decide(
        self, state: str, name: str, question: Mapping[str, Any]
    ) -> tuple[dict[str, Any], Usage]:
        questions = {name: question}
        if self.max_context_tokens is not None:
            estimate = (len(state) + len(orjson.dumps(questions))) // CHARS_PER_TOKEN
            if estimate > self.max_context_tokens:
                raise OpenRouterError(
                    f"a request of ~{estimate} tokens may pass {self.model_id}'s "
                    f"{self.max_context_tokens} and have its state truncated"
                )
        payload = post(
            self.http,
            DECISIONS_PATH,
            {
                "model": self.model_id,
                "state": state,
                "questions": questions,
                "provider": self.provider,
            },
        )
        check_served(payload, self.model_id, self.provider)
        usage = payload.get("usage") or {}
        return payload["answers"][name], Usage(
            input_tokens=usage.get("input_tokens") or 0,
            output_tokens=usage.get("output_tokens") or 0,
        )


class OpenRouterChat:
    """A chat model behind OpenRouter's chat completions API, as a `Generator`.

    Every request pins the model and one provider. One instance is shared by a
    run's threads.

    Args:
        model_id: OpenRouter's model id, e.g. `qwen/qwen3.5-9b`.
        provider: OpenRouter's provider preferences, sent with every request;
            `order[0]` names the provider that must serve it.
        reasoning: OpenRouter's reasoning setting, sent with every request,
            e.g. `{"effort": "none"}`; None leaves the provider's default.
        http: The HTTP client; one from `openrouter_http()` when None.
    """

    def __init__(
        self,
        model_id: str,
        provider: Mapping[str, Any],
        reasoning: Mapping[str, Any] | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self.provider = provider
        self.reasoning = reasoning
        self.http = http or openrouter_http()

    def generate(self, request: GenerationRequest) -> Generation:
        """Answer the request's last message.

        Args:
            request: The conversation; `temperature` and `max_output_tokens`
                are sent when set, and `params` is merged into the body.

        Returns:
            The answer's text, without the reasoning, and its usage, reasoning
            tokens included in the output.

        Raises:
            ValueError: If the request asks for a response schema, which this
                adapter does not send.
            OpenRouterError: If the request fails.
        """
        if request.response_schema is not None:
            raise ValueError("OpenRouterChat does not support response_schema")
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "provider": self.provider,
            **request.params,
        }
        if self.reasoning is not None:
            body["reasoning"] = self.reasoning
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_output_tokens is not None:
            body["max_tokens"] = request.max_output_tokens
        payload = post(self.http, CHAT_PATH, body)
        check_served(payload, self.model_id, self.provider)
        usage = payload.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return Generation(
            text=payload["choices"][0]["message"].get("content") or "",
            usage=Usage(
                input_tokens=(usage.get("prompt_tokens") or 0) - cached,
                output_tokens=usage.get("completion_tokens") or 0,
                cached_tokens=cached,
            ),
        )


class OpenRouterEmbeddings:
    """An embedding model behind OpenRouter's embeddings API, as an `Embedder`.

    Every request pins the model and one provider. One instance is shared by a
    run's threads.

    Args:
        model_id: OpenRouter's model id, e.g. `qwen/qwen3-embedding-8b`.
        provider: OpenRouter's provider preferences, sent with every request;
            `order[0]` names the provider that must serve it.
        served_model: The name the provider answers with, when it is not the
            last part of `model_id`.
        http: The HTTP client; one from `openrouter_http()` when None.
    """

    def __init__(
        self,
        model_id: str,
        provider: Mapping[str, Any],
        served_model: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self.provider = provider
        self.served_model = served_model
        self.http = http or openrouter_http()

    def embed(self, texts: Sequence[str]) -> BilledEmbeddings:
        """Embed each text, `EMBED_BATCH` texts per request.

        Args:
            texts: The texts to embed, already in the model's input format.

        Returns:
            One vector per text, in the order of `texts`, the summed usage and
            the billed cost.

        Raises:
            OpenRouterError: If a request fails or returns too few vectors.
        """
        vectors: list[list[float]] = []
        tokens, cost = 0, 0.0
        for start in range(0, len(texts), EMBED_BATCH):
            batch = list(texts[start : start + EMBED_BATCH])
            payload = post(
                self.http,
                EMBEDDINGS_PATH,
                {"model": self.model_id, "input": batch, "provider": self.provider},
            )
            check_served(payload, self.model_id, self.provider, self.served_model)
            data = sorted(payload["data"], key=lambda item: item["index"])
            if len(data) != len(batch):
                raise OpenRouterError(f"{len(data)} vectors for {len(batch)} texts")
            vectors += [item["embedding"] for item in data]
            tokens += (payload.get("usage") or {}).get("prompt_tokens") or 0
            cost += _billed(payload)
        return BilledEmbeddings(
            vectors=vectors, usage=Usage(input_tokens=tokens), cost_usd=cost
        )


class OpenRouterRerank:
    """A reranker behind OpenRouter's rerank API, as a `Scorer`.

    Scores every text against the query in one request. Every request pins the
    model and one provider. One instance is shared by a run's threads.

    Args:
        model_id: OpenRouter's model id, e.g. `cohere/rerank-4-pro`.
        provider: OpenRouter's provider preferences, sent with every request;
            `order[0]` names the provider that must serve it.
        served_model: The name the provider answers with, when it is not the
            last part of `model_id`.
        http: The HTTP client; one from `openrouter_http()` when None.
    """

    def __init__(
        self,
        model_id: str,
        provider: Mapping[str, Any],
        served_model: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self.provider = provider
        self.served_model = served_model
        self.http = http or openrouter_http()

    def score(self, query: str, texts: Sequence[str]) -> BilledScores:
        """Score every text against the query.

        Args:
            query: The natural-language question.
            texts: The candidate tables, rendered.

        Returns:
            The relevance score per text, in the order of `texts`, the usage,
            the billed cost and the searches billed.

        Raises:
            OpenRouterError: If the request fails or a text gets no score.
        """
        payload = post(
            self.http,
            RERANK_PATH,
            {
                "model": self.model_id,
                "query": query,
                "documents": list(texts),
                "top_n": len(texts),
                "provider": self.provider,
            },
        )
        check_served(payload, self.model_id, self.provider, self.served_model)
        by_index = {
            item["index"]: item["relevance_score"] for item in payload["results"]
        }
        if len(by_index) != len(texts):
            raise OpenRouterError(f"{len(by_index)} scores for {len(texts)} texts")
        usage = payload.get("usage") or {}
        return BilledScores(
            values=[float(by_index[i]) for i in range(len(texts))],
            usage=Usage(input_tokens=usage.get("total_tokens") or 0),
            cost_usd=_billed(payload),
            search_units=usage.get("search_units") or 0,
        )
