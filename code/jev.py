from collections.abc import Sequence

from typesafe_sdk import Choice as JevChoice
from typesafe_sdk import Noul, TypeSafeClient

from expf.models import Choice, Scores, Usage

NOUL_QUESTION = "needed"
CHOICE_QUESTION = "table"


def noul_state(query: str, text: str) -> str:
    """Lay out a Noul state: the question and one candidate table.

    Args:
        query: The natural-language question.
        text: One table, rendered.

    Returns:
        The state text.
    """
    return f"Question: {query}\n\nTable:\n{text}"


class JevModel:
    """Jev on the TypeSafe API, as a `Chooser` (Choice) and a `Scorer` (Noul).

    Every request pins the model id, so the moving alias `jev-latest` never
    answers. One instance is shared by a run's threads.

    Args:
        model_id: The versioned model id, e.g. `jev-1.13.0`.
        instructions: The question asked of every request, from the run's
            prompt file.
        client: The TypeSafe client; one reading `TYPESAFE_API_KEY` when None.
    """

    def __init__(
        self, model_id: str, instructions: str, client: TypeSafeClient | None = None
    ) -> None:
        self.model_id = model_id
        self.instructions = instructions
        self.client = client or TypeSafeClient(model=model_id)

    def choose(self, context: str, options: Sequence[str]) -> Choice:
        """Ask one Choice over the options, in one request.

        Args:
            context: The state: the question and every candidate.
            options: The option names, in the order shown.

        Returns:
            Jev's probability per option, in the order of `options`, and the
            request's usage.

        Raises:
            KeyError: If the response lacks an option's probability.
        """
        response = self.client.system_one(
            context,
            {
                CHOICE_QUESTION: JevChoice(
                    instructions=self.instructions,
                    criteria={option: None for option in options},
                )
            },
            model=self.model_id,
        )
        probabilities = response.choices[CHOICE_QUESTION].probabilities
        return Choice(
            scores=[probabilities[option] for option in options],
            usage=_usage(response.usage.input_tokens, response.usage.output_tokens),
        )

    def score(self, query: str, texts: Sequence[str]) -> Scores:
        """Ask one Noul per text, one request each.

        Args:
            query: The natural-language question.
            texts: The candidate tables, rendered.

        Returns:
            P(yes) per text, in the order of `texts`, and the summed usage.
        """
        values: list[float] = []
        input_tokens = output_tokens = 0
        for text in texts:
            response = self.client.system_one(
                noul_state(query, text),
                {NOUL_QUESTION: Noul(instructions=self.instructions)},
                model=self.model_id,
            )
            values.append(response.nouls[NOUL_QUESTION].noul)
            input_tokens += response.usage.input_tokens or 0
            output_tokens += response.usage.output_tokens or 0
        return Scores(values=values, usage=_usage(input_tokens, output_tokens))


def _usage(input_tokens: int | None, output_tokens: int | None) -> Usage:
    return Usage(input_tokens=input_tokens or 0, output_tokens=output_tokens or 0)
