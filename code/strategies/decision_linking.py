from expf.core import register
from lab.openrouter import OpenRouterDecisions
from lab.strategies.jev_linking import DecisionModel, JevLinking


@register("decision_linking")
class DecisionLinking(JevLinking):
    """A decision model behind OpenRouter as a zero-shot table linker.

    `jev_linking` with another client: the same tasks, readouts, gates and
    tie-aware metrics, asked of the model in `config.model.id` through
    OpenRouter's Decisions router. `config.model.params` carries `provider`,
    OpenRouter's provider preferences, and, for a model that truncates a long
    state, `max_context_tokens`.
    """

    def build_client(self) -> DecisionModel:
        """Build the OpenRouter adapter, pinned to the run's model and provider.

        Returns:
            The adapter, asking the question in the run's prompt file.

        Raises:
            ValueError: If the config names no model or no provider.
        """
        params = self.config.model.params
        if not self.model_id or "provider" not in params:
            raise ValueError(
                "decision_linking needs config.model.id and "
                "config.model.params['provider']"
            )
        instructions = "\n".join(self.config.prompt.load(self.ctx.root)).strip()
        return OpenRouterDecisions(
            self.model_id,
            instructions,
            params["provider"],
            params.get("max_context_tokens"),
        )
