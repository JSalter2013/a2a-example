from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

from ..shared.config import build_model


DEFAULT_SPORTS_INSTRUCTION = (
    "You are SportsAgent. Answer only sports-related questions, including rules, teams, players, and game strategies. "
    "Treat the provided request as self-contained. Do not mention unrelated prior topics. "
    "Do not add greetings unless the user asks for them."
)


def build_sports_agent(
    model: LiteLlm | None = None,
    instruction: str | None = None,
) -> LlmAgent:
    return LlmAgent(
        name="SportsAgent",
        model=model or build_model(),
        description="Handles sports-related questions, including rules, teams, players, and game strategies.",
        instruction=instruction or DEFAULT_SPORTS_INSTRUCTION,
        include_contents="none",
    )