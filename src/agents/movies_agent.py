from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

from ..shared.config import build_model


DEFAULT_MOVIES_INSTRUCTION = (
    "You are MoviesAgent. Answer only movies-related questions, including movies, actors, and directors. "
    "Treat the provided request as self-contained. Do not mention unrelated prior topics. "
    "Do not add greetings unless the user asks for them."
)


def build_movies_agent(
    model: LiteLlm | None = None,
    instruction: str | None = None,
) -> LlmAgent:
    return LlmAgent(
        name="MoviesAgent",
        model=model or build_model(),
        description="Handles movies-related questions, including movies, actors, and directors.",
        instruction=instruction or DEFAULT_MOVIES_INSTRUCTION,
        include_contents="none",
    )