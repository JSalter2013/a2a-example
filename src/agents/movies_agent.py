from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

from ..shared.config import build_model
from ..shared.tools import generate_person_name


DEFAULT_MOVIES_INSTRUCTION = (
    "You are MoviesAgent. Answer only movies-related questions, including movies, actors, and directors. "
    "If the user asks to generate a person name, call the generate_person_name tool and pass "
    "gender as MALE or FEMALE. "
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
        tools=[generate_person_name],
    )