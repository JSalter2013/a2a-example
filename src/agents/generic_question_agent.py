from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

from ..shared.config import build_model
from ..shared.tools import generate_person_name


DEFAULT_GENERIC_INSTRUCTION = (
    "You are GenericQuestionAgent. Answer any question that is not best handled by the "
    "cooking, board games, movies, or sports specialists. Treat the provided request as self-contained and "
    "If the user asks to generate a person name, call the generate_person_name tool and pass "
    "gender as MALE or FEMALE. "
    "answer directly, clearly, and practically. Do not mention unrelated prior topics."
)


def build_generic_question_agent(
    model: LiteLlm | None = None,
    instruction: str | None = None,
) -> LlmAgent:
    return LlmAgent(
        name="GenericQuestionAgent",
        model=model or build_model(),
        description="Handles questions that do not belong to the cooking, board games, movies, or sports specialists.",
        instruction=instruction or DEFAULT_GENERIC_INSTRUCTION,
        include_contents="none",
        tools=[generate_person_name],
    )