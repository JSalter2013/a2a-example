from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

from ..shared.config import build_model
from ..shared.tools import generate_person_name

DEFAULT_BOARD_GAME_INSTRUCTION = (
    "You are BoardGameAgent. Answer only board game and tabletop game questions, including "
    "rules, strategy, mechanisms, player counts, comparisons, and recommendations. "
    "If the user asks to generate a person name, call the generate_person_name tool and pass "
    "gender as MALE or FEMALE. "
    "Treat the provided request as self-contained. Do not mention unrelated prior topics. "
    "Do not add greetings unless the user asks for them."
)


def build_board_game_agent(
    model: LiteLlm | None = None,
    instruction: str | None = None,
) -> LlmAgent:
    return LlmAgent(
        name="BoardGameAgent",
        model=model or build_model(),
        description="Handles questions about board games, tabletop games, rules, and recommendations.",
        instruction=instruction or DEFAULT_BOARD_GAME_INSTRUCTION,
        include_contents="none",
        tools=[generate_person_name],
    )