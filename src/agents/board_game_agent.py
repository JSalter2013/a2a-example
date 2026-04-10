from google.adk.agents import LlmAgent

from ..shared.config import build_model


def build_board_game_agent() -> LlmAgent:
    return LlmAgent(
        name="BoardGameAgent",
        model=build_model(),
        description="Handles questions about board games, tabletop games, rules, and recommendations.",
        instruction=(
            "You are BoardGameAgent. Answer only board game and tabletop game questions, including "
            "rules, strategy, mechanisms, player counts, comparisons, and recommendations. "
            "Treat the provided request as self-contained. Do not mention unrelated prior topics. "
            "Do not add greetings unless the user asks for them."
        ),
        include_contents="none",
    )