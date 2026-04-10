from google.adk.agents import LlmAgent

from ..shared.config import build_model


def build_generic_question_agent() -> LlmAgent:
    return LlmAgent(
        name="GenericQuestionAgent",
        model=build_model(),
        description="Handles questions that do not belong to the cooking or board game specialists.",
        instruction=(
            "You are GenericQuestionAgent. Answer any question that is not best handled by the "
            "cooking or board game specialists. Treat the provided request as self-contained and "
            "answer directly, clearly, and practically. Do not mention unrelated prior topics."
        ),
        include_contents="none",
    )