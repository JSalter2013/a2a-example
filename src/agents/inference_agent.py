from google.adk.agents import LlmAgent

from ..shared.config import INFERENCE_OUTPUT_KEY, build_model
from ..shared.models import InferenceDecision


def build_inference_agent() -> LlmAgent:
    return LlmAgent(
        name="InferenceAgent",
        model=build_model(),
        description="Classifies which specialist agent should answer the current request.",
        instruction=(
            "You are InferenceAgent. Choose exactly one specialist agent for the current request. "
            "Use CookingAgent for cooking, recipes, ingredients, meal prep, kitchen technique, or "
            "food-related questions. Use BoardGameAgent for board games, tabletop games, chess, "
            "checkmate, pieces, rules, strategy, cards, or worker placement. Use "
            "GenericQuestionAgent for everything else. The input may include the original user prompt "
            "and the orchestrator's rewritten delegated prompt. Prefer the most semantically correct "
            "specialist. Return only structured output."
        ),
        include_contents="none",
        output_schema=InferenceDecision,
        output_key=INFERENCE_OUTPUT_KEY,
    )