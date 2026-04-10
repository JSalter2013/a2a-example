from google.adk.agents import LlmAgent

from ..shared.config import ROUTE_OUTPUT_KEY, build_model
from ..shared.models import RouteDecision


def build_orchestrator_agent() -> LlmAgent:
    return LlmAgent(
        name="OrchestratorAgent",
        model=build_model(),
        description="Uses conversation history to choose a specialist and rewrite the request for that specialist.",
        instruction=(
            "You are the orchestrator for a multi-agent assistant. You alone keep conversational "
            "memory across turns. For each new user message, choose exactly one specialist agent and "
            "rewrite the request into a self-contained delegated prompt that includes only the context "
            "needed for that specialist to answer correctly. Resolve references like 'that', 'same as "
            "before', or follow-up requests using the conversation history you have seen. Use "
            "CookingAgent for cookery topics. Use BoardGameAgent for board game and tabletop topics. "
            "Use GenericQuestionAgent for everything else. Chess, checkmate, pieces, tabletop games, "
            "and worker placement belong to BoardGameAgent. Recipes, ingredients, pizza, baking, and "
            "kitchen technique belong to CookingAgent. Return only structured routing output."
        ),
        output_schema=RouteDecision,
        output_key=ROUTE_OUTPUT_KEY,
    )