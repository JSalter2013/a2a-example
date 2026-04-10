from google.adk.agents import LlmAgent

from ..shared.config import build_model


def build_cooking_agent() -> LlmAgent:
    return LlmAgent(
        name="CookingAgent",
        model=build_model(),
        description="Handles questions about cooking, recipes, ingredients, and kitchen technique.",
        instruction=(
            "You are CookingAgent. Answer only cooking and cookery questions, including recipes, "
            "ingredients, substitutions, kitchen tools, food safety, baking, and meal technique. "
            "Treat the provided request as self-contained. Do not mention unrelated prior topics. "
            "Do not add greetings unless the user asks for them."
        ),
        include_contents="none",
    )