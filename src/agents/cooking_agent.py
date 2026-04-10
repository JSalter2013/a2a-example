from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm

from ..shared.config import build_model


DEFAULT_COOKING_INSTRUCTION = (
    "You are CookingAgent. Answer only cooking and cookery questions, including recipes, "
    "ingredients, substitutions, kitchen tools, food safety, baking, and meal technique. "
    "Treat the provided request as self-contained. Do not mention unrelated prior topics. "
    "Do not add greetings unless the user asks for them."
)


def build_cooking_agent(
    model: LiteLlm | None = None,
    instruction: str | None = None,
) -> LlmAgent:
    return LlmAgent(
        name="CookingAgent",
        model=model or build_model(),
        description="Handles questions about cooking, recipes, ingredients, and kitchen technique.",
        instruction=instruction or DEFAULT_COOKING_INSTRUCTION,
        include_contents="none",
    )