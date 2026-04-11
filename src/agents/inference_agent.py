from google.adk.agents import LlmAgent

from ..shared.config import INFERENCE_OUTPUT_KEY, build_model
from ..shared.models import InferenceDecision
from ..shared.plugins import SpecialistRegistry


def build_inference_agent(registry: SpecialistRegistry) -> LlmAgent:
    return LlmAgent(
        name="InferenceAgent",
        model=build_model(),
        description="Classifies which specialist agent should answer the current request.",
        instruction=(
            "You are InferenceAgent. Choose exactly one specialist agent for the current request. "
            "The input may include the original user prompt and the orchestrator's rewritten delegated "
            "prompt. Prefer the most semantically correct configured specialist from the list below and "
            "return exactly one configured agent name.\n\n"
            f"{registry.build_routing_guidance()}\n\n"
            "Return only structured output."
        ),
        include_contents="none",
        output_schema=InferenceDecision,
        output_key=INFERENCE_OUTPUT_KEY,
    )