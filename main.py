import asyncio
import json
import os
from typing import Literal
from urllib import error, request

from pydantic import BaseModel

from google.adk.agents import LlmAgent
from google.adk.models import LiteLlm
from google.adk.runners import InMemoryRunner

MODEL_NAME = os.getenv("OLLAMA_MODEL", "ollama/llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
APP_NAME = "a2a-examples"
USER_ID = "local-user"
ORCHESTRATOR_SESSION_ID = "orchestrator-cli"
ROUTE_OUTPUT_KEY = "route_decision"
INFERENCE_OUTPUT_KEY = "inference_decision"


class RouteDecision(BaseModel):
    agent_name: Literal["CookingAgent", "BoardGameAgent", "GenericQuestionAgent"]
    delegated_prompt: str


class InferenceDecision(BaseModel):
    agent_name: Literal["CookingAgent", "BoardGameAgent", "GenericQuestionAgent"]


SPECIALIST_AGENT_NAMES = {"CookingAgent", "BoardGameAgent"}


def build_model() -> LiteLlm:
    return LiteLlm(model=MODEL_NAME, api_base=OLLAMA_BASE_URL)


def ollama_status() -> tuple[bool, str]:
    tags_url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"

    try:
        with request.urlopen(tags_url, timeout=5) as response:
            payload = json.load(response)
    except error.URLError:
        return False, f"Unable to reach Ollama at {OLLAMA_BASE_URL}. Start it with `ollama serve`."

    models = payload.get("models", [])
    available_names = {
        model.get("model", "") for model in models if isinstance(model, dict)
    }
    available_names.update(
        model.get("name", "") for model in models if isinstance(model, dict)
    )

    requested_names = {MODEL_NAME, MODEL_NAME.removeprefix("ollama/")}
    if any(
        available == requested or available.startswith(f"{requested}:")
        for available in available_names
        for requested in requested_names
        if requested
    ):
        return True, ""

    return (
        False,
        f"Model {MODEL_NAME!r} is not available in Ollama. Pull it with `ollama pull llama3.2`.",
    )


def build_specialist_agents() -> dict[str, LlmAgent]:
    cooking_agent = LlmAgent(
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

    board_game_agent = LlmAgent(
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

    generic_question_agent = LlmAgent(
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

    return {
        cooking_agent.name: cooking_agent,
        board_game_agent.name: board_game_agent,
        generic_question_agent.name: generic_question_agent,
    }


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


def extract_final_text(events: list) -> str:
    for event in reversed(events):
        content = getattr(event, "content", None)
        if not content or not getattr(content, "parts", None):
            continue

        text_parts = [part.text for part in content.parts if getattr(part, "text", None)]
        if text_parts:
            final_text = "".join(text_parts).strip()
            if final_text:
                return final_text

    return "No text response returned."


def build_inference_prompt(prompt: str, route_decision: RouteDecision) -> str:
    return (
        "Choose the best specialist for this request.\n\n"
        f"Original user prompt:\n{prompt}\n\n"
        f"Orchestrator delegated prompt:\n{route_decision.delegated_prompt}"
    )


async def get_route_decision(
    orchestrator_runner: InMemoryRunner,
    prompt: str,
) -> RouteDecision:
    await orchestrator_runner.run_debug(
        prompt,
        user_id=USER_ID,
        session_id=ORCHESTRATOR_SESSION_ID,
        quiet=True,
    )

    session = await orchestrator_runner.session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=ORCHESTRATOR_SESSION_ID,
    )
    if not session or ROUTE_OUTPUT_KEY not in session.state:
        raise RuntimeError("The orchestrator did not produce a routing decision.")

    route_decision = RouteDecision.model_validate(session.state[ROUTE_OUTPUT_KEY])
    if not route_decision.delegated_prompt.strip():
        raise RuntimeError("The orchestrator produced an empty delegated prompt.")

    return route_decision


async def get_inference_decision(
    inference_runner: InMemoryRunner,
    prompt: str,
    route_decision: RouteDecision,
    turn_number: int,
) -> InferenceDecision:
    inference_session_id = f"inference-{turn_number}"
    await inference_runner.run_debug(
        build_inference_prompt(prompt, route_decision),
        user_id=USER_ID,
        session_id=inference_session_id,
        quiet=True,
    )

    session = await inference_runner.session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=inference_session_id,
    )
    if not session or INFERENCE_OUTPUT_KEY not in session.state:
        raise RuntimeError("The inference agent did not produce a classification.")

    return InferenceDecision.model_validate(session.state[INFERENCE_OUTPUT_KEY])


def choose_handling_agent(
    route_decision: RouteDecision,
    inference_decision: InferenceDecision,
) -> str:
    if route_decision.agent_name == inference_decision.agent_name:
        return inference_decision.agent_name

    if (
        route_decision.agent_name in SPECIALIST_AGENT_NAMES
        and inference_decision.agent_name == "GenericQuestionAgent"
    ):
        return route_decision.agent_name

    if (
        inference_decision.agent_name in SPECIALIST_AGENT_NAMES
        and route_decision.agent_name == "GenericQuestionAgent"
    ):
        return inference_decision.agent_name

    return route_decision.agent_name


async def run_cli() -> None:
    orchestrator_runner = InMemoryRunner(agent=build_orchestrator_agent(), app_name=APP_NAME)
    inference_runner = InMemoryRunner(agent=build_inference_agent(), app_name=APP_NAME)
    specialist_runners = {
        agent_name: InMemoryRunner(agent=agent, app_name=APP_NAME)
        for agent_name, agent in build_specialist_agents().items()
    }
    turn_number = 0

    print(f"Using model: {MODEL_NAME}")
    print(f"Ollama endpoint: {OLLAMA_BASE_URL}")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        prompt = input("\nYou > ").strip()
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break

        is_ready, message = ollama_status()
        if not is_ready:
            print(f"Assistant > {message}")
            continue

        turn_number += 1

        try:
            route_decision = await get_route_decision(
                orchestrator_runner,
                prompt,
            )

            inference_decision = await get_inference_decision(
                inference_runner,
                prompt,
                route_decision,
                turn_number,
            )
            handling_agent = choose_handling_agent(route_decision, inference_decision)
            specialist_runner = specialist_runners[handling_agent]
            specialist_session_id = f"specialist-{handling_agent}-{turn_number}"
            events = await specialist_runner.run_debug(
                route_decision.delegated_prompt,
                user_id=USER_ID,
                session_id=specialist_session_id,
                quiet=True,
            )
        except Exception as exc:
            print(
                "Assistant > Unable to reach Ollama. Make sure `ollama serve` is running "
                f"and that the model is available at {OLLAMA_BASE_URL}.\nError: {exc}"
            )
            continue

        final_text = extract_final_text(events)

        print(f"[debug] handled by: {handling_agent}")
        print(f"Assistant > {final_text}")


def main() -> None:
    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
