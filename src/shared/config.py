import json
import os
from urllib import error, request

from google.adk.models import LiteLlm

MODEL_NAME = os.getenv("OLLAMA_MODEL", "ollama/llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
APP_NAME = "a2a-examples"
ROUTE_OUTPUT_KEY = "route_decision"
INFERENCE_OUTPUT_KEY = "inference_decision"
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000")
COOKING_AGENT_URL = os.getenv("COOKING_AGENT_URL", "http://127.0.0.1:8001")
BOARD_GAME_AGENT_URL = os.getenv("BOARD_GAME_AGENT_URL", "http://127.0.0.1:8002")
GENERIC_AGENT_URL = os.getenv("GENERIC_AGENT_URL", "http://127.0.0.1:8003")
A2A_TIMEOUT_SECONDS = float(os.getenv("A2A_TIMEOUT_SECONDS", "60"))


def build_model() -> LiteLlm:
    return LiteLlm(model=MODEL_NAME, api_base=OLLAMA_BASE_URL)


def get_specialist_endpoints() -> dict[str, str]:
    return {
        "CookingAgent": COOKING_AGENT_URL,
        "BoardGameAgent": BOARD_GAME_AGENT_URL,
        "GenericQuestionAgent": GENERIC_AGENT_URL,
    }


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