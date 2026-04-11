import json
import os
from pathlib import Path
from typing import Any
from urllib import error, request

from google.adk.models import LiteLlm

MODEL_NAME = os.getenv("OLLAMA_MODEL", "ollama/llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
APP_NAME = "a2a-examples"
ROUTE_OUTPUT_KEY = "route_decision"
INFERENCE_OUTPUT_KEY = "inference_decision"
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000")
A2A_TIMEOUT_SECONDS = float(os.getenv("A2A_TIMEOUT_SECONDS", "60"))
SPECIALIST_CONFIG_PATH = Path(
    os.getenv("SPECIALIST_CONFIG_PATH", "config/specialists.yaml")
)


def build_model(
    model_name: str | None = None,
    api_base: str | None = None,
    provider_settings: dict[str, Any] | None = None,
) -> LiteLlm:
    settings = dict(provider_settings or {})
    return LiteLlm(
        model=model_name or MODEL_NAME,
        api_base=api_base or OLLAMA_BASE_URL,
        **settings,
    )


def ollama_status(
    model_name: str | None = None,
    api_base: str | None = None,
    timeout_seconds: float = 5.0,
) -> tuple[bool, str]:
    resolved_model_name = model_name or MODEL_NAME
    resolved_api_base = api_base or OLLAMA_BASE_URL
    tags_url = f"{resolved_api_base.rstrip('/')}/api/tags"

    try:
        with request.urlopen(tags_url, timeout=timeout_seconds) as response:
            payload = json.load(response)
    except error.URLError:
        return False, f"Unable to reach Ollama at {resolved_api_base}. Start it with `ollama serve`."

    models = payload.get("models", [])
    available_names = {
        model.get("model", "") for model in models if isinstance(model, dict)
    }
    available_names.update(
        model.get("name", "") for model in models if isinstance(model, dict)
    )

    requested_names = {resolved_model_name, resolved_model_name.removeprefix("ollama/")}
    if any(
        available == requested or available.startswith(f"{requested}:")
        for available in available_names
        for requested in requested_names
        if requested
    ):
        return True, ""

    return (
        False,
        f"Model {resolved_model_name!r} is not available in Ollama. Pull it with `ollama pull {resolved_model_name.removeprefix('ollama/')}`.",
    )


def http_status(
    url: str,
    *,
    timeout_seconds: float = 5.0,
    expected_status: int = 200,
) -> tuple[bool, str]:
    try:
        with request.urlopen(url, timeout=timeout_seconds) as response:
            status_code = response.getcode()
    except error.URLError:
        return False, f"Unable to reach backend readiness endpoint at {url}."

    if status_code == expected_status:
        return True, ""

    return False, f"Backend readiness endpoint {url} returned HTTP {status_code}, expected {expected_status}."