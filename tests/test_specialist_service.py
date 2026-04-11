from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.a2a import specialist_service
from src.shared.container import RuntimeContainer
from src.shared.plugins import SpecialistPluginConfig, SpecialistPluginSettings, SpecialistRegistry
from src.shared.protocol import build_message_request


@pytest.fixture
def specialist_runner() -> MagicMock:
    return MagicMock(name="specialist_runner")


@pytest.fixture
def specialist_builder() -> MagicMock:
    return MagicMock(name="agent_builder", return_value=MagicMock(name="agent"))


@pytest.fixture
def specialist_registry(specialist_builder: MagicMock) -> SpecialistRegistry:
    settings = SpecialistPluginSettings(
        specialists=[
            SpecialistPluginConfig(
                id="board-game",
                agent_name="BoardGameAgent",
                endpoint="http://127.0.0.1:8002",
                description="Board-game specialist",
                builder="tests.test_specialist_service:build_specialist_agent",
                instruction="Board game instruction.",
                routing_description="Board games and tabletop questions.",
                skills=[],
            ),
            SpecialistPluginConfig(
                id="generic",
                agent_name="GenericQuestionAgent",
                endpoint="http://127.0.0.1:8003",
                description="Fallback specialist",
                builder="tests.test_specialist_service:build_specialist_agent",
                instruction="Generic instruction.",
                routing_description="Fallback specialist.",
                fallback=True,
                skills=[],
            ),
        ]
    )
    return SpecialistRegistry(settings)


def build_specialist_agent(model=None, instruction=None) -> MagicMock:
    return MagicMock(name="agent")


@pytest.fixture
def specialist_app(
    monkeypatch: pytest.MonkeyPatch,
    specialist_runner: MagicMock,
    specialist_registry: SpecialistRegistry,
):
    monkeypatch.setattr(
        specialist_service,
        "run_text_agent",
        AsyncMock(return_value="Control the center and develop pieces."),
    )
    container = RuntimeContainer(
        registry=specialist_registry,
        runner_factory=MagicMock(return_value=specialist_runner),
        backend_status_checker=lambda plugin: (True, f"{plugin.agent_name} ready"),
    )
    plugin = specialist_registry.get_by_id("board-game")
    assert plugin is not None
    return specialist_service.create_specialist_app_from_plugin(plugin, container=container)


@pytest.fixture
def user_request_payload() -> dict:
    return build_message_request(
        "How do I play chess?",
        context_id="cli-session",
        request_id="req-1",
    ).model_dump(mode="json", by_alias=True, exclude_none=True)


def test_specialist_service_returns_completed_task(specialist_app, user_request_payload: dict) -> None:
    with TestClient(specialist_app) as client:
        response = client.post("/", json=user_request_payload)

    assert response.status_code == 200
    payload = response.json()
    assert payload["result"]["status"]["state"] == "completed"
    assert payload["result"]["status"]["message"]["metadata"]["handled_by"] == "BoardGameAgent"
    assert payload["result"]["artifacts"][0]["name"] == "response.txt"


def test_specialist_service_rejects_empty_prompt(specialist_app: object) -> None:
    request = build_message_request("", context_id="cli-session", request_id="req-2")

    with TestClient(specialist_app) as client:
        response = client.post("/", json=request.model_dump(mode="json", by_alias=True, exclude_none=True))

    assert response.status_code == 200
    payload = response.json()
    assert payload["error"]["message"] == "The request message was empty."


def test_specialist_health_uses_plugin_backend_status(
    specialist_runner: MagicMock,
    specialist_registry: SpecialistRegistry,
) -> None:
    container = RuntimeContainer(
        registry=specialist_registry,
        runner_factory=MagicMock(return_value=specialist_runner),
        backend_status_checker=lambda plugin: (False, f"{plugin.model.provider} backend unavailable"),
    )
    plugin = specialist_registry.get_by_id("board-game")
    assert plugin is not None
    app = specialist_service.create_specialist_app_from_plugin(plugin, container=container)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "agent": "BoardGameAgent",
        "provider": "ollama",
        "detail": "ollama backend unavailable",
    }


def test_specialist_service_shortcuts_explicit_name_generation(
    monkeypatch: pytest.MonkeyPatch,
    specialist_runner: MagicMock,
    specialist_registry: SpecialistRegistry,
) -> None:
    run_text_agent_mock = AsyncMock(return_value="unused")
    monkeypatch.setattr(specialist_service, "run_text_agent", run_text_agent_mock)
    monkeypatch.setattr(specialist_service, "generate_person_name", lambda gender: "John Doe")

    container = RuntimeContainer(
        registry=specialist_registry,
        runner_factory=MagicMock(return_value=specialist_runner),
        backend_status_checker=lambda plugin: (True, f"{plugin.agent_name} ready"),
    )
    plugin = specialist_registry.get_by_id("board-game")
    assert plugin is not None
    app = specialist_service.create_specialist_app_from_plugin(plugin, container=container)

    request = build_message_request(
        "Please generate me a male person's name.",
        context_id="cli-session",
        request_id="req-3",
    )

    with TestClient(app) as client:
        response = client.post("/", json=request.model_dump(mode="json", by_alias=True, exclude_none=True))

    assert response.status_code == 200
    payload = response.json()
    assert payload["result"]["status"]["state"] == "completed"
    assert payload["result"]["status"]["message"]["parts"][0]["text"] == "John Doe"
    run_text_agent_mock.assert_not_awaited()