from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.a2a import orchestrator_service
from src.shared.container import RuntimeContainer
from src.shared.plugins import SpecialistPluginConfig, SpecialistPluginSettings, SpecialistRegistry
from src.shared.protocol import build_completed_response, build_message_request
from src.shared.models import InferenceDecision, RouteDecision


@pytest.fixture
def orchestrator_runner() -> MagicMock:
    return MagicMock(name="orchestrator_runner")


@pytest.fixture
def inference_runner() -> MagicMock:
    return MagicMock(name="inference_runner")


@pytest.fixture
def a2a_client_mock() -> MagicMock:
    client = MagicMock(name="a2a_client")
    client.close = AsyncMock()
    client.send_message = AsyncMock(
        return_value=build_completed_response(
            "req-specialist",
            task_id="task-1",
            context_id="cli-session",
            text="Start by learning how the pieces move.",
            metadata={"handled_by": "BoardGameAgent"},
        ).root.result
    )
    return client


@pytest.fixture
def specialist_registry() -> SpecialistRegistry:
    settings = SpecialistPluginSettings(
        specialists=[
            SpecialistPluginConfig(
                id="cooking",
                agent_name="CookingAgent",
                endpoint="http://127.0.0.1:8001",
                description="Cooking specialist",
                builder="src.agents.cooking_agent:build_cooking_agent",
                routing_description="Cooking and baking questions.",
                skills=[],
            ),
            SpecialistPluginConfig(
                id="board-game",
                agent_name="BoardGameAgent",
                endpoint="http://127.0.0.1:8002",
                description="Board game specialist",
                builder="src.agents.board_game_agent:build_board_game_agent",
                routing_description="Board game, chess, and tabletop questions.",
                skills=[],
            ),
            SpecialistPluginConfig(
                id="generic",
                agent_name="GenericQuestionAgent",
                endpoint="http://127.0.0.1:8003",
                description="Generic specialist",
                builder="src.agents.generic_question_agent:build_generic_question_agent",
                routing_description="Fallback specialist.",
                fallback=True,
                skills=[],
            ),
        ]
    )
    return SpecialistRegistry(settings)


@pytest.fixture
def orchestrator_app(
    monkeypatch: pytest.MonkeyPatch,
    orchestrator_runner: MagicMock,
    inference_runner: MagicMock,
    a2a_client_mock: MagicMock,
    specialist_registry: SpecialistRegistry,
):
    monkeypatch.setattr(
        orchestrator_service,
        "run_structured_agent",
        AsyncMock(
            side_effect=[
                RouteDecision(
                    agent_name="BoardGameAgent",
                    delegated_prompt="Explain the basic rules of chess for a beginner.",
                ),
                InferenceDecision(agent_name="BoardGameAgent"),
            ]
        ),
    )
    container = RuntimeContainer(
        registry=specialist_registry,
        runner_factory=MagicMock(side_effect=[orchestrator_runner, inference_runner]),
        a2a_client_factory=MagicMock(return_value=a2a_client_mock),
        ollama_status_checker=lambda: (True, ""),
    )
    return orchestrator_service.create_orchestrator_app("http://127.0.0.1:8000", container=container)


@pytest.fixture
def orchestrator_request_payload() -> dict:
    return build_message_request(
        "How do I play chess?",
        context_id="cli-session",
        request_id="req-1",
    ).model_dump(mode="json", by_alias=True, exclude_none=True)


def test_orchestrator_routes_to_specialist(
    orchestrator_app,
    orchestrator_request_payload: dict,
    a2a_client_mock: MagicMock,
) -> None:
    with TestClient(orchestrator_app) as client:
        response = client.post("/", json=orchestrator_request_payload)

    assert response.status_code == 200
    payload = response.json()
    assert payload["result"]["status"]["state"] == "completed"
    assert payload["result"]["metadata"]["handled_by"] == "BoardGameAgent"
    assert payload["result"]["metadata"]["route_agent"] == "BoardGameAgent"
    assert payload["result"]["metadata"]["inference_agent"] == "BoardGameAgent"
    a2a_client_mock.send_message.assert_awaited_once()


def test_orchestrator_returns_error_for_empty_prompt(orchestrator_app) -> None:
    request = build_message_request("", context_id="cli-session", request_id="req-2")

    with TestClient(orchestrator_app) as client:
        response = client.post("/", json=request.model_dump(mode="json", by_alias=True, exclude_none=True))

    assert response.status_code == 200
    assert response.json()["error"]["message"] == "The request message was empty."