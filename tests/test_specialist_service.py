from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.a2a import specialist_service
from src.shared.protocol import build_message_request


@pytest.fixture
def specialist_runner() -> MagicMock:
    return MagicMock(name="specialist_runner")


@pytest.fixture
def specialist_builder() -> MagicMock:
    return MagicMock(name="agent_builder", return_value=MagicMock(name="agent"))


@pytest.fixture
def specialist_app(monkeypatch: pytest.MonkeyPatch, specialist_runner: MagicMock, specialist_builder: MagicMock):
    monkeypatch.setattr(specialist_service, "InMemoryRunner", MagicMock(return_value=specialist_runner))
    monkeypatch.setattr(
        specialist_service,
        "run_text_agent",
        AsyncMock(return_value="Control the center and develop pieces."),
    )
    return specialist_service.create_specialist_app(
        agent_name="BoardGameAgent",
        description="Board-game specialist",
        endpoint="http://127.0.0.1:8002",
        agent_builder=specialist_builder,
        skills=[],
    )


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