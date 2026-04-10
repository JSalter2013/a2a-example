from a2a.types import Role, TaskState

from src.shared.protocol import (
    build_completed_response,
    build_message_request,
    build_text_message,
    extract_message_text,
    extract_result_metadata,
    extract_result_text,
)


def test_build_message_request_creates_user_message() -> None:
    request = build_message_request(
        "How do I play chess?",
        context_id="cli-session",
        request_id="req-1",
    )

    assert request.id == "req-1"
    assert request.params.message.role == Role.user
    assert request.params.message.context_id == "cli-session"
    assert extract_message_text(request.params.message) == "How do I play chess?"


def test_build_completed_response_contains_task_text_and_metadata() -> None:
    response = build_completed_response(
        "req-1",
        task_id="task-1",
        context_id="cli-session",
        text="Use the center pawns first.",
        metadata={"handled_by": "BoardGameAgent"},
    )

    result = response.root.result
    assert result.id == "task-1"
    assert result.status.state == TaskState.completed
    assert extract_result_text(result) == "Use the center pawns first."
    assert extract_result_metadata(result)["handled_by"] == "BoardGameAgent"
    assert result.artifacts[0].name == "response.txt"


def test_extract_result_text_falls_back_to_artifact_text() -> None:
    response = build_completed_response(
        "req-2",
        task_id="task-2",
        context_id="cli-session",
        text="Bake in a water bath.",
        artifact_name="notes.txt",
    )

    result = response.root.result
    result.status.message = None

    assert extract_result_text(result) == "Bake in a water bath."


def test_extract_message_text_handles_direct_message() -> None:
    message = build_text_message(
        "How to bake a vanilla cheesecake?",
        role=Role.user,
        context_id="cli-session",
    )

    assert extract_message_text(message) == "How to bake a vanilla cheesecake?"