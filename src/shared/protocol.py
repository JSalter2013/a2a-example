from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    Artifact,
    InternalError,
    InvalidParamsError,
    JSONRPCErrorResponse,
    Message,
    MessageSendParams,
    Role,
    SendMessageRequest,
    SendMessageResponse,
    SendMessageSuccessResponse,
    Task,
    TaskState,
    TaskStatus,
    TextPart,
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _text_from_parts(parts: list[Any]) -> str:
    text_parts = []
    for part in parts:
        candidate = getattr(part, "root", part)
        if isinstance(candidate, TextPart):
            text_parts.append(candidate.text)
    return "".join(text_parts).strip()


def build_text_message(
    text: str,
    *,
    role: Role,
    context_id: str | None = None,
    task_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Message:
    return Message(
        messageId=str(uuid4()),
        contextId=context_id,
        taskId=task_id,
        role=role,
        parts=[TextPart(text=text)],
        metadata=metadata,
    )


def extract_message_text(message: Message | None) -> str:
    if message is None:
        return ""

    return _text_from_parts(message.parts)


def build_text_artifact(
    text: str,
    *,
    name: str = "response.txt",
    artifact_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Artifact:
    return Artifact(
        artifactId=artifact_id or str(uuid4()),
        name=name,
        parts=[TextPart(text=text)],
        metadata=metadata,
    )


def build_agent_card(
    *,
    name: str,
    description: str,
    url: str,
    skills: list[AgentSkill],
    version: str = "0.1.0",
) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        url=url,
        version=version,
        capabilities=AgentCapabilities(
            streaming=False,
            pushNotifications=False,
            stateTransitionHistory=False,
        ),
        defaultInputModes=["text/plain"],
        defaultOutputModes=["text/plain"],
        skills=skills,
        preferredTransport="JSONRPC",
    )


def build_message_request(
    text: str,
    *,
    context_id: str,
    metadata: dict[str, Any] | None = None,
    task_id: str | None = None,
    request_id: str | None = None,
) -> SendMessageRequest:
    return SendMessageRequest(
        id=request_id or str(uuid4()),
        params=MessageSendParams(
            message=build_text_message(
                text,
                role=Role.user,
                context_id=context_id,
                task_id=task_id,
                metadata=metadata,
            ),
            metadata=metadata,
        ),
    )


def build_task(
    *,
    task_id: str,
    context_id: str,
    state: TaskState,
    message: Message | None = None,
    artifacts: list[Artifact] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Task:
    return Task(
        id=task_id,
        contextId=context_id,
        status=TaskStatus(
            state=state,
            message=message,
            timestamp=utc_timestamp(),
        ),
        artifacts=artifacts,
        metadata=metadata,
    )


def build_completed_task(
    *,
    task_id: str,
    context_id: str,
    text: str,
    metadata: dict[str, Any] | None = None,
    artifacts: list[Artifact] | None = None,
    artifact_name: str | None = "response.txt",
) -> Task:
    if artifacts is None and artifact_name is not None:
        artifacts = [
            build_text_artifact(
                text,
                name=artifact_name,
                metadata=metadata,
            )
        ]

    return build_task(
        task_id=task_id,
        context_id=context_id,
        state=TaskState.completed,
        message=build_text_message(
            text,
            role=Role.agent,
            context_id=context_id,
            task_id=task_id,
            metadata=metadata,
        ),
        artifacts=artifacts,
        metadata=metadata,
    )


def build_success_response(
    request_id: str | int | None,
    result: Task | Message,
) -> SendMessageResponse:
    return SendMessageResponse(
        SendMessageSuccessResponse(
            id=request_id,
            result=result,
        )
    )


def build_completed_response(
    request_id: str | int | None,
    *,
    task_id: str,
    context_id: str,
    text: str,
    metadata: dict[str, Any] | None = None,
    artifacts: list[Artifact] | None = None,
    artifact_name: str | None = "response.txt",
) -> SendMessageResponse:
    return build_success_response(
        request_id,
        build_completed_task(
            task_id=task_id,
            context_id=context_id,
            text=text,
            metadata=metadata,
            artifacts=artifacts,
            artifact_name=artifact_name,
        ),
    )


def build_error_response(
    request_id: str | int | None,
    message: str,
    *,
    data: Any = None,
    invalid_params: bool = False,
) -> SendMessageResponse:
    error = (
        InvalidParamsError(message=message, data=data)
        if invalid_params
        else InternalError(message=message, data=data)
    )
    return SendMessageResponse(JSONRPCErrorResponse(id=request_id, error=error))


def extract_result_text(result: Task | Message) -> str:
    if isinstance(result, Task):
        text = extract_message_text(result.status.message)
        if text:
            return text

        if result.artifacts:
            return "\n".join(
                text
                for artifact in result.artifacts
                if (text := _text_from_parts(artifact.parts))
            ).strip()

        return ""

    return extract_message_text(result)


def extract_result_metadata(result: Task | Message) -> dict[str, Any]:
    return result.metadata or {}