from collections.abc import Callable
from contextlib import asynccontextmanager
import re
from uuid import uuid4

from a2a.types import AgentCard, AgentSkill, SendMessageRequest, SendMessageResponse
from fastapi import FastAPI
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner

from ..shared.adk_runtime import run_text_agent
from ..shared.config import APP_NAME
from ..shared.container import RuntimeContainer
from ..shared.plugins import SpecialistPluginConfig, resolve_plugin_builder
from ..shared.protocol import (
    build_agent_card,
    build_completed_response,
    build_error_response,
    extract_message_text,
)
from ..shared.tools import generate_person_name

AgentBuilder = Callable[[], LlmAgent]
RunnerFactory = Callable[..., InMemoryRunner]
HealthChecker = Callable[[], tuple[bool, str]]

_NAME_REQUEST_PATTERN = re.compile(r"\b(name|person|persons|people)\b", re.IGNORECASE)


def _extract_name_generation_gender(prompt: str) -> str | None:
    if not _NAME_REQUEST_PATTERN.search(prompt):
        return None

    lowered = prompt.lower()
    if "female" in lowered:
        return "FEMALE"
    if "male" in lowered:
        return "MALE"
    return None


def create_specialist_app(
    *,
    agent_name: str,
    description: str,
    endpoint: str,
    agent_builder: AgentBuilder,
    skills: list[AgentSkill],
    runner_factory: RunnerFactory = InMemoryRunner,
    health_checker: HealthChecker | None = None,
    provider_name: str = "unknown",
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runner = runner_factory(agent=agent_builder(), app_name=APP_NAME)
        yield

    app = FastAPI(title=agent_name, lifespan=lifespan)
    agent_card = build_agent_card(
        name=agent_name,
        description=description,
        url=endpoint,
        skills=skills,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        if not health_checker:
            return {
                "status": "ok",
                "agent": agent_name,
                "provider": provider_name,
                "detail": "ready",
            }

        is_ready, detail = health_checker()
        return {
            "status": "ok" if is_ready else "degraded",
            "agent": agent_name,
            "provider": provider_name,
            "detail": detail or "ready",
        }

    @app.get("/.well-known/agent-card.json", response_model=AgentCard)
    async def get_agent_card() -> AgentCard:
        return agent_card

    @app.post("/", response_model=SendMessageResponse)
    async def send_message(request: SendMessageRequest) -> SendMessageResponse:
        incoming_message = request.params.message
        prompt = extract_message_text(incoming_message)
        if not prompt:
            return build_error_response(
                request.id,
                "The request message was empty.",
                data={"handled_by": agent_name},
                invalid_params=True,
            )

        context_id = incoming_message.context_id or str(uuid4())
        task_id = incoming_message.task_id or str(request.id)
        metadata = dict(incoming_message.metadata or {})
        metadata["handled_by"] = agent_name

        requested_gender = _extract_name_generation_gender(prompt)
        if requested_gender is not None:
            try:
                response_text = generate_person_name(requested_gender)
            except Exception as exc:
                return build_error_response(
                    request.id,
                    str(exc),
                    data={"handled_by": agent_name},
                )

            return build_completed_response(
                request.id,
                task_id=task_id,
                context_id=context_id,
                text=response_text,
                metadata=metadata,
            )

        try:
            response_text = await run_text_agent(
                app.state.runner,
                prompt,
                user_id=metadata.get("user_id", "local-user"),
                session_id=f"{agent_name}:{task_id}",
            )
        except Exception as exc:
            return build_error_response(
                request.id,
                str(exc),
                data={"handled_by": agent_name},
            )

        return build_completed_response(
            request.id,
            task_id=task_id,
            context_id=context_id,
            text=response_text,
            metadata=metadata,
        )

    return app


def create_specialist_app_from_plugin(
    plugin: SpecialistPluginConfig,
    container: RuntimeContainer,
    endpoint: str | None = None,
) -> FastAPI:
    return create_specialist_app(
        agent_name=plugin.agent_name,
        description=plugin.description,
        endpoint=endpoint or plugin.endpoint,
        agent_builder=resolve_plugin_builder(plugin),
        skills=[skill.to_agent_skill() for skill in plugin.skills],
        runner_factory=container.runner_factory,
        health_checker=lambda: container.backend_status(plugin),
        provider_name=plugin.model.provider,
    )