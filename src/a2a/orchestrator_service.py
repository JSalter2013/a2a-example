from contextlib import asynccontextmanager
from uuid import uuid4

from a2a.types import AgentCard, AgentSkill, SendMessageRequest, SendMessageResponse, Task
import httpx
from fastapi import FastAPI
from google.adk.runners import InMemoryRunner

from ..agents.inference_agent import build_inference_agent
from ..agents.orchestrator_agent import build_orchestrator_agent
from ..shared.a2a_client import A2AClient
from ..shared.adk_runtime import run_structured_agent
from ..shared.config import (
    A2A_TIMEOUT_SECONDS,
    APP_NAME,
    INFERENCE_OUTPUT_KEY,
    ROUTE_OUTPUT_KEY,
    get_specialist_endpoints,
    ollama_status,
)
from ..shared.models import InferenceDecision, RouteDecision, SPECIALIST_AGENT_NAMES
from ..shared.protocol import (
    build_agent_card,
    build_completed_response,
    build_error_response,
    build_message_request,
    extract_message_text,
    extract_result_metadata,
    extract_result_text,
)


def _build_inference_prompt(prompt: str, route_decision: RouteDecision) -> str:
    return (
        "Choose the best specialist for this request.\n\n"
        f"Original user prompt:\n{prompt}\n\n"
        f"Orchestrator delegated prompt:\n{route_decision.delegated_prompt}"
    )


def _choose_handling_agent(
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


def create_orchestrator_app(endpoint: str) -> FastAPI:
    specialist_endpoints = get_specialist_endpoints()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.orchestrator_runner = InMemoryRunner(
            agent=build_orchestrator_agent(),
            app_name=APP_NAME,
        )
        app.state.inference_runner = InMemoryRunner(
            agent=build_inference_agent(),
            app_name=APP_NAME,
        )
        app.state.a2a_client = A2AClient(timeout=A2A_TIMEOUT_SECONDS)
        app.state.specialist_endpoints = specialist_endpoints
        yield
        await app.state.a2a_client.close()

    app = FastAPI(title="OrchestratorAgent", lifespan=lifespan)
    agent_card = build_agent_card(
        name="OrchestratorAgent",
        description="Memory-bearing A2A orchestrator that routes user requests to specialist agents.",
        url=endpoint,
        skills=[
            AgentSkill(
                id="routing",
                name="Request Routing",
                description="Chooses the best specialist agent and delegates the request over A2A.",
                tags=["routing", "orchestration", "multi-agent"],
            )
        ],
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        is_ready, message = ollama_status()
        return {
            "status": "ok" if is_ready else "degraded",
            "agent": "OrchestratorAgent",
            "detail": message or "ready",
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
                invalid_params=True,
            )

        context_id = incoming_message.context_id or str(uuid4())
        task_id = incoming_message.task_id or str(request.id)
        request_metadata = dict(request.params.metadata or {})
        user_id = request_metadata.get("user_id", "local-user")

        is_ready, readiness_message = ollama_status()
        if not is_ready:
            return build_error_response(
                request.id,
                readiness_message,
            )

        try:
            route_decision = await run_structured_agent(
                app.state.orchestrator_runner,
                app_name=APP_NAME,
                prompt=prompt,
                user_id=user_id,
                session_id=f"orchestrator:{context_id}",
                output_key=ROUTE_OUTPUT_KEY,
                schema_type=RouteDecision,
            )
            if not route_decision.delegated_prompt.strip():
                raise RuntimeError("The orchestrator produced an empty delegated prompt.")

            inference_decision = await run_structured_agent(
                app.state.inference_runner,
                app_name=APP_NAME,
                prompt=_build_inference_prompt(prompt, route_decision),
                user_id=user_id,
                session_id=f"inference:{task_id}",
                output_key=INFERENCE_OUTPUT_KEY,
                schema_type=InferenceDecision,
            )
            handling_agent = _choose_handling_agent(route_decision, inference_decision)
            specialist_endpoint = app.state.specialist_endpoints.get(handling_agent)
            if not specialist_endpoint:
                raise RuntimeError(f"No endpoint configured for {handling_agent}.")

            specialist_result = await app.state.a2a_client.send_message(
                specialist_endpoint,
                build_message_request(
                    route_decision.delegated_prompt,
                    context_id=context_id,
                    task_id=task_id,
                    metadata={
                        **request_metadata,
                        "user_id": user_id,
                        "delegated_by": "OrchestratorAgent",
                        "original_prompt": prompt,
                    },
                ),
            )
        except httpx.RequestError as exc:
            return build_error_response(
                request.id,
                f"Unable to contact specialist agent: {exc}",
            )
        except httpx.HTTPStatusError as exc:
            return build_error_response(
                request.id,
                f"Specialist agent returned an HTTP error: {exc}",
            )
        except Exception as exc:
            return build_error_response(
                request.id,
                str(exc),
            )

        specialist_metadata = extract_result_metadata(specialist_result)
        response_text = extract_result_text(specialist_result)
        if not response_text:
            return build_error_response(
                request.id,
                "The specialist did not return a final message.",
                data={
                    "handled_by": handling_agent,
                    "route_agent": route_decision.agent_name,
                    "inference_agent": inference_decision.agent_name,
                },
            )

        specialist_artifacts = specialist_result.artifacts if isinstance(specialist_result, Task) else None

        response_metadata = {
            **specialist_metadata,
            "handled_by": handling_agent,
            "route_agent": route_decision.agent_name,
            "inference_agent": inference_decision.agent_name,
            "specialist_endpoint": specialist_endpoint,
            "delegated_prompt": route_decision.delegated_prompt,
        }

        return build_completed_response(
            request.id,
            task_id=task_id,
            context_id=context_id,
            text=response_text,
            metadata=response_metadata,
            artifacts=specialist_artifacts,
            artifact_name=None,
        )

    return app