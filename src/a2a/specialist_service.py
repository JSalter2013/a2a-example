from collections.abc import Callable
from contextlib import asynccontextmanager
from uuid import uuid4

from a2a.types import AgentCard, AgentSkill, SendMessageRequest, SendMessageResponse
from fastapi import FastAPI
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner

from ..agents.board_game_agent import build_board_game_agent
from ..agents.cooking_agent import build_cooking_agent
from ..agents.generic_question_agent import build_generic_question_agent
from ..shared.adk_runtime import run_text_agent
from ..shared.config import APP_NAME
from ..shared.protocol import (
    build_agent_card,
    build_completed_response,
    build_error_response,
    extract_message_text,
)

AgentBuilder = Callable[[], LlmAgent]


def create_specialist_app(
    *,
    agent_name: str,
    description: str,
    endpoint: str,
    agent_builder: AgentBuilder,
    skills: list[AgentSkill],
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runner = InMemoryRunner(agent=agent_builder(), app_name=APP_NAME)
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
        return {"status": "ok", "agent": agent_name}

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


def create_cooking_app(endpoint: str) -> FastAPI:
    return create_specialist_app(
        agent_name="CookingAgent",
        description="Cooking specialist service that answers recipe, ingredient, and kitchen technique questions.",
        endpoint=endpoint,
        agent_builder=build_cooking_agent,
        skills=[
            AgentSkill(
                id="cooking-qa",
                name="Cooking Q&A",
                description="Answers cooking, baking, ingredient, and kitchen technique questions.",
                tags=["cooking", "recipes", "food", "kitchen"],
            )
        ],
    )


def create_board_game_app(endpoint: str) -> FastAPI:
    return create_specialist_app(
        agent_name="BoardGameAgent",
        description="Board game specialist service that answers tabletop rules and recommendation questions.",
        endpoint=endpoint,
        agent_builder=build_board_game_agent,
        skills=[
            AgentSkill(
                id="boardgame-qa",
                name="Board Game Q&A",
                description="Answers tabletop game rules, strategy, and recommendation questions.",
                tags=["board-games", "tabletop", "strategy", "rules"],
            )
        ],
    )


def create_generic_app(endpoint: str) -> FastAPI:
    return create_specialist_app(
        agent_name="GenericQuestionAgent",
        description="General-purpose specialist service for prompts that do not match a narrower specialist.",
        endpoint=endpoint,
        agent_builder=build_generic_question_agent,
        skills=[
            AgentSkill(
                id="general-qa",
                name="General Q&A",
                description="Answers practical questions outside the specialist domains.",
                tags=["general", "qa"],
            )
        ],
    )