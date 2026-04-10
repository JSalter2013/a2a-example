from typing import Literal

from pydantic import BaseModel


class RouteDecision(BaseModel):
    agent_name: Literal["CookingAgent", "BoardGameAgent", "GenericQuestionAgent"]
    delegated_prompt: str


class InferenceDecision(BaseModel):
    agent_name: Literal["CookingAgent", "BoardGameAgent", "GenericQuestionAgent"]


SPECIALIST_AGENT_NAMES = {"CookingAgent", "BoardGameAgent"}