from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    agent_name: str = Field(min_length=1)
    delegated_prompt: str


class InferenceDecision(BaseModel):
    agent_name: str = Field(min_length=1)