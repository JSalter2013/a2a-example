from typing import TypeVar

from google.adk.runners import InMemoryRunner
from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def extract_final_text(events: list) -> str:
    for event in reversed(events):
        content = getattr(event, "content", None)
        if not content or not getattr(content, "parts", None):
            continue

        text_parts = [part.text for part in content.parts if getattr(part, "text", None)]
        if text_parts:
            final_text = "".join(text_parts).strip()
            if final_text:
                return final_text

    return "No text response returned."


async def run_structured_agent(
    runner: InMemoryRunner,
    app_name: str,
    prompt: str,
    user_id: str,
    session_id: str,
    output_key: str,
    schema_type: type[SchemaT],
) -> SchemaT:
    await runner.run_debug(
        prompt,
        user_id=user_id,
        session_id=session_id,
        quiet=True,
    )

    session = await runner.session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )
    if not session or output_key not in session.state:
        raise RuntimeError(f"The agent did not produce output for key {output_key!r}.")

    return schema_type.model_validate(session.state[output_key])


async def run_text_agent(
    runner: InMemoryRunner,
    prompt: str,
    user_id: str,
    session_id: str,
) -> str:
    events = await runner.run_debug(
        prompt,
        user_id=user_id,
        session_id=session_id,
        quiet=True,
    )
    return extract_final_text(events)