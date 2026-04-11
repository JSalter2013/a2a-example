import asyncio
import logging
from uuid import uuid4

import httpx
from rich.console import Console
from rich.logging import RichHandler

from src.shared.a2a_client import A2AClient
from src.shared.config import A2A_TIMEOUT_SECONDS, ORCHESTRATOR_URL
from src.shared.protocol import build_message_request, extract_result_metadata, extract_result_text


console = Console()
logger = logging.getLogger("a2a_examples.cli")


def configure_logging() -> None:
    if logger.handlers:
        return

    handler = RichHandler(console=console, markup=True, show_path=False, show_time=False)
    handler.setFormatter(logging.Formatter("%(message)s"))

    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False


async def run_cli() -> None:
    client = A2AClient(timeout=A2A_TIMEOUT_SECONDS)
    session_id = f"cli-{uuid4()}"

    try:
        agent_card = await client.get_agent_card(ORCHESTRATOR_URL)
    except httpx.HTTPError as exc:
        logger.error(
            "[red]Assistant > Unable to reach the orchestrator service. Start it with "
            "`python -m src.a2a.server orchestrator` and ensure the specialist services are also running.\n"
            f"Error: {exc}[/red]"
        )
        await client.close()
        return

    logger.info(f"[white]Connected to: {agent_card.name}[/white]")
    logger.info(f"[white]Orchestrator endpoint: {ORCHESTRATOR_URL}[/white]")
    logger.info("[white]Type 'exit' or 'quit' to stop.[/white]")

    while True:
        prompt = console.input("\n[white]You > [/white]").strip()
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break

        try:
            result = await client.send_message(
                ORCHESTRATOR_URL,
                build_message_request(prompt, context_id=session_id),
            )
        except (httpx.HTTPError, RuntimeError) as exc:
            logger.error(f"[red]Assistant > The orchestrator request failed.\nError: {exc}[/red]")
            continue

        response_text = extract_result_text(result)
        if not response_text:
            logger.error("[red]Assistant > The orchestrator did not return a response.[/red]")
            continue

        metadata = extract_result_metadata(result)
        handled_by = metadata.get("handled_by", "unknown")
        logger.info(f"[yellow][debug] handled by: {handled_by}[/yellow]")
        logger.info(f"[white]Assistant > {response_text}[/white]")

    await client.close()


def main() -> None:
    configure_logging()
    asyncio.run(run_cli())


if __name__ == "__main__":
    main()
