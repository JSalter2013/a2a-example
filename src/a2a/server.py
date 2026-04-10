import argparse

import uvicorn

from .orchestrator_service import create_orchestrator_app
from .specialist_service import (
    create_board_game_app,
    create_cooking_app,
    create_generic_app,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an A2A agent service.")
    parser.add_argument(
        "agent",
        choices=["orchestrator", "cooking", "board-game", "generic"],
        help="The service to run.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.agent == "orchestrator":
        port = args.port or 8000
        app = create_orchestrator_app(f"http://{args.host}:{port}")
    elif args.agent == "cooking":
        port = args.port or 8001
        app = create_cooking_app(f"http://{args.host}:{port}")
    elif args.agent == "board-game":
        port = args.port or 8002
        app = create_board_game_app(f"http://{args.host}:{port}")
    else:
        port = args.port or 8003
        app = create_generic_app(f"http://{args.host}:{port}")

    uvicorn.run(app, host=args.host, port=port)


if __name__ == "__main__":
    main()