import argparse
from urllib.parse import urlparse

import uvicorn

from .orchestrator_service import create_orchestrator_app
from .specialist_service import create_specialist_app_from_plugin
from ..shared.container import build_runtime_container, build_specialist_runtime_container
from ..shared.plugins import load_specialist_plugin


def _default_host_and_port(endpoint: str) -> tuple[str, int]:
    parsed = urlparse(endpoint)
    if not parsed.hostname or not parsed.port:
        raise ValueError(f"Configured endpoint {endpoint!r} must include a host and port.")
    return parsed.hostname, parsed.port


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an A2A agent service.")
    parser.add_argument(
        "agent",
        help="The service to run. Use 'orchestrator' or a configured specialist plugin id.",
    )
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--config", help="Path to the specialist config directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.agent == "orchestrator":
        container = build_runtime_container(args.config)
        host = args.host or "127.0.0.1"
        port = args.port or 8000
        app = create_orchestrator_app(f"http://{host}:{port}", container=container)
    else:
        try:
            plugin = load_specialist_plugin(args.agent, args.config)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

        default_host, default_port = _default_host_and_port(plugin.endpoint)
        host = args.host or default_host
        port = args.port or default_port
        endpoint = f"http://{host}:{port}"
        container = build_specialist_runtime_container()
        app = create_specialist_app_from_plugin(plugin, container=container, endpoint=endpoint)

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()