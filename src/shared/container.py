from collections.abc import Callable
from pathlib import Path

from google.adk.runners import InMemoryRunner

from .a2a_client import A2AClient
from .config import A2A_TIMEOUT_SECONDS, ollama_status
from .plugins import SpecialistPluginConfig, SpecialistRegistry, check_plugin_backend_status, load_specialist_registry

RunnerFactory = Callable[..., InMemoryRunner]
A2AClientFactory = Callable[[float], A2AClient]
OllamaStatusChecker = Callable[[], tuple[bool, str]]
BackendStatusChecker = Callable[[SpecialistPluginConfig], tuple[bool, str]]


class RuntimeContainer:
    def __init__(
        self,
        *,
        registry: SpecialistRegistry | None = None,
        runner_factory: RunnerFactory = InMemoryRunner,
        a2a_client_factory: A2AClientFactory = A2AClient,
        ollama_status_checker: OllamaStatusChecker = ollama_status,
        backend_status_checker: BackendStatusChecker | None = None,
        a2a_timeout_seconds: float = A2A_TIMEOUT_SECONDS,
    ) -> None:
        self.registry = registry
        self.runner_factory = runner_factory
        self._a2a_client_factory = a2a_client_factory
        self._ollama_status_checker = ollama_status_checker
        self._backend_status_checker = backend_status_checker or check_plugin_backend_status
        self.a2a_timeout_seconds = a2a_timeout_seconds

    def create_a2a_client(self) -> A2AClient:
        return self._a2a_client_factory(timeout=self.a2a_timeout_seconds)

    def ollama_status(self) -> tuple[bool, str]:
        return self._ollama_status_checker()

    def backend_status(self, plugin: SpecialistPluginConfig) -> tuple[bool, str]:
        return self._backend_status_checker(plugin)


def build_runtime_container(config_path: str | Path | None = None) -> RuntimeContainer:
    return RuntimeContainer(registry=load_specialist_registry(config_path))


def build_specialist_runtime_container() -> RuntimeContainer:
    return RuntimeContainer()