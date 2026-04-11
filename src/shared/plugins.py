from collections.abc import Callable
from importlib import import_module
from inspect import signature
import os
from pathlib import Path
import re
from typing import Any, Literal

import yaml
from a2a.types import AgentSkill
from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field, model_validator

from .config import SPECIALIST_CONFIG_PATH, build_model, http_status, ollama_status

AgentBuilder = Callable[[], LlmAgent]
ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}")


def _interpolate_env_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        variable_name = match.group(1)
        default_value = match.group(3)
        resolved = os.getenv(variable_name)
        if resolved is not None:
            return resolved
        if default_value is not None:
            return default_value
        raise ValueError(
            f"Environment variable {variable_name!r} is required by specialist config interpolation."
        )

    return ENV_VAR_PATTERN.sub(replace, value)


def _interpolate_env_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _interpolate_env_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate_env_values(item) for item in value]
    if isinstance(value, str):
        return _interpolate_env_string(value)
    return value


class SpecialistSkillConfig(BaseModel):
    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)

    def to_agent_skill(self) -> AgentSkill:
        return AgentSkill(
            id=self.id,
            name=self.name,
            description=self.description,
            tags=self.tags,
        )


class SpecialistModelConfig(BaseModel):
    provider: str = "ollama"
    name: str | None = None
    api_base: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_configured(self) -> bool:
        return bool(self.name or self.api_base or self.settings)


class SpecialistReadinessConfig(BaseModel):
    type: Literal["provider", "http", "none"] = "provider"
    url: str | None = None
    timeout_seconds: float = 5.0
    expected_status: int = 200


class SpecialistPluginConfig(BaseModel):
    id: str
    agent_name: str
    enabled: bool = True
    fallback: bool = False
    endpoint: str
    description: str
    builder: str
    model: SpecialistModelConfig = Field(default_factory=SpecialistModelConfig)
    readiness: SpecialistReadinessConfig = Field(default_factory=SpecialistReadinessConfig)
    instruction: str | None = None
    routing_description: str
    routing_examples: list[str] = Field(default_factory=list)
    skills: list[SpecialistSkillConfig] = Field(default_factory=list)


class SpecialistPluginSettings(BaseModel):
    specialists: list[SpecialistPluginConfig]

    @model_validator(mode="after")
    def validate_specialists(self) -> "SpecialistPluginSettings":
        enabled = [plugin for plugin in self.specialists if plugin.enabled]
        if not enabled:
            raise ValueError("At least one specialist plugin must be enabled.")

        ids = [plugin.id for plugin in enabled]
        if len(ids) != len(set(ids)):
            raise ValueError("Enabled specialist plugin ids must be unique.")

        agent_names = [plugin.agent_name for plugin in enabled]
        if len(agent_names) != len(set(agent_names)):
            raise ValueError("Enabled specialist agent names must be unique.")

        fallback_count = sum(1 for plugin in enabled if plugin.fallback)
        if fallback_count != 1:
            raise ValueError("Exactly one enabled specialist must be marked as fallback.")

        return self


class SpecialistRegistry:
    def __init__(self, settings: SpecialistPluginSettings) -> None:
        self._settings = settings
        self._plugins = [plugin for plugin in settings.specialists if plugin.enabled]
        self._plugins_by_id = {plugin.id: plugin for plugin in self._plugins}
        self._plugins_by_agent_name = {plugin.agent_name: plugin for plugin in self._plugins}

    @property
    def specialists(self) -> list[SpecialistPluginConfig]:
        return list(self._plugins)

    @property
    def plugin_ids(self) -> list[str]:
        return list(self._plugins_by_id)

    @property
    def fallback_agent_name(self) -> str:
        return self.fallback_plugin.agent_name

    @property
    def fallback_plugin(self) -> SpecialistPluginConfig:
        for plugin in self._plugins:
            if plugin.fallback:
                return plugin
        raise RuntimeError("No fallback specialist is configured.")

    def get_by_id(self, plugin_id: str) -> SpecialistPluginConfig | None:
        return self._plugins_by_id.get(plugin_id)

    def get_by_agent_name(self, agent_name: str | None) -> SpecialistPluginConfig | None:
        if not agent_name:
            return None
        return self._plugins_by_agent_name.get(agent_name)

    def resolve_agent_name(self, value: str | None) -> str | None:
        if not value:
            return None
        if value in self._plugins_by_agent_name:
            return value
        plugin = self._plugins_by_id.get(value)
        if plugin:
            return plugin.agent_name
        return None

    def endpoint_for(self, agent_name: str | None) -> str | None:
        plugin = self.get_by_agent_name(agent_name)
        return plugin.endpoint if plugin else None

    def is_fallback(self, agent_name: str | None) -> bool:
        plugin = self.get_by_agent_name(agent_name)
        return bool(plugin and plugin.fallback)

    def resolve_builder(self, plugin: SpecialistPluginConfig) -> AgentBuilder:
        return resolve_plugin_builder(plugin)

    def check_backend_status(self, plugin: SpecialistPluginConfig) -> tuple[bool, str]:
        return check_plugin_backend_status(plugin)

    def build_routing_guidance(self) -> str:
        lines = ["Configured specialists:"]
        for plugin in self._plugins:
            line = f"- {plugin.agent_name}: {plugin.routing_description}"
            if plugin.routing_examples:
                line += f" Examples: {', '.join(plugin.routing_examples)}."
            if plugin.fallback:
                line += " Use this specialist when no narrower specialist is a better fit."
            lines.append(line)
        return "\n".join(lines)


def resolve_plugin_builder(plugin: SpecialistPluginConfig) -> AgentBuilder:
    module_name, separator, attribute_name = plugin.builder.partition(":")
    if not separator:
        raise ValueError(
            f"Invalid builder path {plugin.builder!r}. Expected 'module.path:function_name'."
        )

    module = import_module(module_name)
    builder = getattr(module, attribute_name, None)
    if not callable(builder):
        raise TypeError(f"Configured builder {plugin.builder!r} is not callable.")

    builder_signature = signature(builder)
    supports_model_override = "model" in builder_signature.parameters
    supports_instruction_override = "instruction" in builder_signature.parameters

    if plugin.model.is_configured and not supports_model_override:
        raise TypeError(
            f"Configured builder {plugin.builder!r} does not accept a 'model' keyword override."
        )

    if plugin.instruction and not supports_instruction_override:
        raise TypeError(
            f"Configured builder {plugin.builder!r} does not accept an 'instruction' keyword override."
        )

    if not plugin.model.is_configured and not plugin.instruction:
        return builder

    def build_agent() -> LlmAgent:
        kwargs: dict[str, Any] = {}
        if plugin.model.is_configured:
            kwargs["model"] = build_model(
                model_name=plugin.model.name,
                api_base=plugin.model.api_base,
                provider_settings=plugin.model.settings,
            )
        if plugin.instruction:
            kwargs["instruction"] = plugin.instruction

        return builder(**kwargs)

    return build_agent


def check_plugin_backend_status(plugin: SpecialistPluginConfig) -> tuple[bool, str]:
        readiness = plugin.readiness
        if readiness.type == "none":
            return True, "No backend readiness check configured."

        if readiness.type == "http":
            if not readiness.url:
                return False, "HTTP readiness checks require a readiness.url value."
            return http_status(
                readiness.url,
                timeout_seconds=readiness.timeout_seconds,
                expected_status=readiness.expected_status,
            )

        provider = plugin.model.provider.lower()
        if provider == "ollama":
            return ollama_status(
                model_name=plugin.model.name,
                api_base=plugin.model.api_base,
                timeout_seconds=readiness.timeout_seconds,
            )

        if readiness.url:
            return http_status(
                readiness.url,
                timeout_seconds=readiness.timeout_seconds,
                expected_status=readiness.expected_status,
            )

        return False, f"No readiness strategy is configured for provider {plugin.model.provider!r}."


def _load_specialist_payload(specialist_file: Path) -> dict[str, Any]:
    with specialist_file.open("r", encoding="utf-8") as file_handle:
        payload = _interpolate_env_values(yaml.safe_load(file_handle) or {})

    if not isinstance(payload, dict):
        raise ValueError(
            f"Specialist config {specialist_file} must contain a mapping."
        )

    return payload


def _specialist_config_files(config_path: Path) -> list[Path]:
    specialist_files = sorted(config_path.glob("specialist_*.yaml"))
    specialist_files.extend(sorted(config_path.glob("specialist_*.yml")))
    if not specialist_files:
        raise ValueError(f"No specialist_*.yaml files were found in {config_path}.")
    return specialist_files


def load_specialist_settings(path: str | Path | None = None) -> SpecialistPluginSettings:
    config_path = Path(path) if path is not None else SPECIALIST_CONFIG_PATH
    if not config_path.is_dir():
        raise ValueError(
            f"Specialist config path must be a directory containing specialist_*.yaml files, got {config_path}."
        )

    specialists: list[dict[str, Any]] = []
    for specialist_file in _specialist_config_files(config_path):
        specialists.append(_load_specialist_payload(specialist_file))

    return SpecialistPluginSettings.model_validate({"specialists": specialists})


def load_specialist_plugin(
    plugin_id: str,
    path: str | Path | None = None,
) -> SpecialistPluginConfig:
    config_path = Path(path) if path is not None else SPECIALIST_CONFIG_PATH
    if not config_path.is_dir():
        raise ValueError(
            f"Specialist config path must be a directory containing specialist_*.yaml files, got {config_path}."
        )

    candidate_files = [
        config_path / f"specialist_{plugin_id}.yaml",
        config_path / f"specialist_{plugin_id}.yml",
    ]
    specialist_file = next((candidate for candidate in candidate_files if candidate.exists()), None)
    if specialist_file is None:
        available = ", ".join(path.stem.removeprefix("specialist_") for path in _specialist_config_files(config_path))
        raise ValueError(
            f"No specialist config file was found for plugin id {plugin_id!r} in {config_path}. "
            f"Available plugin ids: {available}"
        )

    return SpecialistPluginConfig.model_validate(_load_specialist_payload(specialist_file))


def load_specialist_registry(path: str | Path | None = None) -> SpecialistRegistry:
    return SpecialistRegistry(load_specialist_settings(path))