from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.shared import plugins
from src.shared.plugins import (
    SpecialistPluginConfig,
    SpecialistPluginSettings,
    SpecialistRegistry,
    load_specialist_plugin,
    load_specialist_registry,
    load_specialist_settings,
)


def test_load_specialist_registry_reads_yaml(tmp_path: Path) -> None:
    (tmp_path / "specialist_alpha.yaml").write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
instruction: Alpha agent instruction.
model:
  provider: openai
  name: ollama/phi4-mini
  api_base: http://127.0.0.1:22434
  settings:
    temperature: 0.1
readiness:
  type: http
  url: http://127.0.0.1:9001/healthz
  expected_status: 200
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )
    (tmp_path / "specialist_generic.yaml").write_text(
        """
id: generic
agent_name: GenericQuestionAgent
endpoint: http://127.0.0.1:9002
description: Fallback specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Fallback domain.
fallback: true
skills: []
""".strip(),
        encoding="utf-8",
    )

    registry = load_specialist_registry(tmp_path)

    assert registry.plugin_ids == ["alpha", "generic"]
    assert registry.endpoint_for("AlphaAgent") == "http://127.0.0.1:9001"
    assert registry.fallback_agent_name == "GenericQuestionAgent"
    assert registry.get_by_id("alpha").instruction == "Alpha agent instruction."
    assert registry.get_by_id("alpha").model.provider == "openai"
    assert registry.get_by_id("alpha").model.name == "ollama/phi4-mini"
    assert registry.get_by_id("alpha").model.api_base == "http://127.0.0.1:22434"
    assert registry.get_by_id("alpha").model.settings == {"temperature": 0.1}
    assert registry.get_by_id("alpha").readiness.url == "http://127.0.0.1:9001/healthz"


def test_load_specialist_settings_requires_single_fallback(tmp_path: Path) -> None:
    (tmp_path / "specialist_alpha.yaml").write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fallback"):
        load_specialist_settings(tmp_path)


def test_load_specialist_settings_rejects_non_directory_path(tmp_path: Path) -> None:
    config_path = tmp_path / "specialist_alpha.yaml"
    config_path.write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a directory"):
        load_specialist_settings(config_path)


def test_load_specialist_plugin_reads_single_plugin_without_full_registry_validation(
    tmp_path: Path,
) -> None:
    (tmp_path / "specialist_alpha.yaml").write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )
    (tmp_path / "specialist_broken.yaml").write_text(
        """
id: broken
agent_name: BrokenAgent
endpoint: http://127.0.0.1:9009
description: Broken specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
model:
  provider: openai
  settings:
    api_key: ${MISSING_API_KEY}
routing_description: Broken domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )

    plugin = load_specialist_plugin("alpha", tmp_path)

    assert plugin.id == "alpha"
    assert plugin.agent_name == "AlphaAgent"


def test_load_specialist_plugin_reports_available_plugin_ids(tmp_path: Path) -> None:
    (tmp_path / "specialist_alpha.yaml").write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Available plugin ids: alpha"):
        load_specialist_plugin("missing", tmp_path)


def build_agent_with_model(model=None, instruction=None):
    return model, instruction


def test_resolve_builder_applies_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SpecialistPluginSettings(
        specialists=[
            SpecialistPluginConfig(
                id="alpha",
                agent_name="AlphaAgent",
                endpoint="http://127.0.0.1:9001",
                description="Alpha specialist",
                builder="tests.test_plugins:build_agent_with_model",
                instruction="Use the alpha policy.",
                model={
                    "provider": "openai",
                    "name": "ollama/phi4-mini",
                    "api_base": "http://127.0.0.1:22434",
                    "settings": {"temperature": 0.1, "api_key": "token"},
                },
                routing_description="Alpha domain questions.",
                skills=[],
            ),
            SpecialistPluginConfig(
                id="generic",
                agent_name="GenericQuestionAgent",
                endpoint="http://127.0.0.1:9002",
                description="Fallback specialist",
                builder="tests.test_plugins:build_agent_with_model",
                routing_description="Fallback domain.",
                fallback=True,
                skills=[],
            ),
        ]
    )
    registry = SpecialistRegistry(settings)
    sentinel_model = object()
    build_model_mock = MagicMock(return_value=sentinel_model)
    monkeypatch.setattr(plugins, "build_model", build_model_mock)

    plugin = registry.get_by_id("alpha")
    assert plugin is not None

    builder = registry.resolve_builder(plugin)

    assert builder() == (sentinel_model, "Use the alpha policy.")
    build_model_mock.assert_called_once_with(
        model_name="ollama/phi4-mini",
        api_base="http://127.0.0.1:22434",
        provider_settings={"temperature": 0.1, "api_key": "token"},
    )


def test_load_specialist_registry_interpolates_environment_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret-token")
    monkeypatch.setenv("ALPHA_MODEL", "openai/gpt-4.1-mini")
    (tmp_path / "specialist_alpha.yaml").write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
instruction: Use key ${OPENAI_API_KEY}.
model:
  provider: openai
  name: ${ALPHA_MODEL}
  api_base: ${OPENAI_BASE_URL:-https://api.openai.com/v1}
  settings:
    api_key: ${OPENAI_API_KEY}
    organization: ${OPENAI_ORG:-demo-org}
readiness:
  type: http
  url: ${READINESS_URL:-https://api.openai.com/v1/models}
  expected_status: 200
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )
    (tmp_path / "specialist_generic.yaml").write_text(
        """
id: generic
agent_name: GenericQuestionAgent
endpoint: http://127.0.0.1:9002
description: Fallback specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Fallback domain.
fallback: true
skills: []
""".strip(),
        encoding="utf-8",
    )

    registry = load_specialist_registry(tmp_path)
    plugin = registry.get_by_id("alpha")

    assert plugin is not None
    assert plugin.instruction == "Use key secret-token."
    assert plugin.model.name == "openai/gpt-4.1-mini"
    assert plugin.model.api_base == "https://api.openai.com/v1"
    assert plugin.model.settings == {
        "api_key": "secret-token",
        "organization": "demo-org",
    }
    assert plugin.readiness.url == "https://api.openai.com/v1/models"


def test_load_specialist_registry_raises_for_missing_environment_value(
    tmp_path: Path,
) -> None:
    (tmp_path / "specialist_alpha.yaml").write_text(
        """
id: alpha
agent_name: AlphaAgent
endpoint: http://127.0.0.1:9001
description: Alpha specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
model:
  provider: openai
  settings:
    api_key: ${MISSING_API_KEY}
routing_description: Alpha domain questions.
skills: []
""".strip(),
        encoding="utf-8",
    )
    (tmp_path / "specialist_generic.yaml").write_text(
        """
id: generic
agent_name: GenericQuestionAgent
endpoint: http://127.0.0.1:9002
description: Fallback specialist
builder: src.agents.generic_question_agent:build_generic_question_agent
routing_description: Fallback domain.
fallback: true
skills: []
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="MISSING_API_KEY"):
        load_specialist_registry(tmp_path)