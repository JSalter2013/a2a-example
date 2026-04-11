# A2A Examples

This project now runs as an actual agent-to-agent system instead of a single in-process ADK demo, and it uses the `a2a-sdk` Python types for agent cards, JSON-RPC messages, and task results.

## Architecture

- `OrchestratorAgent` is the only agent with multi-turn memory.
- Specialists are loaded from per-plugin files like `config/specialist_cooking.yaml` at runtime and each one runs as its own HTTP service.
- The orchestrator uses ADK for routing and inference, then delegates work to specialist services over a small A2A-style HTTP protocol.
- Startup now uses a hybrid loading model: specialists load only their own plugin file, while the orchestrator loads and validates the full plugin registry.
- A small runtime container wires runner factories, the A2A client, and backend readiness checks into the orchestrator and specialist services.

## Key Files

- `main.py`: CLI client that talks only to the orchestrator service.
- `config/specialist_*.yaml`: per-plugin runtime config files for specialist ids, endpoints, builders, specialist instructions, model overrides, readiness checks, routing descriptions, and skills.
- `src/a2a/server.py`: starts one FastAPI service at a time and uses full-registry loading for the orchestrator but per-plugin loading for specialist services.
- `src/a2a/orchestrator_service.py`: accepts user A2A requests, runs routing and inference, delegates to a specialist, and returns the final `Task`.
- `src/a2a/specialist_service.py`: shared FastAPI service pattern for the specialist services.
- `src/agents/`: ADK agent definitions for orchestrator, inference, and specialists.
- `src/shared/a2a_client.py`: thin wrapper over the `a2a-sdk` client.
- `src/shared/protocol.py`: helper layer for building requests, completed task responses, agent cards, and extracting text from `Message` or `Task` objects.
- `src/shared/adk_runtime.py`: minimal ADK runner helpers for structured outputs and text outputs.
- `src/shared/plugins.py`: typed YAML loader, per-plugin loader, specialist registry, builder resolution, readiness checks, and environment interpolation.
- `src/shared/container.py`: runtime container that wires the registry when needed, plus the runner factory, A2A client factory, and readiness checks.
- `src/shared/models.py`: structured routing and inference output models.
- `src/shared/config.py`: model, app, timeout, plugin path, and Ollama readiness configuration.

## Request Flow

The diagram below follows the code path from the CLI into the orchestrator and then out to a specialist service.

```mermaid
flowchart TD
		U[User in CLI<br/>main.py] -->|message/send JSON-RPC| O[Orchestrator service<br/>src/a2a/orchestrator_service.py]

		O --> M1[Extract text from incoming A2A Message<br/>src/shared/protocol.py]
		M1 --> M2[Reuse contextId for conversation memory<br/>and derive taskId for this request]
		M2 --> M3[Check Ollama availability<br/>src/shared/config.py::ollama_status]
		M3 --> R[Run OrchestratorAgent with ADK<br/>build_orchestrator_agent + run_structured_agent]
		R --> RD[RouteDecision<br/>agent_name + delegated_prompt]
		RD --> I[Run InferenceAgent with ADK<br/>to double-check the best specialist]
		I --> ID[InferenceDecision]
		ID --> C[Choose final handling agent<br/>_choose_handling_agent]

		C -->|How do I play chess?| BG[BoardGameAgent service<br/>port 8002]
		C -->|How to I bake a vanilla cheesecake?| CK[CookingAgent service<br/>port 8001]
		C -->|Anything else| GQ[GenericQuestionAgent service<br/>port 8003]

		BG -->|message/send with delegated_prompt| S1[Specialist service<br/>src/a2a/specialist_service.py]
		CK -->|message/send with delegated_prompt| S1
		GQ -->|message/send with delegated_prompt| S1

		S1 --> S2[Extract text from delegated A2A Message]
		S2 --> S3[Run the specialist ADK agent<br/>with a task-scoped session id]
		S3 --> S4[Build completed Task response<br/>with final text and artifacts]
		S4 --> O2[Orchestrator receives specialist Task]

		O2 --> O3[Extract result text and metadata]
		O3 --> O4[Build completed Task response<br/>with handled_by, route_agent,<br/>inference_agent, specialist_endpoint,<br/>and delegated_prompt]
		O4 -->|message/send JSON-RPC response| U
```

### Example Branches

- Input: `How do I play chess?`
	The orchestrator should route this to `BoardGameAgent`. The delegated prompt will be a board-game-focused rewrite, the specialist answers, and the orchestrator returns the final A2A `Task` response to the CLI.

- Input: `How to I bake a vanilla cheesecake?`
	The orchestrator should route this to `CookingAgent`. The delegated prompt becomes a cooking-focused request, the cooking specialist answers, and the orchestrator wraps that response into the final `Task` returned to the CLI.

## JSON-RPC Example

The next diagram shows the actual A2A `message/send` calls at a JSON-RPC level. The exact IDs vary at runtime, but the structure matches what `main.py`, `src/shared/protocol.py`, `src/a2a/orchestrator_service.py`, and `src/a2a/specialist_service.py` build and return.

```mermaid
sequenceDiagram
		participant CLI as CLI main.py
		participant ORCH as Orchestrator :8000
		participant COOK as CookingAgent :8001
		participant BOARD as BoardGameAgent :8002

		Note over CLI,ORCH: Example 1: How do I play chess?
		CLI->>ORCH: POST /
		Note right of CLI: jsonrpc: 2.0<br/>method: message/send<br/>id: req-1<br/>params.message.contextId: cli-session<br/>params.message.role: user<br/>params.message.parts[0].text: How do I play chess?

		ORCH->>BOARD: POST /
		Note right of ORCH: jsonrpc: 2.0<br/>method: message/send<br/>id: req-2<br/>params.message.contextId: cli-session<br/>params.message.taskId: req-1<br/>params.message.parts[0].text: Explain the basic rules of chess for a beginner.<br/>metadata.delegated_by: OrchestratorAgent<br/>metadata.original_prompt: How do I play chess?

		BOARD-->>ORCH: 200 OK
		Note left of BOARD: jsonrpc: 2.0<br/>id: req-2<br/>result.kind: task<br/>result.id: req-1<br/>result.contextId: cli-session<br/>result.status.state: completed<br/>result.status.message.role: agent<br/>result.status.message.parts[0].text: ...chess answer...<br/>result.artifacts[0].name: response.txt

		ORCH-->>CLI: 200 OK
		Note left of ORCH: jsonrpc: 2.0<br/>id: req-1<br/>result.kind: task<br/>result.id: req-1<br/>result.contextId: cli-session<br/>result.status.state: completed<br/>result.status.message.parts[0].text: ...chess answer...<br/>result.status.message.metadata.handled_by: BoardGameAgent<br/>result.status.message.metadata.route_agent: BoardGameAgent<br/>result.status.message.metadata.inference_agent: BoardGameAgent

		Note over CLI,ORCH: Example 2: How to I bake a vanilla cheesecake?
		CLI->>ORCH: POST / with text "How to I bake a vanilla cheesecake?"
		ORCH->>COOK: POST / with delegated cooking prompt
		COOK-->>ORCH: completed Task with cheesecake answer
		ORCH-->>CLI: completed Task with metadata handled_by=CookingAgent
```

## File-By-File Walkthrough

- `main.py`
	Creates the CLI session, fetches the orchestrator card, sends `message/send` requests, and prints the final text plus routing metadata.

- `src/a2a/server.py`
	Starts exactly one FastAPI service at a time: the orchestrator or any specialist plugin id defined in the `config/specialist_*.yaml` files. Specialist startup loads only the requested plugin; orchestrator startup loads the full directory.

- `src/a2a/orchestrator_service.py`
	Accepts the user A2A request, extracts the input text, runs `OrchestratorAgent` and `InferenceAgent`, picks the final specialist, sends the delegated A2A request to that specialist, and returns the final completed `Task`.

- `src/a2a/specialist_service.py`
	Implements the shared FastAPI service pattern for the specialist services. Each request becomes one ADK run and one completed `Task` response.

- `src/agents/orchestrator_agent.py`
	Defines the memory-bearing orchestrator prompt that rewrites the user request into a self-contained delegated prompt.

- `src/agents/inference_agent.py`
	Defines the classifier that double-checks the best specialist before delegation.

- `src/agents/cooking_agent.py`
	Defines the cooking specialist ADK agent used for recipe, baking, ingredient, and kitchen-technique questions.

- `src/agents/board_game_agent.py`
	Defines the board-game specialist ADK agent used for games, tabletop rules, strategy, and recommendations.

- `src/agents/sports_agent.py`
    Defines the sports specialist ADK agent used for sports, rules, strategy, and recommendations.

- `src/agents/generic_question_agent.py`
	Defines the fallback specialist for requests that do not fit the narrower specialist domains.

- `src/shared/a2a_client.py`
	Wraps the `a2a-sdk` client so the CLI and orchestrator can fetch agent cards and send `message/send` requests.

- `src/shared/protocol.py`
	Contains the small helper layer around `a2a-sdk` models for building requests, completed task responses, agent cards, and extracting text from `Message` or `Task` objects.

- `src/shared/adk_runtime.py`
	Contains the minimal ADK runner helpers for structured outputs and plain text outputs.

- `src/shared/models.py`
	Contains the Pydantic schemas for `RouteDecision` and `InferenceDecision`, which are the structured outputs returned by the orchestrator and inference ADK agents.

- `src/shared/config.py`
	Stores model, endpoint, app, timeout, and config-directory settings, plus backend readiness helpers.

## Run The Services

Start the specialist services in separate terminals:

```powershell
python -m src.a2a.server cooking
python -m src.a2a.server board-game
python -m src.a2a.server sports
python -m src.a2a.server generic
```

Start the orchestrator in another terminal:

```powershell
python -m src.a2a.server orchestrator
```

Then run the CLI client:

```powershell
python main.py
```

## Endpoints

Each service exposes:

- `GET /health`
- `GET /.well-known/agent-card.json`
- `POST /` for JSON-RPC `message/send`

## Default Ports

- Orchestrator: `8000`
- Cooking specialist: `8001`
- Board-game specialist: `8002`
- Generic specialist: `8003`
- Sports specialist: `8004`

Override these with environment variables:

- `ORCHESTRATOR_URL`
- `SPECIALIST_CONFIG_PATH`
- `OLLAMA_MODEL`
- `OLLAMA_BASE_URL`

You can also point the server at a different plugin config directory at startup:

```powershell
python -m src.a2a.server orchestrator --config path/to/config
python -m src.a2a.server board-game --config path/to/config
```

Runtime loading behavior:

- `python -m src.a2a.server orchestrator` loads and validates the full `config/specialist_*.yaml` directory.
- `python -m src.a2a.server cooking` loads only `config/specialist_cooking.yaml`.
- This means one broken unrelated specialist file no longer blocks another specialist from starting, but the orchestrator still enforces full cross-plugin validation.

Each specialist plugin can also override its own model backend:

```yaml
id: cooking
agent_name: CookingAgent
builder: src.agents.cooking_agent:build_cooking_agent
endpoint: http://127.0.0.1:8001
instruction: Answer only cooking questions.
model:
  provider: ollama
  name: ollama/llama3.2
  api_base: http://127.0.0.1:11434
  settings: {}
readiness:
  type: provider
  timeout_seconds: 5.0
```

If `model` is omitted, the specialist falls back to the shared `OLLAMA_MODEL` and `OLLAMA_BASE_URL` settings.
If `instruction` is omitted, the builder falls back to its built-in default instruction.

For non-Ollama providers, use `model.provider`, `model.settings`, and an explicit readiness strategy:

```yaml
id: reasoning
agent_name: ReasoningAgent
builder: src.agents.generic_question_agent:build_generic_question_agent
endpoint: http://127.0.0.1:8010
instruction: Use a concise reasoning style.
model:
  provider: openai
  name: openai/gpt-4.1-mini
  api_base: https://api.openai.com/v1
  settings:
    api_key: ${OPENAI_API_KEY}
    temperature: 0.2
readiness:
  type: http
  url: https://api.openai.com/v1/models
  expected_status: 200
```

Environment interpolation is supported inside the split YAML files for string values, including `model.settings`:

```yaml
model:
  provider: openai
  name: ${OPENAI_MODEL:-openai/gpt-4.1-mini}
  api_base: ${OPENAI_BASE_URL:-https://api.openai.com/v1}
  settings:
    api_key: ${OPENAI_API_KEY}
    organization: ${OPENAI_ORG:-demo-org}
```

`${VAR}` requires the environment variable to be set.
`${VAR:-default}` uses `default` when the environment variable is unset.

## Notes

- The orchestrator keeps conversation memory by reusing the same A2A `contextId` for the CLI session.
- Specialists are stateless per request and run with task-scoped session IDs.
- Specialists can override their instruction, model provider, model settings, and backend readiness strategy per plugin in the `config/specialist_*.yaml` files.