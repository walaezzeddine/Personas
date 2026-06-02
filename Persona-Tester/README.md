# Persona Automation - Architecture

This document describes the current architecture of the Persona Automation application.

For installation and deployment instructions, use the root `README.md`.

## Purpose

Persona Automation helps test a real website by simulating user personas.

The application can:

- analyze a website from crawled browser content,
- generate grounded UX personas for a shared objective,
- generate a test scenario for each persona,
- execute a scenario in a browser through Playwright/MCP,
- store personas, scenarios, execution logs, and traces for review.

## Physical Architecture

```text
Persona-Tester/
|-- Backend/
|   |-- src/
|   |   |-- main.py                         # Backend entry point
|   |   |-- api/
|   |   |   |-- routes.py                   # FastAPI app composition
|   |   |   |-- deps.py                     # Shared app/dependencies
|   |   |   `-- routers/                    # Domain routers/endpoints
|   |   |       |-- generation.py           # Website/test config/persona generation
|   |   |       |-- playwright.py           # Scenario generation and browser execution
|   |   |       |-- personas.py             # Persona CRUD and action refresh
|   |   |       |-- websites.py             # Website lookup/deletion
|   |   |       |-- runs.py                 # Run trace/history endpoints
|   |   |       `-- stats.py                # Dashboard analytics
|   |   |-- agents/
|   |   |   |-- persona_generator.py        # LLM persona generation and quality gates
|   |   |   |-- persona_agent.py            # ReAct execution runtime
|   |   |   |-- persona_action_planner.py   # Persona action planning/review
|   |   |   |-- action_executor.py          # Runtime action guards/helpers
|   |   |   |-- dom_parser.py               # DOM/ref parsing helpers
|   |   |   |-- trace_formatter.py          # Trace/task formatting helpers
|   |   |   `-- website_context.py          # Website context utilities
|   |   |-- tools/
|   |   |   |-- website_analyzer.py         # Website/crawl analysis
|   |   |   |-- scenario_generator.py       # Scenario generation and sanitization
|   |   |   |-- crawler_orchestrator.py     # Authenticated crawler orchestration
|   |   |   |-- workflow_context.py         # Objective-specific workflow slice
|   |   |   |-- dom_extractor.py            # Compact DOM extraction
|   |   |   `-- parser.py                   # ReAct response parsing
|   |   |-- prompts/
|   |   |   |-- builder.py                  # Persona execution system prompt
|   |   |   `-- execution_prompt.py         # Runtime execution policy prompt
|   |   |-- models/
|   |   |   `-- db_manager.py              # SQLite persistence layer
|   |   |-- observability/                 # Langfuse/cost/quality telemetry
|   |   `-- utils/
|   |       `-- config.py                  # Runtime configuration
|   |-- database/
|   |   `-- schema.sql
|   |-- data/                             # Generated persona/scenario files
|   `-- requirements.txt
|-- frontend/
|   `-- web/
|       |-- src/
|       |   |-- App.tsx                    # Main dashboard
|       |   |-- TestConfigurationWizard.tsx # Test setup wizard
|       |   |-- PersonaDetailModal.tsx     # Persona/scenario detail view
|       |   |-- ScriptModal.tsx            # Scenario/script review
|       |   |-- CheckActionsModal.tsx      # Action review UI
|       |   |-- PlaywrightHistory.tsx      # Execution history
|       |   |-- TraceViewer.tsx            # Run trace viewer
|       |   |-- config.ts                  # API base URL config
|       |   |-- types/                     # Shared frontend types
|       |   `-- utils/                     # Frontend display utilities
|       `-- package.json
|-- mcp-server/
|   `-- playwright-custom/
|       |-- server.js                     # Custom Node MCP server
|       |-- agent.py                      # Python-side agent helper
|       `-- package.json
`-- run_backend.py                       # Backend launcher from Persona-Tester/
```

The authenticated crawler lives at repository root:

```text
../crawler/
|-- main.py
|-- crawler/
|   |-- auth.py
|   |-- crawl.py
|   `-- utils.py
|-- config.yaml
`-- requirements.txt
```

## Runtime Ports

- Frontend: `http://localhost:5173`
- Backend API: `http://localhost:5000`
- Backend docs: `http://localhost:5000/docs`
- Optional local Ollama: `http://localhost:11434/v1`

## Logical Pipeline

### 1. Test Configuration

The user configures a test from the frontend wizard.

Main endpoint paths:

- `POST /api/test-config`
- `POST /api/test-config-authenticated`

The authenticated endpoint runs the external `crawler/` pipeline before analysis.

### 2. Crawl and Website Analysis

For authenticated flows:

1. `crawler_orchestrator.py` starts the Crawl4AI subprocess.
2. The crawler logs in when credentials are provided.
3. It writes crawled page data.
4. `website_analyzer.py` builds a structured website analysis.
5. `workflow_context.py` extracts objective-specific controls, fields, pages, actions, and verification cues.

The analyzer can use an LLM first, then fallback to deterministic crawler-derived context when JSON synthesis fails.

### 3. Persona Generation

`persona_generator.py` generates personas from:

- website analysis,
- workflow context,
- shared test objective,
- optional demographics,
- site evidence and observed controls.

It then applies deterministic quality gates:

- objective alignment,
- site grounding,
- behavioral diversity,
- device/speed/style contrast,
- unsupported behavior detection,
- script-like behavior cleanup,
- quality score calculation.

The generator is LLM-first. Deterministic fallback personas are disabled unless explicitly enabled by configuration.

### 4. Scenario Generation

`scenario_generator.py` generates one scenario per persona.

Scenario output includes:

- `name`,
- `description`,
- `key_actions`,
- `success_criteria`,
- `strict_done_validation`.

The generator uses Gherkin/business-flow context when available. It sanitizes LLM output to avoid unsupported steps, such as invented status checks or wrong submit labels.

### 5. Human Review in Frontend

The frontend lets the user inspect:

- personas,
- persona motivations and behavior patterns,
- generated scenario steps,
- execution history,
- traces and step logs.

Important UI components:

- `TestConfigurationWizard.tsx`
- `PersonaDetailModal.tsx`
- `ScriptModal.tsx`
- `CheckActionsModal.tsx`
- `PlaywrightHistory.tsx`
- `TraceViewer.tsx`

### 6. Browser Execution

`persona_agent.py` executes scenarios using a ReAct loop:

```text
Observation -> Thought -> Action -> Tool result -> Updated observation
```

The runtime uses:

- Playwright/MCP browser tools,
- compact DOM snapshots,
- visible refs and labels,
- action guards,
- stale-ref recovery,
- auth-flow guards,
- combobox/dropdown handling,
- post-save verification requirements,
- strict completion checks.

The browser page state is treated as the operational source of truth. The scenario guides intent, but the agent must interact with visible page elements.

### 7. Persistence and Traceability

The backend stores:

- websites,
- website analyses,
- personas,
- generated scenarios,
- execution records,
- step-by-step traces,
- run logs and statuses.

Primary persistence layer:

- `Backend/src/models/db_manager.py`
- `Backend/database/schema.sql`

## API Architecture

`Backend/src/api/routes.py` mounts domain routers. The actual endpoints live in `Backend/src/api/routers/`.

Important endpoints:

- `POST /api/generate`
- `POST /api/test-config`
- `POST /api/test-config-authenticated`
- `GET /api/test-config/status/{session_id}`
- `GET /api/personas`
- `GET /api/personas/{persona_id}`
- `PUT /api/personas/{persona_id}/actions`
- `POST /api/personas/{persona_id}/generate-actions`
- `GET /api/websites`
- `GET /api/websites/{website_id}`
- `POST /api/playwright/generate`
- `POST /api/playwright/run-script`
- `GET /api/playwright/executions`
- `GET /api/playwright/executions/{execution_id}`
- `GET /api/playwright/executions/{execution_id}/logs`
- `PUT /api/playwright/executions/{execution_id}/script`
- `GET /api/runs`
- `POST /api/runs/start`
- `GET /api/runs/{run_id}/steps`
- `GET /api/runs/{run_id}/trace`
- `GET /api/stats`
- `GET /api/analytics`

## LLM Provider Architecture

The backend supports multiple providers through environment variables:

- Groq
- OpenAI
- Google
- GitHub Models
- Ollama

The current runtime reads provider/model configuration from `Backend/.env`.

Example:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key
GROQ_MODEL=llama-3.3-70b-versatile
```

## Design Principles

### Layered Responsibilities

- Frontend: user workflow, display, review, execution controls.
- API routers: request validation and orchestration.
- Agents/tools: LLM generation, analysis, runtime reasoning, browser interaction.
- Database: traceability, auditability, and replay support.
- Crawler/MCP: external browser automation support.

### LLM plus Deterministic Guards

The project does not trust LLM output blindly.

It uses LLMs for:

- summarization,
- persona creation,
- scenario drafting,
- browser reasoning.

It uses deterministic code for:

- JSON parsing and repair,
- persona quality checks,
- scenario sanitization,
- UI-action safety,
- post-save verification,
- run status classification.

### Traceable End-to-End Runs

Each stage creates an artifact:

```text
configuration -> crawl -> analysis -> persona -> scenario -> execution trace
```

This makes debugging easier and allows generation/execution quality to improve incrementally.

## Recommended Startup

From `Persona-Tester/`:

```bash
python run_backend.py
```

From `Persona-Tester/frontend/web/`:

```bash
npm run dev
```

For full setup and deployment steps, see the root `README.md`.
