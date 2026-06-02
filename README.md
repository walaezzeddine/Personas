# Personas

Persona Automation is a local web application for generating UX personas, generating test scenarios, and executing those scenarios in a browser with Playwright/MCP.

The project contains:

- A FastAPI backend for website analysis, persona generation, scenario generation, execution history, and persistence.
- A React/Vite frontend for configuring tests, reviewing personas/scenarios, and launching executions.
- A Crawl4AI authenticated crawler used to collect website context before persona generation.
- A custom Playwright MCP server used by the execution agent.

## Project Structure

```text
.
|-- Persona-Tester/
|   |-- Backend/                      # FastAPI backend
|   |-- frontend/web/                 # React + TypeScript frontend
|   |-- mcp-server/playwright-custom/ # Custom Playwright MCP server
|   |-- run_backend.py                # Backend launcher
|   `-- start_backend.py              # Alternative backend launcher
|-- crawler/                          # Authenticated Crawl4AI crawler
`-- README.md
```

## Requirements

Install these on the target machine:

- Git
- Python 3.10 or newer
- Node.js 18 or newer
- npm
- A supported LLM provider key, for example Groq or OpenAI

Recommended for this project:

- Python 3.11+
- Node.js 20+

## 1. Clone the Repository

```bash
git clone https://github.com/walaezzeddine/Personas.git
cd Personas
```

## 2. Backend Setup

From the repository root:

### Windows PowerShell

```powershell
cd Persona-Tester
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r Backend\requirements.txt
```

### macOS/Linux

```bash
cd Persona-Tester
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r Backend/requirements.txt
```

Install Playwright browsers for Python:

```bash
python -m playwright install chromium
```

## 3. Backend Environment Variables

Create this file:

```text
Persona-Tester/Backend/.env
```

Example for Groq:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_BASE_URL=https://api.groq.com/openai/v1

# Optional observability
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=

# Optional alternatives
OPENAI_API_KEY=
GOOGLE_API_KEY=
GITHUB_TOKEN=
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2
```

Do not commit `.env` files. They contain secrets.

## 4. Crawler Setup

The authenticated crawler is in the root `crawler/` folder. Install its dependencies in the same virtual environment:

### Windows PowerShell

```powershell
cd ..\crawler
pip install -r requirements.txt
python -m playwright install chromium
```

### macOS/Linux

```bash
cd ../crawler
pip install -r requirements.txt
python -m playwright install chromium
```

If you run the backend from `Persona-Tester`, the backend orchestrator can call this crawler during authenticated test configuration.

## 5. Custom Playwright MCP Server Setup

From the repository root:

```bash
cd Persona-Tester/mcp-server/playwright-custom
npm install
npm run verify
npx playwright install chromium
```

You usually do not need to start this server manually when using the backend execution flow, but dependencies must be installed.

## 6. Frontend Setup

From the repository root:

```bash
cd Persona-Tester/frontend/web
npm install
```

Optional frontend environment file:

```text
Persona-Tester/frontend/web/.env
```

```env
VITE_API_BASE_URL=http://localhost:5000/api
```

If this variable is omitted, the frontend defaults to `http://localhost:5000/api`.

## 7. Run the Project Locally

Open two terminals.

### Terminal 1: Backend

From the repository root:

```bash
cd Persona-Tester
python run_backend.py
```

Backend URLs:

- API: `http://localhost:5000`
- Swagger docs: `http://localhost:5000/docs`

### Terminal 2: Frontend

From the repository root:

```bash
cd Persona-Tester/frontend/web
npm run dev
```

Frontend URL:

- `http://localhost:5173`

## 8. Production Build Check

Before pushing or deploying, run:

```bash
cd Persona-Tester/frontend/web
npm run build
```

For backend syntax validation:

```bash
cd Persona-Tester
python -m compileall Backend/src
```

## 9. Typical End-to-End Flow

1. Start backend on `http://localhost:5000`.
2. Start frontend on `http://localhost:5173`.
3. Open the frontend.
4. Configure a website test.
5. For authenticated websites, provide credentials in the test configuration UI.
6. Run authenticated crawl and analysis.
7. Generate personas.
8. Review generated scenarios.
9. Execute the scenario with Playwright.
10. Inspect execution logs/history in the UI.

## 10. Troubleshooting

### Backend cannot import dependencies

Make sure the virtual environment is activated and dependencies are installed:

```bash
pip install -r Persona-Tester/Backend/requirements.txt
```

### Browser execution fails

Install Playwright browsers:

```bash
python -m playwright install chromium
```

Also install the MCP server dependencies:

```bash
cd Persona-Tester/mcp-server/playwright-custom
npm install
npx playwright install chromium
```

### Frontend cannot reach backend

Confirm the backend is running:

```text
http://localhost:5000/docs
```

If the backend is hosted elsewhere, set:

```env
VITE_API_BASE_URL=http://your-backend-host:5000/api
```

Then restart `npm run dev`.

### LLM generation fails

Check:

- `LLM_PROVIDER` is set correctly.
- The relevant API key is present in `Persona-Tester/Backend/.env`.
- The model name is valid for the provider.
- The machine has internet access.

For Groq:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

### Authenticated crawl fails

Check:

- The target URL is reachable from the machine.
- Credentials are correct.
- Playwright Chromium is installed.
- The crawler dependencies are installed in the active Python environment.

## 11. Files That Should Not Be Committed

Do not commit:

- `.env`
- `.venv/`
- `node_modules/`
- generated browser screenshots/traces
- local database files if they contain private test data
- authenticated crawler state files such as `auth_state.json`

## 12. Quick Start Summary

```bash
git clone https://github.com/walaezzeddine/Personas.git
cd Personas/Persona-Tester
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r Backend\requirements.txt
python -m playwright install chromium
cd mcp-server\playwright-custom
npm install
npx playwright install chromium
cd ..\..\frontend\web
npm install
cd ..\..
python run_backend.py
```

In another terminal:

```bash
cd Personas/Persona-Tester/frontend/web
npm run dev
```

Open:

```text
http://localhost:5173
```
