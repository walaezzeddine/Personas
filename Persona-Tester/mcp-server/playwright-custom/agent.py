"""
PlaywrightAgent - Dynamic tool-based agent WITHOUT HARDCODE.
Discovers all available tools from MCP server and uses LLM to decide which to call.
Full agent loop with tool binding. Pure configuration-driven approach.
"""

import os
import json
import time
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional, List

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    BaseMessage,
)
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

CUSTOM_MCP_SERVER_PATH = Path(__file__).parent / "server.js"


def _env_truthy(name: str, default: bool = False) -> bool:
    """Parse a boolean env var."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


_DEFAULT_SHOW_BROWSER = _env_truthy("PLAYWRIGHT_SHOW_BROWSER", default=True)


class PlaywrightTestAgent:
    """
    Dynamic agent that discovers tools from MCP server and uses LLM
    to decide which tools to call and in what order.
    No hardcoded tool definitions or scripts.
    """

    def __init__(self, provider: str = "openai", model: str = None, temperature: float = 0.2, max_steps: int = 30):
        self.provider = provider
        self.temperature = temperature
        self.max_steps = max_steps
        self.llm = self._init_llm(provider, model)
        self.available_tools: Dict[str, Dict[str, Any]] = {}
        self.session: Optional[ClientSession] = None
        self.execution_log: List[str] = []

    def _init_llm(self, provider: str, model: str = None) -> ChatOpenAI:
        """Initialize LLM based on provider. Supports tool_choice."""
        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            return ChatOpenAI(
                model=model or os.getenv("OLLAMA_MODEL", "qwen3.5:cloud"),
                base_url=base_url,
                api_key="ollama",
                temperature=self.temperature,
                max_tokens=4000,
            )
        elif provider == "github":
            api_key = os.getenv("GITHUB_TOKEN")
            if not api_key:
                raise ValueError("GITHUB_TOKEN not set")
            return ChatOpenAI(
                model=model or "gpt-4o-mini",
                base_url="https://models.github.ai/inference",
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=4000,
            )
        elif provider == "google":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not set")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-1.5-flash",
                google_api_key=api_key,
                temperature=self.temperature,
                max_output_tokens=4000,
            )
        else:  # openai default
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            base_url = os.getenv("OPENAI_BASE_URL")
            return ChatOpenAI(
                model=model or os.getenv("OPENAI_MODEL", "gpt-4-mini"),
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=4000,
                base_url=base_url if base_url else None,
            )

    async def _initialize_mcp_session(self) -> None:
        """Connect to MCP server and fetch available tools dynamically."""
        if self.session:
            return

        server_params = StdioServerParameters(
            command="node",
            args=[str(CUSTOM_MCP_SERVER_PATH)],
        )

        self._read, self._write = await stdio_client(server_params).__aenter__()
        self.session = ClientSession(self._read, self._write)
        await self.session.initialize()

        # Discover all available tools dynamically—NO HARDCODE
        tools_response = await self.session.list_tools()
        if hasattr(tools_response, 'tools'):
            for tool_def in tools_response.tools:
                tool_name = tool_def.name if hasattr(tool_def, 'name') else tool_def.get('name')
                self.available_tools[tool_name] = {
                    'name': tool_name,
                    'description': getattr(tool_def, 'description', tool_def.get('description', '')),
                    'inputSchema': getattr(tool_def, 'inputSchema', tool_def.get('inputSchema', {})),
                }
                self.execution_log.append(f"✓ Tool: {tool_name}")

    async def _close_mcp_session(self) -> None:
        """Close MCP session."""
        if self.session:
            await self.session.close()
            self.session = None

    async def _call_mcp_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Call a tool via MCP and return result."""
        if not self.session:
            return {"success": False, "error": "MCP session not initialized"}

        try:
            result = await self.session.call_tool(tool_name, args)
            result_text = ""
            if isinstance(result, list):
                for item in result:
                    if isinstance(item, dict) and "text" in item:
                        result_text += item["text"]
                    elif hasattr(item, "text"):
                        result_text += item.text
            elif hasattr(result, 'content'):
                for item in result.content:
                    if hasattr(item, "text"):
                        result_text += item.text
            else:
                result_text = str(result)

            try:
                return json.loads(result_text)
            except (json.JSONDecodeError, TypeError):
                return {"success": False, "raw_output": result_text}
        except Exception as e:
            return {"success": False, "error": str(e)}

    async def run_agent_loop(
        self,
        url: str,
        objective: str,
        persona: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run the agent loop: Plan -> Call Tools -> Observe -> Repeat. ZERO hardcode."""
        await self._initialize_mcp_session()
        start_time = time.time()

        try:
            # Build tool list dynamically—ALL tools from MCP
            tool_list = "\n".join([
                f"- `{name}`: {info['description']}"
                for name, info in self.available_tools.items()
            ])

            # Extract persona context dynamically
            persona_name = persona.get("nom", "User")
            persona_context = {k: v for k, v in persona.items() if k not in ['id', 'nom', 'objectif']}

            system_prompt = f"""You are an automation expert with access to browser tools.

## Available Tools (use ANY of these):
{tool_list}

## Task:
Navigate to {url} and accomplish: {objective}

## Context:
- User: {persona_name}
- Details: {json.dumps(persona_context, indent=2)[:500]}

## Rules:
1. Use tools dynamically based on task needs.
2. Observe results and adapt strategy.
3. Reach the objective or max steps.
4. Always use tool calls—never code generation."""

            messages: List[BaseMessage] = [SystemMessage(content=system_prompt)]
            messages.append(HumanMessage(content=f"Begin: {objective}"))

            step = 0
            while step < self.max_steps:
                step += 1
                self.execution_log.append(f"\n--- Step {step}/{self.max_steps} ---")

                # Get LLM decision
                response = await asyncio.to_thread(self.llm.invoke, messages)

                # Check for tool calls
                if hasattr(response, 'tool_calls') and response.tool_calls:
                    messages.append(AIMessage(content=response.content, tool_calls=response.tool_calls))

                    for tool_call in response.tool_calls:
                        tool_name = tool_call.get('name') if isinstance(tool_call, dict) else tool_call.name
                        tool_args = tool_call.get('args') if isinstance(tool_call, dict) else tool_call.args

                        self.execution_log.append(f"→ {tool_name}")

                        tool_result = await self._call_mcp_tool(tool_name, tool_args)
                        self.execution_log.append(f"  Result: {str(tool_result)[:60]}...")

                        messages.append(
                            ToolMessage(
                                tool_use_id=tool_call.get('id', f'call_{step}'),
                                name=tool_name,
                                content=json.dumps(tool_result) if isinstance(tool_result, dict) else str(tool_result),
                            )
                        )
                else:
                    messages.append(AIMessage(content=response.content))
                    self.execution_log.append(f"✓ Completed")
                    break

            return {
                "success": True,
                "status": "completed" if step < self.max_steps else "max_steps_reached",
                "steps": step,
                "execution_log": self.execution_log,
                "duration_ms": int((time.time() - start_time) * 1000),
                "available_tools": list(self.available_tools.keys()),
            }

        except Exception as e:
            self.execution_log.append(f"ERROR: {str(e)}")
            return {
                "success": False,
                "status": "error",
                "error": str(e),
                "execution_log": self.execution_log,
                "duration_ms": int((time.time() - start_time) * 1000),
            }
        finally:
            await self._close_mcp_session()

    async def run(
        self,
        url: str,
        persona: Dict[str, Any],
        browser_name: str = "chromium",
    ) -> Dict[str, Any]:
        """Main entry point. Uses dynamic agent loop."""
        execution_id = f"{int(time.time() * 1000)}"
        start_time = time.time()

        try:
            objective = persona.get("objectif", "Test website")

            result = await self.run_agent_loop(
                url=url,
                objective=objective,
                persona=persona,
            )

            return {
                "id": execution_id,
                "url": url,
                "persona_id": persona.get("id", "unknown"),
                "status": result.get("status"),
                "execution_log": result.get("execution_log", []),
                "duration_ms": result.get("duration_ms", 0),
                "available_tools": result.get("available_tools", []),
            }

        except Exception as e:
            return {
                "id": execution_id,
                "url": url,
                "persona_id": persona.get("id", "unknown"),
                "status": "error",
                "error": str(e),
                "execution_log": [str(e)],
                "duration_ms": int((time.time() - start_time) * 1000),
            }


# Backward-compatible wrapper
async def run_playwright_test(
    url: str,
    persona: Dict[str, Any],
    provider: str = "openai",
    browser_name: str = "chromium",
) -> Dict[str, Any]:
    """Convenience wrapper."""
    agent = PlaywrightTestAgent(provider=provider)
    return await agent.run(url=url, persona=persona, browser_name=browser_name)
