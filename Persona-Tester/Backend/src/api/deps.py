"""
Shared singletons, startup code, and helpers used by every router.
"""

import os
import sys
import asyncio
import importlib
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from ..models.db_manager import get_db

logger = logging.getLogger(__name__)

# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Persona Automation Dashboard API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Database singleton ───────────────────────────────────────────────────────

db = get_db()

# Ensure playwright table exists on startup.
try:
    db.ensure_playwright_table()
    print("✅ Playwright DB table ensured")
except Exception as e:
    print(f"⚠️  Could not ensure playwright DB table: {e}")

# ── Playwright agent loading ─────────────────────────────────────────────────

def _load_playwright_agent():
    """Load PlaywrightTestAgent by inserting its directory onto sys.path."""
    agent_dir = Path(__file__).resolve().parents[3] / "mcp-server" / "playwright-custom"
    if not agent_dir.exists():
        print("⚠️  PlaywrightTestAgent not available (mcp-server/playwright-custom not found)")
        return None
    if str(agent_dir) not in sys.path:
        sys.path.insert(0, str(agent_dir))
    try:
        mod = importlib.import_module("agent")
        agent_cls = getattr(mod, "PlaywrightTestAgent", None)
        if agent_cls is None:
            print("⚠️  PlaywrightTestAgent class not found in agent.py")
        else:
            print("✅ PlaywrightTestAgent loaded")
        return agent_cls
    except Exception as e:
        print(f"⚠️  Failed to load PlaywrightTestAgent: {e}")
        return None


PlaywrightTestAgent = _load_playwright_agent()
PLAYWRIGHT_AGENT_AVAILABLE = PlaywrightTestAgent is not None


# ── Coroutine helper ─────────────────────────────────────────────────────────

def _run_coro_sync(coro):
    """Run a coroutine safely whether an event loop is already running or not."""
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import nest_asyncio

    nest_asyncio.apply()
    return running_loop.run_until_complete(coro)
