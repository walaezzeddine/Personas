"""
Persona Automation Dashboard - FastAPI Backend
Professional REST API for the persona generation system
"""

import os
import sys
import time
import json
import asyncio
import re
import logging
import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
print(f"📝 Loading .env from: {env_path}")
print(f"📝 .env exists: {env_path.exists()}")

# Backend relative imports
from ..models.db_manager import get_db
from ..agents.persona_generator import PersonaGenerator
from ..tools.website_analyzer import WebsiteAnalyzer
from ..tools.crawler_orchestrator import run_authenticated_crawl_and_analyze_async
from ..agents.persona_agent import PersonaAgent
from ..agents.persona_action_planner import PersonaActionPlanner

logger = logging.getLogger(__name__)

try:
    from ..utils.config import Config
except Exception as config_error:
    print(f"Warning: Could not import Config: {config_error}")
    Config = None


def _run_coro_sync(coro):
    """Run a coroutine safely whether an event loop is already running or not."""
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import nest_asyncio

    nest_asyncio.apply()
    return running_loop.run_until_complete(coro)


def _load_latest_website_analysis(website_id: str, fallback_url: str = "") -> dict:
    """Load the most recent website analysis JSON for a website."""
    website_analysis: dict = {}
    try:
        conn = db._connect()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT raw_json FROM website_analyses WHERE website_id = ? ORDER BY analyzed_at DESC LIMIT 1",
            (website_id,),
        )
        row = cursor.fetchone()
        conn.close()
        if row and row[0]:
            parsed = json.loads(row[0])
            if isinstance(parsed, dict):
                website_analysis = parsed
    except Exception:
        website_analysis = {}

    website_analysis.setdefault("url", fallback_url)
    website_analysis.setdefault("domain", fallback_url)
    return website_analysis


def _scenario_needs_refresh(
    scenario: dict,
    scenario_generator,
    website_analysis: dict,
    website_url: str,
    objective: str,
) -> bool:
    """Return True when a stored scenario no longer matches current sanitization rules."""
    if not isinstance(scenario, dict):
        return True

    key_actions = scenario.get("key_actions", [])
    success_criteria = scenario.get("success_criteria", [])
    if not isinstance(key_actions, list) or not key_actions:
        return True

    sanitized_actions = scenario_generator._sanitize_key_actions(  # noqa: SLF001
        [str(a) for a in key_actions if str(a).strip()],
        website_analysis,
        website_url,
        objective,
    )
    sanitized_success = scenario_generator._sanitize_key_actions(  # noqa: SLF001
        [str(c) for c in success_criteria if str(c).strip()],
        website_analysis,
        website_url,
        objective,
    )[:6]

    original_actions = [str(a).strip() for a in key_actions if str(a).strip()]
    original_success = [str(c).strip() for c in success_criteria if str(c).strip()]

    return sanitized_actions != original_actions or sanitized_success != original_success


def _parse_scenario_json(raw_value: Any) -> Optional[dict]:
    """Best-effort parse of stored scenario JSON."""
    if isinstance(raw_value, dict):
        return raw_value
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    try:
        parsed = json.loads(raw_value)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _persist_scenario_to_persona(persona_id: str, scenario: dict) -> None:
    """Persist an edited/exact scenario back into persona_json so execution uses it."""
    if not isinstance(scenario, dict):
        return

    conn = db._connect()
    cursor = conn.cursor()
    cursor.execute("SELECT persona_json FROM personas WHERE id = ?", (persona_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return

    persona_json: dict = {}
    if row[0]:
        try:
            parsed = json.loads(row[0])
            if isinstance(parsed, dict):
                persona_json = parsed
        except (json.JSONDecodeError, TypeError):
            persona_json = {}

    cleaned_actions = []
    raw_actions = scenario.get("key_actions")
    if isinstance(raw_actions, list):
        cleaned_actions = [str(action).strip() for action in raw_actions if str(action).strip()]

    persona_json["scenario"] = scenario
    if cleaned_actions:
        persona_json["actions_site"] = cleaned_actions
        persona_json["actions_site_source"] = "user"

    cursor.execute(
        "UPDATE personas SET persona_json = ? WHERE id = ?",
        (json.dumps(persona_json, ensure_ascii=False), persona_id),
    )
    conn.commit()
    conn.close()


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


db = get_db()

# Ensure playwright table exists on startup.
try:
    db.ensure_playwright_table()
    print("✅ Playwright DB table ensured")
except Exception as e:
    print(f"⚠️  Could not ensure playwright DB table: {e}")

# Load custom Playwright MCP agent from repo path.
_repo_root = Path(__file__).resolve().parents[3]
PlaywrightTestAgent = None
PLAYWRIGHT_AGENT_AVAILABLE = False
for _agent_path in [
    _repo_root / "mcp-server" / "playwright-custom" / "agent.py",
    _repo_root / "mcp_servers" / "playwright_custom" / "agent.py",
]:
    if _agent_path.exists():
        try:
            _spec = importlib.util.spec_from_file_location("playwright_custom_agent", str(_agent_path))
            if _spec and _spec.loader:
                _module = importlib.util.module_from_spec(_spec)
                _spec.loader.exec_module(_module)
                PlaywrightTestAgent = getattr(_module, "PlaywrightTestAgent", None)
                PLAYWRIGHT_AGENT_AVAILABLE = PlaywrightTestAgent is not None
                if PLAYWRIGHT_AGENT_AVAILABLE:
                    print("✅ PlaywrightTestAgent loaded")
                break
        except Exception as e:
            print(f"⚠️  Failed to load PlaywrightTestAgent from {_agent_path}: {e}")

if not PLAYWRIGHT_AGENT_AVAILABLE:
    print("⚠️  PlaywrightTestAgent not available")


class DeleteWebsiteRequest(BaseModel):
    id: str


class GeneratePersonasRequest(BaseModel):
    url: str
    num_personas: int = 3
    provider: str = "openai"
    analyzer_model: str | None = None
    generator_model: str | None = None
    output_dir: str = "Backend/data/personas"
    save_analysis: bool = False
    no_scraping: bool = False


class RunPersonaRequest(BaseModel):
    persona_id: str
    start_url: str | None = None


class RunPlaywrightTestRequest(BaseModel):
    persona_id: str
    start_url: str | None = None
    browser_name: str = "chromium"
    provider: str = "openai"
    model: str | None = None


class RunSavedPlaywrightScriptRequest(BaseModel):
    execution_id: str
    browser_name: str = "chromium"
    provider: str = "openai"
    model: str | None = None
    force: bool = False


class UpdatePlaywrightScriptRequest(BaseModel):
    generated_script: str


class UpdatePersonaActionsRequest(BaseModel):
    actions: list[str] = []


class GenerateActionsRequest(BaseModel):
    start_url: str | None = None
    provider: str = "openai"
    model: str | None = None
    temperature: float = 0.5
    use_saved: bool = False


class DemographicValue(BaseModel):
    id: str
    value: str
    weight: int


class DemographicField(BaseModel):
    id: str
    name: str
    label: str
    values: list[DemographicValue]


class TestConfigurationRequest(BaseModel):
    url: str
    numParticipants: int
    participantTask: str
    examplePersona: str = ""
    demographics: list[DemographicField]


_NOISY_BROWSER_ACTIONS = {"browser_navigate", "browser_click"}
_RUNNING_STALE_TIMEOUT_SECONDS = 900


def _extract_action_from_thought(thought: str) -> str:
    """Best-effort action extraction from THOUGHT text when action field is missing."""
    if not isinstance(thought, str) or not thought:
        return ""
    match = re.search(r"ACTION\s*:\s*([a-zA-Z0-9_]+)", thought, flags=re.IGNORECASE)
    return match.group(1) if match else ""


def _normalize_execution_log_entry(entry: Any, index: int) -> dict:
    """Normalize raw execution log entries to a stable API shape."""
    if isinstance(entry, str):
        return {
            "index": index,
            "step": index + 1,
            "action": "",
            "status": "",
            "response": entry,
            "error": None,
            "result_preview": "",
            "thought": "",
            "raw": entry,
        }

    if isinstance(entry, dict):
        step_val = entry.get("step", index + 1)
        action = str(entry.get("action") or "").strip()
        thought = str(entry.get("thought") or "")
        if not action:
            action = _extract_action_from_thought(thought)

        return {
            "index": index,
            "step": step_val,
            "action": action,
            "status": str(entry.get("status") or ""),
            "response": str(entry.get("response") or ""),
            "error": entry.get("error"),
            "result_preview": str(entry.get("result_preview") or ""),
            "thought": thought,
            "raw": entry,
        }

    return {
        "index": index,
        "step": index + 1,
        "action": "",
        "status": "",
        "response": str(entry),
        "error": None,
        "result_preview": "",
        "thought": "",
        "raw": entry,
    }


def _parse_db_timestamp(value: Any) -> Optional[datetime]:
    """Parse SQLite timestamp (UTC) into timezone-aware datetime."""
    if not value:
        return None
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


@app.get("/api/stats")
def get_stats():
    """Get dashboard statistics."""
    print("\n🔍 Fetching stats from database...")
    stats = db.get_stats()
    print(f"✅ Stats retrieved: {stats}")

    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT
            COUNT(CASE WHEN status = 'success' THEN 1 END) as success,
            COUNT(*) as total
        FROM test_runs
        """
    )
    row = cursor.fetchone()
    success_rate = (row[0] / row[1] * 100) if row[1] > 0 else 0

    cursor.execute(
        """
        SELECT w.type, COUNT(p.id) as count
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        GROUP BY w.type
        """
    )
    personas_by_type = [{"type": row[0], "count": row[1]} for row in cursor.fetchall()]

    cursor.execute(
        """
        SELECT 'persona' as type, nom as title, created_at as timestamp
        FROM personas
        UNION ALL
        SELECT 'website' as type, domain as title, created_at as timestamp
        FROM websites
        UNION ALL
        SELECT 'analysis' as type, 'Analysis for ' || website_id as title, analyzed_at as timestamp
        FROM website_analyses
        ORDER BY timestamp DESC
        LIMIT 10
        """
    )
    recent_activity = [{"type": row[0], "title": row[1], "timestamp": row[2]} for row in cursor.fetchall()]

    conn.close()

    return {
        "websites": stats["websites"],
        "personas": stats["personas"],
        "test_runs": stats["test_runs"],
        "success_rate": round(success_rate, 1),
        "personas_by_type": personas_by_type,
        "recent_activity": recent_activity,
    }


@app.get("/api/websites")
def get_websites():
    """Get all websites."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT w.id, w.url, w.domain, w.type, w.description, w.created_at,
               COUNT(DISTINCT p.id) as persona_count,
               COUNT(DISTINCT a.id) as analysis_count
        FROM websites w
        LEFT JOIN personas p ON w.id = p.website_id
        LEFT JOIN website_analyses a ON w.id = a.website_id
        GROUP BY w.id
        ORDER BY w.created_at DESC
        """
    )

    websites = []
    for row in cursor.fetchall():
        websites.append(
            {
                "id": row[0],
                "url": row[1],
                "domain": row[2],
                "type": row[3],
                "description": row[4],
                "created_at": row[5],
                "persona_count": row[6],
                "analysis_count": row[7],
            }
        )

    conn.close()
    return websites


@app.get("/api/websites/{website_id}")
def get_website(website_id: str):
    """Get website details."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM websites WHERE id = ?", (website_id,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Website not found")

    website = {
        "id": row[0],
        "url": row[1],
        "domain": row[2],
        "type": row[3],
        "description": row[4],
        "created_at": row[5],
    }

    cursor.execute(
        """
        SELECT id, description, llm_provider, llm_model, analyzed_at
        FROM website_analyses WHERE website_id = ?
        ORDER BY analyzed_at DESC
        """,
        (website_id,),
    )
    website["analyses"] = [
        {"id": r[0], "description": r[1], "provider": r[2], "model": r[3], "date": r[4]}
        for r in cursor.fetchall()
    ]

    cursor.execute(
        """
        SELECT id, nom, type_persona, device, vitesse, objectif
        FROM personas WHERE website_id = ?
        """,
        (website_id,),
    )
    website["personas"] = [
        {"id": r[0], "name": r[1], "type": r[2], "device": r[3], "speed": r[4], "objective": r[5]}
        for r in cursor.fetchall()
    ]

    conn.close()
    return website


@app.delete("/api/websites")
def delete_website(payload: DeleteWebsiteRequest):
    """Delete a website and its related data."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute("DELETE FROM personas WHERE website_id = ?", (payload.id,))
    cursor.execute("DELETE FROM website_analyses WHERE website_id = ?", (payload.id,))
    cursor.execute("DELETE FROM generation_sessions WHERE website_id = ?", (payload.id,))
    cursor.execute("DELETE FROM websites WHERE id = ?", (payload.id,))

    conn.commit()
    conn.close()

    return {"success": True}


def _generate_persona_type_from_behavior(persona: dict) -> str:
    """Generate a descriptive type for a persona based on their behavior."""
    behavioral_profile = persona.get("behavioral_profile")
    if isinstance(behavioral_profile, dict):
        summary = str(behavioral_profile.get("summary", "")).strip()
        if summary:
            return summary

    persona_title = str(persona.get("persona_title", "")).strip()
    if persona_title:
        return persona_title

    general_description = str(persona.get("general_description", "")).strip()
    if general_description:
        first_sentence = general_description.split(".", 1)[0].strip()
        if first_sentence:
            return first_sentence

    # Extract behavior attributes
    vitesse = str(persona.get("vitesse_navigation", "")).lower()
    style = str(persona.get("style_navigation", "")).lower()
    prix = str(persona.get("sensibilite_prix", "")).lower()

    # Determine navigation style
    if "impulsif" in style or "impulsive" in style:
        style_adj = "Impulsif"
    elif "prudent" in style or "careful" in style:
        style_adj = "Prudent"
    else:
        style_adj = "Réfléchi"

    # Price sensitivity
    if "haute" in prix or "high" in prix:
        price_type = "Économe"
    else:
        price_type = "Généreux"

    # Website type
    website_type = str(persona.get("website_type", "")).lower()

    if "e-commerce" in website_type or "shopping" in website_type or "achat" in website_type:
        if "impulsif" in style.lower():
            return "Acheteur Impulsif"
        if "haute" in prix.lower():
            return "Acheteur Économe"
        return f"Acheteur {style_adj}"

    if "voyage" in website_type or "travel" in website_type or "booking" in website_type:
        if "haute" in prix.lower():
            return "Voyageur Économe"
        return f"Voyageur {style_adj}"

    if "banc" in website_type or "finance" in website_type or "bank" in website_type:
        if "impulsif" in style.lower():
            return "Client Impulsif"
        return f"Client {style_adj}"

    # Default
    return f"Navigateur {style_adj}"


def _default_model_for_provider(provider: str) -> str:
    """Return the env-backed default model for a given provider."""
    normalized = str(provider or "").strip().lower()
    if normalized == "groq":
        return os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    if normalized == "github":
        return os.getenv("GITHUB_MODEL", "gpt-4.1-mini")
    if normalized == "google":
        return os.getenv("GOOGLE_MODEL", "gemini-1.5-flash")
    if normalized == "ollama":
        return os.getenv("OLLAMA_MODEL", "qwen2")
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


@app.get("/api/personas")
def get_personas():
    """Get all personas."""
    print("\n🔍 Fetching personas from database...")
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT p.id, p.nom, p.type_persona, p.device, p.vitesse, p.patience_sec,
               p.objectif, p.website_id, p.is_active, p.created_at,
               w.domain, w.type as website_type, p.persona_json
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        ORDER BY p.created_at DESC
        """
    )

    personas = []
    for row in cursor.fetchall():
        # Try to parse persona_json
        persona_data = {}
        try:
            if row[12]:
                persona_data = json.loads(row[12])
        except:
            pass

        # Build response - prioritize persona_type from persona_json
        response = {
            "id": row[0],
            "name": row[1],
            "nom": row[1],
            "type": row[2],
            "device": row[3],
            "speed": row[4],
            "vitesse_navigation": row[4],
            "patience": row[5],
            "patience_attente_sec": row[5],
            "objective": row[6],
            "objectif": row[6],
            "website_id": row[7],
            "is_active": bool(row[8]),
            "created_at": row[9],
            "website_domain": row[10],
            "website_type": row[11],
            # Include all detailed fields from persona_json
            **persona_data
        }

        if not response.get("general_description"):
            behavioral_profile = response.get("behavioral_profile")
            if isinstance(behavioral_profile, dict) and behavioral_profile.get("summary"):
                response["general_description"] = behavioral_profile["summary"]

        if not response.get("persona_title"):
            response["persona_title"] = _generate_persona_type_from_behavior(response)

        # Ensure persona_type exists - generate it if missing
        if "persona_type" not in response or not response["persona_type"]:
            # Generate persona_type from behavior if missing
            persona_type = _generate_persona_type_from_behavior(response)
            response["persona_type"] = persona_type

        personas.append(response)

    conn.close()
    print(f"✅ Found {len(personas)} personas in database")
    return personas


@app.get("/api/personas/{persona_id}")
def get_persona(persona_id: str):
    """Get persona details."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT p.*, w.domain, w.type as website_type
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        WHERE p.id = ?
        """,
        (persona_id,),
    )

    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Persona not found")

    columns = [desc[0] for desc in cursor.description]
    persona = dict(zip(columns, row))

    cursor.execute(
        """
        SELECT id, status, steps_count, duration_sec, started_at
        FROM test_runs WHERE persona_id = ?
        ORDER BY started_at DESC
        """,
        (persona_id,),
    )
    persona["test_runs"] = [
        {"id": r[0], "status": r[1], "steps": r[2], "duration": r[3], "date": r[4]}
        for r in cursor.fetchall()
    ]

    conn.close()
    return persona


@app.post("/api/personas/{persona_id}/toggle")
def toggle_persona(persona_id: str):
    """Toggle persona active status."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute("UPDATE personas SET is_active = NOT is_active WHERE id = ?", (persona_id,))
    conn.commit()

    cursor.execute("SELECT is_active FROM personas WHERE id = ?", (persona_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        diagnostics = {
            "error": "persona_not_found",
            "persona_id": persona_id,
            "hint": "Refresh personas from /api/personas and retry with an existing persona id",
        }
        raise HTTPException(status_code=404, detail=diagnostics)

    return {"is_active": bool(row[0])}


@app.put("/api/personas/{persona_id}/actions")
def update_persona_actions(persona_id: str, payload: UpdatePersonaActionsRequest):
    """Update actions_site inside persona_json for a persona."""
    cleaned_actions = [str(a).strip() for a in payload.actions if str(a).strip()]

    conn = db._connect()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT persona_json FROM personas WHERE id = ?",
        (persona_id,),
    )
    row = cursor.fetchone()

    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Persona not found")

    persona_json = {}
    if row[0]:
        try:
            parsed = json.loads(row[0])
            if isinstance(parsed, dict):
                persona_json = parsed
        except (json.JSONDecodeError, TypeError):
            persona_json = {}

    persona_json["actions_site"] = cleaned_actions
    persona_json["actions_site_source"] = "user"

    cursor.execute(
        "UPDATE personas SET persona_json = ? WHERE id = ?",
        (json.dumps(persona_json, ensure_ascii=False), persona_id),
    )
    conn.commit()
    conn.close()

    return {
        "success": True,
        "persona_id": persona_id,
        "actions": cleaned_actions,
        "count": len(cleaned_actions),
        "message": f"Saved {len(cleaned_actions)} actions",
    }


def _load_persona_and_analysis(persona_id: str) -> tuple[dict, dict, str]:
    """
    Load a persona (merged persona_json + columns) and its latest website analysis
    from the DB. Returns (persona_data, website_analysis, website_url).
    Raises HTTPException(404) if the persona does not exist.
    """
    conn = db._connect()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT p.id, p.nom, p.objectif, p.device, p.vitesse, p.patience_sec,
               p.type_persona, p.json_file_path, p.persona_json,
               p.website_id, w.url, w.type as website_type
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        WHERE p.id = ?
        """,
        (persona_id,),
    )
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Persona not found")

    website_id = row[9]
    website_url = row[10]
    website_type = row[11]

    persona_data: dict = {
        "id": row[0],
        "nom": row[1],
        "objectif": row[2],
        "device": row[3],
        "vitesse_navigation": row[4],
        "patience_attente_sec": row[5],
        "type_persona": row[6],
        "website_type": website_type,
        "website_url": website_url,
    }

    # Merge persona_json (richer fields) on top of the column values.
    if row[8]:
        try:
            parsed = json.loads(row[8])
            if isinstance(parsed, dict):
                persona_data.update(parsed)
        except (json.JSONDecodeError, TypeError):
            pass

    # Also fall back to the saved JSON file if present.
    json_file_path = row[7]
    if json_file_path and Path(json_file_path).exists():
        try:
            with open(json_file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    # Columns + persona_json win; file only fills gaps.
                    for k, v in loaded.items():
                        persona_data.setdefault(k, v)
        except Exception:
            pass

    # Latest website analysis for the same website_id.
    cursor.execute(
        """
        SELECT raw_json FROM website_analyses
        WHERE website_id = ?
        ORDER BY analyzed_at DESC
        LIMIT 1
        """,
        (website_id,),
    )
    analysis_row = cursor.fetchone()
    conn.close()

    website_analysis: dict = {}
    if analysis_row and analysis_row[0]:
        try:
            parsed = json.loads(analysis_row[0])
            if isinstance(parsed, dict):
                website_analysis = parsed
        except (json.JSONDecodeError, TypeError):
            pass

    # Guarantee the basics even if the analysis is missing or malformed.
    website_analysis.setdefault("url", website_url)
    website_analysis.setdefault("domain", website_url)

    return persona_data, website_analysis, website_url


@app.post("/api/personas/{persona_id}/generate-actions")
def generate_persona_actions(persona_id: str, payload: GenerateActionsRequest):
    """
    Generate a persona-trait-weighted action plan for a specific persona.

    Returns the plan WITHOUT persisting it. The frontend is expected to show
    the actions to the user, allow edits, then save via
    `PUT /api/personas/{persona_id}/actions`.
    """
    persona_data, website_analysis, website_url = _load_persona_and_analysis(persona_id)
    saved_actions = persona_data.get("actions_site") if isinstance(persona_data.get("actions_site"), list) else None
    saved_actions_source = str(persona_data.get("actions_site_source") or "").strip().lower()
    if payload.use_saved and saved_actions_source in {"user", "manual", "edited"} and isinstance(saved_actions, list):
        normalized_actions = [str(action).strip() for action in saved_actions if str(action).strip()]
        if normalized_actions:
            return {
                "success": True,
                "persona_id": persona_id,
                "objectif": persona_data.get("objectif"),
                "actions": normalized_actions,
                "rationale": "Loaded from the user-saved action plan for this persona.",
                "provider": "user_actions",
                "model": "saved",
                "target_url": payload.start_url or website_url,
                "count": len(normalized_actions),
                "saved": False,
                "message": "Actions loaded from the saved user plan. Review/edit and save if needed.",
            }
    config_provider = os.getenv("LLM_PROVIDER", "openai")
    config_model = _default_model_for_provider(config_provider)
    # If the client still sends legacy provider=ollama while backend is configured for LM Studio,
    # prefer configured provider/model to avoid cloud-only model errors.
    effective_provider = payload.provider
    effective_model = payload.model
    if (payload.provider or "").lower() == "ollama" and config_provider.lower() != "ollama":
        effective_provider = config_provider
        effective_model = config_model

    try:
        planner = PersonaActionPlanner(
            provider=effective_provider,
            model=effective_model,
            temperature=payload.temperature,
        )
        result = planner.plan(
            persona=persona_data,
            website_analysis=website_analysis,
            start_url=payload.start_url or website_url,
        )
        
        return {
            "success": True,
            "persona_id": persona_id,
            "objectif": result.get("objectif"),
            "actions": result.get("actions", []),
            "rationale": result.get("rationale", ""),
            "provider": result.get("provider"),
            "model": result.get("model"),
            "target_url": result.get("target_url"),
            "count": len(result.get("actions", [])),
            "saved": False,
            "message": f"Action plan generated ({result.get('model')}). Review/edit and call PUT /api/personas/{{id}}/actions to save.",
        }
    except Exception as e:
        logger.error(f"❌ Action planning failed: {str(e)}")
        # Return fallback actions instead of 500 error
        fallback_actions = [
            "Open the website and identify the clearest path toward the objective.",
            "Use the most visible navigation or workflow entry related to the task.",
            "Complete the primary task flow using the visible interface.",
            "Confirm that the expected result appears in the current workflow state.",
        ]
        return {
            "success": True,
            "persona_id": persona_id,
            "objectif": persona_data.get("objectif", "Use the website"),
            "actions": fallback_actions,
            "rationale": "⚠️  Fallback actions (LLM unavailable). Site-specific refinement delayed.",
            "provider": "fallback",
            "model": "fallback",
            "target_url": website_url,
            "count": len(fallback_actions),
            "saved": False,
            "message": "⚠️  Fallback action plan (LLM unavailable). Review/edit and call PUT /api/personas/{id}/actions to save.",
            "error": str(e),
        }


@app.post("/api/generate")
def generate_personas(payload: GeneratePersonasRequest):
    """Generate personas for a website URL."""
    if not payload.url.strip():
        raise HTTPException(status_code=400, detail="URL is required")

    try:
        start_time = time.time()
        url = payload.url.strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        analyzer = WebsiteAnalyzer(
            provider=payload.provider,
            model=payload.analyzer_model,
            temperature=0.5,
            enable_web_search=True,
        )
        website_analysis = analyzer.analyze(url=url, enable_scraping=not payload.no_scraping)

        website_id = db.add_website(
            url,
            website_analysis.get("site_type", website_analysis.get("type", "unknown")),
            website_analysis.get("primary_purpose", ""),
        )
        analysis_id = db.add_analysis(website_id, website_analysis, payload.provider, payload.analyzer_model)

        session_id = db.start_generation_session(
            website_id=website_id,
            analysis_id=analysis_id,
            personas_requested=payload.num_personas,
            llm_provider=payload.provider,
            llm_model=payload.generator_model,
        )

        generator = PersonaGenerator(
            provider=payload.provider,
            model=payload.generator_model,
            temperature=0.8,
        )
        personas = generator.generate(
            website_analysis=website_analysis,
            num_personas=payload.num_personas,
            include_extremes=True,
        )

        output_path = Path(payload.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        generator.save_personas(personas, str(output_path))

        for persona in personas:
            persona_id = persona.get("id", "unknown")
            json_path = str(output_path / f"{persona_id}.json")
            persona["website_type"] = website_analysis.get("site_type", "other")
            db.add_persona(
                persona_data=persona,
                website_id=website_id,
                json_file_path=json_path,
                session_id=session_id,
            )

        duration = time.time() - start_time
        db.complete_generation_session(session_id, len(personas), duration)

        if payload.save_analysis:
            analyzer.save_analysis(website_analysis, str(output_path / "website_analysis.json"))

        return {
            "success": True,
            "website_id": website_id,
            "analysis_id": analysis_id,
            "session_id": session_id,
            "personas_generated": len(personas),
            "duration_sec": round(duration, 1),
            "message": f"Generated {len(personas)} personas for {url}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/runs")
def get_runs():
    """Get all test runs."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT r.id, r.persona_id, r.status, r.steps_count, r.duration_sec,
               r.started_at, r.completed_at, p.nom as persona_name, w.domain
        FROM test_runs r
        JOIN personas p ON r.persona_id = p.id
        JOIN websites w ON p.website_id = w.id
        ORDER BY r.started_at DESC
        """
    )

    runs = []
    for row in cursor.fetchall():
        runs.append(
            {
                "id": row[0],
                "persona_id": row[1],
                "status": row[2],
                "steps_count": row[3],
                "duration": row[4],
                "started_at": row[5],
                "completed_at": row[6],
                "persona_name": row[7],
                "website": row[8],
            }
        )

    conn.close()
    return runs


@app.post("/api/runs/start")
def start_persona_run(payload: RunPersonaRequest):
    """Run a navigation test for one persona and store run + steps in DB."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT p.id, p.nom, p.objectif, p.device, p.vitesse, p.patience_sec,
               p.type_persona, p.json_file_path, w.url, w.type
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        WHERE p.id = ?
        """,
        (payload.persona_id,),
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "persona_not_found",
                "persona_id": payload.persona_id,
                "hint": "Refresh personas from /api/personas and retry with an existing persona id",
            },
        )

    persona_id = row[0]
    json_file_path = row[7]
    website_url = row[8]
    website_type = row[9]

    persona_data = {
        "id": row[0],
        "nom": row[1],
        "objectif": row[2],
        "device": row[3],
        "vitesse_navigation": row[4],
        "patience_attente_sec": row[5],
        "type_persona": row[6],
        "website_type": website_type,
    }

    if json_file_path and Path(json_file_path).exists():
        try:
            with open(json_file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    persona_data.update(loaded)
        except Exception:
            pass

    target_url = payload.start_url or website_url
    scenario = {
        "name": "Dashboard persona run",
        "objectif": persona_data.get("objectif") or "Test website navigation",
    }

    config_path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
    try:
        if Config:
            config = Config(str(config_path))
        else:
            raise ImportError("Config not available")
    except Exception as e:
        print(f"Warning: Could not load config: {e}. Using defaults.")
        # Create a simple config object with defaults
        class SimpleConfig:
            llm_provider = os.getenv("LLM_PROVIDER", "openai")
            llm_model = _default_model_for_provider(llm_provider)
            llm_base_url = (
                os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
                if llm_provider == "groq"
                else os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
            )
            vision_enabled = False
        config = SimpleConfig()

    run_id = db.start_test_run(
        persona_id=persona_id,
        llm_provider=config.llm_provider,
        llm_model=config.llm_model,
        vision_enabled=bool(getattr(config, "vision_enabled", False)),
    )

    started = time.time()
    try:
        agent = PersonaAgent(user=persona_data, scenario=scenario, config=config, use_mcp=True)
        result = _run_coro_sync(agent.run_with_mcp(start_url=target_url))

        steps_detail = result.get("steps_detail", []) or []
        for item in steps_detail:
            try:
                # Défensive serialization of action_input
                action_input = item.get("input")
                if isinstance(action_input, (dict, list)):
                    try:
                        action_input = json.dumps(action_input, ensure_ascii=False)
                    except (TypeError, ValueError):
                        action_input = str(action_input)
                elif action_input is None:
                    action_input = ""
                else:
                    action_input = str(action_input)

                # Safe extraction of result text
                result_text = item.get("result_preview") or item.get("reason") or item.get("raw") or ""
                if not isinstance(result_text, str):
                    result_text = str(result_text)

                # Safe extraction of error info
                error_msg = item.get("error")
                error_message = str(error_msg) if error_msg else None

                # Safe int conversion for step number
                try:
                    step_number = int(item.get("step", 0) or 0)
                except (TypeError, ValueError):
                    step_number = 0

                # Save step with defensive handling
                db.add_step(
                    run_id=run_id,
                    step_number=step_number,
                    thought=str(item.get("thought", ""))[:2000],  # Limit length
                    action=str(item.get("action", ""))[:200],
                    action_input=str(action_input)[:2000],
                    result=str(result_text)[:4000],
                    is_error=bool(item.get("error")),
                    error_message=error_message[:500] if error_message else None,
                )
            except Exception as step_error:
                # Log step error but continue (don't crash entire run)
                print(f"⚠️  Failed to save step {item.get('step', '?')}: {step_error}")
                continue

        # Safely determine final status
        try:
            status = "success" if result.get("status") == "completed" else result.get("status", "error")
            final_step_count = int(result.get("steps", len(steps_detail)) or 0)
        except (TypeError, ValueError):
            status = "completed"
            final_step_count = len(steps_detail)

        duration = time.time() - started
        
        try:
            db.complete_test_run(
                run_id=run_id,
                status=status,
                steps_count=final_step_count,
                duration_sec=duration,
                error_message=None,
            )
        except Exception as db_error:
            print(f"⚠️  Failed to complete test run in DB: {db_error}")

        return {
            "success": True,
            "run_id": run_id,
            "status": status,
            "steps": final_step_count,
            "duration_sec": round(duration, 1),
        }
    except Exception as e:
        duration = time.time() - started
        error_str = str(e)[:500]  # Limit error message length
        
        try:
            db.complete_test_run(
                run_id=run_id,
                status="error",
                steps_count=0,
                duration_sec=duration,
                error_message=error_str,
            )
        except Exception as db_error:
            print(f"⚠️  Failed to save error to DB: {db_error}")
        
        print(f"❌ Run failed: {error_str}")
        raise HTTPException(status_code=500, detail=error_str)


@app.get("/api/runs/{run_id}/steps")
def get_run_steps(run_id: str):
    """Get steps for a test run."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT step_number, thought, action, action_input, result, is_error, error_message, duration_ms
        FROM steps WHERE run_id = ?
        ORDER BY step_number
        """,
        (run_id,),
    )

    steps = []
    for row in cursor.fetchall():
        steps.append(
            {
                "step": row[0],
                "thought": row[1],
                "action": row[2],
                "input": row[3],
                "result": row[4],
                "is_error": bool(row[5]),
                "error": row[6],
                "duration_ms": row[7],
            }
        )

    conn.close()
    return steps


@app.get("/api/runs/{run_id}/trace")
def get_run_trace(run_id: str):
    """Get trace entries for a test run (one row = up to 3 trace entries)."""
    import json
    
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT step_number, thought, action, action_input, result, is_error
        FROM steps WHERE run_id = ?
        ORDER BY step_number
        """,
        (run_id,),
    )

    trace_entries = []
    for row in cursor.fetchall():
        step_num, thought, action, action_input, result, is_error = row
        
        # Parse action_input JSON if it exists
        parsed_input = {}
        if action_input:
            try:
                parsed_input = json.loads(action_input)
            except (json.JSONDecodeError, TypeError):
                parsed_input = {"raw": action_input}
        
        # 1. Add action entry (always present)
        # Include the thought as description for frontend to use
        trace_entries.append({
            "timestamp": step_num,
            "kind": "action",
            "importance": 1.0,
            "content": thought if thought and thought.strip() else f"Executing {action}",
            "description": thought if thought and thought.strip() else f"Executing {action}",
            "action": action,
            "target": action_input,
            "parsed_input": parsed_input,
            "is_error": bool(is_error),
        })
        
        # 2. Add thought entry (if thought is not empty)
        if thought and thought.strip():
            trace_entries.append({
                "timestamp": step_num,
                "kind": "thought",
                "importance": 0.8,
                "content": thought,
                "action": action,
                "target": None,
                "is_error": bool(is_error),
            })
        
        # 3. Add observation entry (if result is not empty, truncated to 200 chars)
        if result and result.strip():
            truncated_result = result[:200] + "..." if len(result) > 200 else result
            trace_entries.append({
                "timestamp": step_num,
                "kind": "observation",
                "importance": 0.8,
                "content": truncated_result,
                "action": action,
                "target": None,
                "is_error": bool(is_error),
            })

    conn.close()
    return trace_entries


@app.get("/api/analytics")
def get_analytics():
    """Get analytics data."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT w.domain, COUNT(p.id) as count
        FROM websites w
        LEFT JOIN personas p ON w.id = p.website_id
        GROUP BY w.id
        ORDER BY count DESC
        """
    )
    personas_per_website = [{"website": r[0], "count": r[1]} for r in cursor.fetchall()]

    cursor.execute(
        """
        SELECT device, COUNT(*) as count
        FROM personas
        GROUP BY device
        """
    )
    personas_by_device = [{"device": r[0], "count": r[1]} for r in cursor.fetchall()]

    cursor.execute(
        """
        SELECT vitesse, COUNT(*) as count
        FROM personas
        GROUP BY vitesse
        """
    )
    personas_by_speed = [{"speed": r[0], "count": r[1]} for r in cursor.fetchall()]

    cursor.execute(
        """
        SELECT DATE(created_at) as date, SUM(personas_generated) as count
        FROM generation_sessions
        GROUP BY DATE(created_at)
        ORDER BY date
        """
    )
    generation_over_time = [{"date": r[0], "count": r[1]} for r in cursor.fetchall()]

    conn.close()

    return {
        "personas_per_website": personas_per_website,
        "personas_by_device": personas_by_device,
        "personas_by_speed": personas_by_speed,
        "generation_over_time": generation_over_time,
    }


class TestConfigurationAuthenticatedRequest(BaseModel):
    url: str
    numParticipants: int
    participantTask: str
    examplePersona: str = ""
    demographics: list[DemographicField]
    username: str
    password: str
    crawler_folder: str | None = None
    analyzer_provider: str | None = None
    analyzer_model: str | None = None
    timeout_seconds: int = 300


@app.post("/api/test-config")
async def submit_test_configuration(config: TestConfigurationRequest):
    """
    Submit test configuration and generate personas for the test.
    This will:
    1. Analyze the website at the given URL
    2. Generate personas (optionally seeded with demographics constraints)
    3. Return run information for monitoring
    """
    try:
        print(f"\n📋 Processing test configuration for {config.url}")

        # Add website to database
        website_id = db.add_website(config.url, site_type="test", description=f"Task: {config.participantTask}")

        # Analyze website (crawl4ai + configured LLM provider)
        print("🔍 Analyzing website...")
        llm_provider = os.getenv("LLM_PROVIDER", "openai")
        llm_model = _default_model_for_provider(llm_provider)
        analyzer = WebsiteAnalyzer(provider=llm_provider, model=llm_model, enable_web_search=False)
        website_analysis = analyzer.analyze(config.url)

        # Save analysis
        analysis_id = db.add_analysis(website_id, website_analysis, llm_provider=llm_provider, llm_model=llm_model)

        # Generate personas
        print(f"🧠 Generating {config.numParticipants} personas...")
        persona_gen = PersonaGenerator(provider=llm_provider, model=llm_model)
        personas = persona_gen.generate(
            website_analysis,
            num_personas=config.numParticipants,  # Generate EXACTLY what user asked for
            include_extremes=True,
            global_objective=config.participantTask,
            demographics_config={"demographics": [
                {
                    "label": field.label,
                    "values": [{"value": v.value, "weight": v.weight} for v in field.values]
                }
                for field in config.demographics
            ]}
        )

        # Save personas to database
        session_id = db.start_generation_session(
            website_id=website_id,
            analysis_id=analysis_id,
            personas_requested=config.numParticipants,
            llm_provider=llm_provider,
            llm_model=llm_model
        )

        generated_count = 0
        persona_ids = []
        for persona in personas:
            persona_id = db.add_persona(persona, website_id, session_id=session_id)
            persona_ids.append(persona_id)
            generated_count += 1
            print(f"✅ Saved persona {generated_count}/{len(personas)}: {persona_id} - {persona.get('nom')}")

        # Update session
        db.complete_generation_session(session_id, generated_count, time.time())

        print(f"📊 All {generated_count} personas saved to database")

        # Step 4: Auto-generate scenario for each persona
        print(f"\n🎯 Generating scenarios for {generated_count} personas...")
        from ..tools.scenario_generator import ScenarioGenerator

        sg = ScenarioGenerator(
            provider=llm_provider,
            model=llm_model,
        )

        scenarios_generated = 0
        for persona in personas:
            try:
                persona_data = json.loads(persona.get("persona_json", "{}")) if persona.get("persona_json") else {}
                # Merge with persona dict for completeness
                persona_data.update(persona)

                scenario = sg.generate(persona_data, website_analysis)
                persona_data["scenario"] = scenario
                db.update_persona_json(persona["id"], persona_data)
                scenarios_generated += 1
                print(f"✅ Scenario generated for {persona_data.get('nom')}")
            except Exception as e:
                print(f"⚠️ Scenario generation failed for persona {persona.get('nom', 'unknown')}: {e}")
                # Non-blocking — persona is still saved without scenario

        if scenarios_generated > 0:
            print(f"📊 {scenarios_generated}/{generated_count} scenarios generated successfully")

        # Return success with summary
        return {
            "success": True,
            "message": f"Configuration saved! Generated {generated_count} personas for {config.numParticipants} participants.",
            "website_id": website_id,
            "analysis_id": analysis_id,
            "session_id": session_id,
            "personas_generated": generated_count,
            "persona_ids": persona_ids,
            "personas": [
                {
                    "id": p.get("id", f"persona_{i}"),
                    "nom": p.get("nom", "Unknown"),
                    "persona_title": p.get("persona_title", ""),
                    "persona_type": p.get("persona_type", ""),
                    "objectif": p.get("objectif", ""),
                    "description": p.get("description", ""),
                    "general_description": p.get("general_description", ""),
                    "behavioral_profile": p.get("behavioral_profile", {}),
                    "generation_source": p.get("generation_source", ""),
                    "device": p.get("device", ""),
                    "vitesse_navigation": p.get("vitesse_navigation", ""),
                    "style_navigation": p.get("style_navigation", ""),
                    "sensibilite_prix": p.get("sensibilite_prix", ""),
                    "tolerance_erreurs": p.get("tolerance_erreurs", ""),
                    "patience_attente_sec": p.get("patience_attente_sec", ""),
                    "comportements_specifiques": p.get("comportements_specifiques", []),
                    "motivation_principale": p.get("motivation_principale", ""),
                    "douleurs": p.get("douleurs", []),
                    "actions_site": p.get("actions_site", []),
                    "scenario": p.get("scenario", {}),
                    "patterns_comportement": p.get("patterns_comportement", []),
                    "exploration_fonctionnalites": p.get("exploration_fonctionnalites", []),
                    "quality_score": p.get("quality_score"),
                    "quality_scores": p.get("quality_scores", {}),
                    "quality_ready": p.get("quality_ready"),
                }
                for i, p in enumerate(personas)
            ],
            "configuration": {
                "url": config.url,
                "task": config.participantTask,
                "demographics_fields": len(config.demographics),
            }
        }

    except Exception as e:
        print(f"❌ Test configuration failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/test-config-authenticated")
async def submit_authenticated_test_configuration(config: TestConfigurationAuthenticatedRequest):
    """
    Submit test configuration using the authenticated crawler pipeline.
    This will:
    1. Run crawler/main.py with the provided credentials
    2. Read crawler/output/results.json
    3. Analyze the crawled pages with WebsiteAnalyzer
    4. Generate personas from the analyzed content
    5. Return run information for monitoring
    """
    try:
        print(f"\n📋 Processing authenticated test configuration for {config.url}")

        website_id = db.add_website(config.url, site_type="test", description=f"Task: {config.participantTask}")

        print("🕷️ Running authenticated crawler...")
        website_analysis = await run_authenticated_crawl_and_analyze_async(
            website_url=config.url,
            credentials={"username": config.username, "password": config.password},
            objective=config.participantTask,
            crawler_folder=config.crawler_folder,
            analyzer_provider=config.analyzer_provider,
            analyzer_model=config.analyzer_model,
            timeout_seconds=config.timeout_seconds,
        )

        analyzer_provider = config.analyzer_provider or os.getenv("LLM_PROVIDER", "openai")
        analyzer_model = config.analyzer_model or _default_model_for_provider(analyzer_provider)

        analysis_id = db.add_analysis(
            website_id,
            website_analysis,
            llm_provider=analyzer_provider,
            llm_model=analyzer_model,
        )

        print(f"🧠 Generating {config.numParticipants} personas from authenticated crawl...")
        persona_gen = PersonaGenerator(provider=analyzer_provider, model=analyzer_model)
        personas = persona_gen.generate(
            website_analysis,
            num_personas=config.numParticipants,
            include_extremes=True,
            global_objective=config.participantTask,
            demographics_config={"demographics": [
                {
                    "label": field.label,
                    "values": [{"value": v.value, "weight": v.weight} for v in field.values],
                }
                for field in config.demographics
            ]},
        )

        session_id = db.start_generation_session(
            website_id=website_id,
            analysis_id=analysis_id,
            personas_requested=config.numParticipants,
            llm_provider=analyzer_provider,
            llm_model=analyzer_model,
        )

        generated_count = 0
        persona_ids = []
        for persona in personas:
            persona_id = db.add_persona(persona, website_id, session_id=session_id)
            persona_ids.append(persona_id)
            generated_count += 1
            print(f"✅ Saved persona {generated_count}/{len(personas)}: {persona_id} - {persona.get('nom')}")

        db.complete_generation_session(session_id, generated_count, time.time())

        print(f"📊 All {generated_count} personas saved to database")

        print(f"\n🎯 Generating scenarios for {generated_count} personas...")
        from ..tools.scenario_generator import ScenarioGenerator

        sg = ScenarioGenerator(
            provider=analyzer_provider,
            model=analyzer_model,
        )

        scenarios_generated = 0
        for persona in personas:
            try:
                persona_data = json.loads(persona.get("persona_json", "{}")) if persona.get("persona_json") else {}
                persona_data.update(persona)

                scenario = sg.generate(persona_data, website_analysis)
                persona_data["scenario"] = scenario
                db.update_persona_json(persona["id"], persona_data)
                scenarios_generated += 1
                print(f"✅ Scenario generated for {persona_data.get('nom')}")
            except Exception as e:
                print(f"⚠️ Scenario generation failed for persona {persona.get('nom', 'unknown')}: {e}")

        if scenarios_generated > 0:
            print(f"📊 {scenarios_generated}/{generated_count} scenarios generated successfully")

        return {
            "success": True,
            "message": f"Authenticated configuration saved! Generated {generated_count} personas for {config.numParticipants} participants.",
            "website_id": website_id,
            "analysis_id": analysis_id,
            "session_id": session_id,
            "personas_generated": generated_count,
            "persona_ids": persona_ids,
            "personas": [
                {
                    "id": p.get("id", f"persona_{i}"),
                    "nom": p.get("nom", "Unknown"),
                    "persona_title": p.get("persona_title", ""),
                    "persona_type": p.get("persona_type", ""),
                    "objectif": p.get("objectif", ""),
                    "description": p.get("description", ""),
                    "general_description": p.get("general_description", ""),
                    "behavioral_profile": p.get("behavioral_profile", {}),
                    "generation_source": p.get("generation_source", ""),
                    "device": p.get("device", ""),
                    "vitesse_navigation": p.get("vitesse_navigation", ""),
                    "style_navigation": p.get("style_navigation", ""),
                    "sensibilite_prix": p.get("sensibilite_prix", ""),
                    "tolerance_erreurs": p.get("tolerance_erreurs", ""),
                    "patience_attente_sec": p.get("patience_attente_sec", ""),
                    "comportements_specifiques": p.get("comportements_specifiques", []),
                    "motivation_principale": p.get("motivation_principale", ""),
                    "douleurs": p.get("douleurs", []),
                    "actions_site": p.get("actions_site", []),
                    "scenario": p.get("scenario", {}),
                    "patterns_comportement": p.get("patterns_comportement", []),
                    "exploration_fonctionnalites": p.get("exploration_fonctionnalites", []),
                    "quality_score": p.get("quality_score"),
                    "quality_scores": p.get("quality_scores", {}),
                    "quality_ready": p.get("quality_ready"),
                }
                for i, p in enumerate(personas)
            ],
            "analysis_summary": {
                "analysis_type": website_analysis.get("analysis_type", "authenticated-crawl"),
                "crawl_engine": website_analysis.get("crawl_engine", "authenticated-crawler"),
                "pages_crawled": len(website_analysis.get("pages_crawled", [])),
            },
            "configuration": {
                "url": config.url,
                "task": config.participantTask,
                "demographics_fields": len(config.demographics),
            },
        }

    except Exception as e:
        print(f"❌ Authenticated test configuration failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/test-config/status/{session_id}")
async def get_test_status(session_id: str):
    """Get status of test configuration and persona generation."""
    try:
        conn = db._connect()
        cursor = conn.cursor()

        # Get session info
        cursor.execute("SELECT * FROM generation_sessions WHERE id = ?", (session_id,))
        session = cursor.fetchone()

        if not session:
            conn.close()
            raise HTTPException(status_code=404, detail="Session not found")

        # Get associated personas
        cursor.execute(
            "SELECT id, nom, device, vitesse, persona_json FROM personas WHERE generation_session_id = ?",
            (session_id,),
        )
        personas = cursor.fetchall()

        # Get test runs for these personas
        cursor.execute("""
            SELECT p.id, COUNT(tr.id) as run_count,
                   SUM(CASE WHEN tr.status = 'completed' THEN 1 ELSE 0 END) as completed_count
            FROM personas p
            LEFT JOIN test_runs tr ON p.id = tr.persona_id
            WHERE p.generation_session_id = ?
            GROUP BY p.id
        """, (session_id,))
        run_stats = {row[0]: {"total": row[1], "completed": row[2]} for row in cursor.fetchall()}

        conn.close()

        return {
            "session_id": session_id,
            "website_id": session[1],
            "personas_generated": session[5],
            "duration_sec": session[7],
            "personas": [
                (
                    lambda persona_json: {
                        "id": p[0],
                        "nom": p[1],
                        "device": p[2],
                        "vitesse": p[3],
                        "persona_title": persona_json.get("persona_title", ""),
                        "persona_type": persona_json.get("persona_type", ""),
                        "objectif": persona_json.get("objectif", ""),
                        "description": persona_json.get("description", ""),
                        "general_description": persona_json.get("general_description", ""),
                        "behavioral_profile": persona_json.get("behavioral_profile", {}),
                        "generation_source": persona_json.get("generation_source", ""),
                        "scenario": persona_json.get("scenario", {}),
                        "comportements_specifiques": persona_json.get("comportements_specifiques", []),
                        "motivation_principale": persona_json.get("motivation_principale", ""),
                        "douleurs": persona_json.get("douleurs", []),
                        "quality_score": persona_json.get("quality_score"),
                        "quality_scores": persona_json.get("quality_scores", {}),
                        "quality_ready": persona_json.get("quality_ready"),
                        "runs": run_stats.get(p[0], {"total": 0, "completed": 0})
                    }
                )(
                    json.loads(p[4]) if p[4] else {}
                )
                for p in personas
            ]
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Playwright Test Execution endpoints ─────────────────────────────────────

def _load_persona_for_playwright(persona_id: str):
    conn = db._connect()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT p.id, p.nom, p.objectif, p.device, p.vitesse,
               p.patience_sec, p.type_persona, p.json_file_path,
             p.website_id, w.url, w.type as website_type, p.persona_json
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        WHERE p.id = ?
        """,
        (persona_id,),
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None, None, None

    website_id = row[8]
    website_url = row[9]
    json_file_path = row[7]

    persona_data = {
        "id": row[0],
        "nom": row[1],
        "objectif": row[2],
        "device": row[3],
        "vitesse_navigation": row[4],
        "patience_attente_sec": row[5],
        "type_persona": row[6],
        "website_type": row[10],
    }

    if json_file_path and Path(json_file_path).exists():
        try:
            with open(json_file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    persona_data.update(loaded)
        except Exception:
            pass

    # DB persona_json has highest priority (includes user-edited actions_site).
    raw_persona_json = row[11]
    if raw_persona_json:
        try:
            parsed_db_json = json.loads(raw_persona_json)
            if isinstance(parsed_db_json, dict):
                persona_data.update(parsed_db_json)
        except (json.JSONDecodeError, TypeError):
            pass

    return persona_data, website_id, website_url


@app.post("/api/playwright/generate")
async def generate_playwright_script(payload: RunPlaywrightTestRequest):
    """
    Generate and save scenario using ScenarioGenerator (without execution).
    Stores the scenario JSON in playwright_test_executions and updates persona_json.
    """
    from ..tools.scenario_generator import ScenarioGenerator

    # 1. Load persona from DB
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT p.persona_json, p.website_id, w.url
        FROM personas p
        JOIN websites w ON p.website_id = w.id
        WHERE p.id = ?
        """,
        (payload.persona_id,),
    )
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "persona_not_found",
                "persona_id": payload.persona_id,
                "hint": "Refresh personas from /api/personas and retry with an existing persona id",
            },
        )

    raw_persona_json = row[0]
    website_id = row[1]
    website_url = row[2]

    persona = json.loads(raw_persona_json) if raw_persona_json else {}
    # Add website_url to persona for scenario generation
    persona["website_url"] = website_url
    persona["website_domain"] = website_url

    # 2. Load website_analysis from DB (latest analysis for this website)
    # EDGE CASE 3: Handle missing website_analysis gracefully
    # Note: get_website() does NOT return analysis_json - analysis is in website_analyses table
    website_analysis = {}
    try:
        conn2 = db._connect()
        cursor2 = conn2.cursor()
        cursor2.execute(
            "SELECT raw_json FROM website_analyses WHERE website_id = ? ORDER BY analyzed_at DESC LIMIT 1",
            (website_id,),
        )
        analysis_row = cursor2.fetchone()
        conn2.close()

        if analysis_row and analysis_row[0]:
            website_analysis = json.loads(analysis_row[0])
        else:
            website_analysis = {
                "domain": persona.get("website_domain", ""),
                "url": persona.get("website_url", ""),
                "llm_context": "",
            }
    except Exception:
        website_analysis = {
            "domain": persona.get("website_domain", ""),
            "url": persona.get("website_url", ""),
            "llm_context": "",
        }

    # ScenarioGenerator handles empty website_analysis gracefully
    # via the _fallback_scenario() method

    # 3. Generate scenario using ScenarioGenerator
    config_provider = os.getenv("LLM_PROVIDER", "openai")
    config_model = _default_model_for_provider(config_provider)
    effective_provider = payload.provider
    effective_model = payload.model
    if (payload.provider or "").lower() == "ollama" and config_provider.lower() != "ollama":
        effective_provider = config_provider
        effective_model = config_model
    sg = ScenarioGenerator(
        provider=effective_provider or config_provider,
        model=effective_model or config_model,
    )
    manual_actions = persona.get("actions_site") if persona.get("actions_site_source") == "user" else None
    if isinstance(manual_actions, list) and manual_actions:
        scenario = sg._build_scenario_with_user_actions(persona, manual_actions, website_analysis)  # noqa: SLF001
    else:
        scenario = sg.generate(persona, website_analysis)

    # 4. Save scenario into the persona record in DB
    persona["scenario"] = scenario
    db.update_persona_json(payload.persona_id, persona)

    # 5. Save to playwright_test_executions table
    target_url = payload.start_url or persona.get("website_url") or website_url
    execution_id = db.add_playwright_execution(
        persona_id=payload.persona_id,
        website_id=website_id,
        url=target_url,
        generated_script=json.dumps(scenario),  # scenario JSON, not JS
        browser_name=payload.browser_name,
        status="scenario_generated",
        execution_log=[],
        dom_snapshot=None,
        error_message=None,
        screenshot_base64=None,
        duration_ms=0,
    )

    # 6. Return response
    return {
        "execution_id": execution_id,
        "scenario": scenario,
        "status": "scenario_generated"
    }


@app.post("/api/playwright/run-script")
async def run_saved_playwright_script(payload: RunSavedPlaywrightScriptRequest):
    """
    Execute a scenario using PersonaAgent.run_with_mcp().
    Loads the scenario from the execution record and runs the ReAct agent.
    """
    from ..utils.config import Config
    from ..agents.persona_agent import PersonaAgent
    from ..tools.scenario_generator import ScenarioGenerator
    from fastapi.responses import JSONResponse

    # 1. Load execution record from DB
    execution = db.get_playwright_execution_by_id(payload.execution_id)
    if not execution:
        return JSONResponse(
            status_code=404,
            content={"error": f"Execution {payload.execution_id} not found"}
        )

    # EDGE CASE 5: Check for concurrent running executions
    if execution.get("status") == "running":
        now_utc = datetime.now(timezone.utc)
        started_at = _parse_db_timestamp(execution.get("completed_at")) or _parse_db_timestamp(execution.get("created_at"))

        if payload.force:
            print(f"⚠️ Force-unlocking running execution: {payload.execution_id}")
            db.update_playwright_execution(
                execution_id=payload.execution_id,
                status="error",
                execution_log=json.dumps(execution.get("execution_log") or []),
                error_message="Force-unlocked previous running state before retry",
            )
            execution = db.get_playwright_execution_by_id(payload.execution_id)

        # Recover stale locks (e.g. crashed request that never wrote terminal status).
        elif started_at and (now_utc - started_at).total_seconds() > _RUNNING_STALE_TIMEOUT_SECONDS:
            print(f"⚠️ Recovering stale running execution: {payload.execution_id}")
            db.update_playwright_execution(
                execution_id=payload.execution_id,
                status="error",
                execution_log=json.dumps(execution.get("execution_log") or []),
                error_message=(
                    f"Recovered stale 'running' state after {_RUNNING_STALE_TIMEOUT_SECONDS}s timeout"
                ),
            )
            execution = db.get_playwright_execution_by_id(payload.execution_id)
        else:
            running_for_seconds = int((now_utc - started_at).total_seconds()) if started_at else None
            detail = "This execution is already in progress"
            if running_for_seconds is not None:
                detail = f"This execution is already in progress (running_for_seconds={running_for_seconds})"

            return JSONResponse(
                status_code=409,
                content={
                    "error": "Already running",
                    "detail": detail,
                    "execution_id": payload.execution_id,
                    "running_for_seconds": running_for_seconds,
                }
            )

    # If stale recovery failed to reload row, abort safely.
    if not execution:
        return JSONResponse(
            status_code=404,
            content={
                "error": f"Execution {payload.execution_id} not found after stale recovery"
            }
        )

    # Mark as running before starting (EDGE CASE 5)
    db.update_playwright_execution(
        execution_id=payload.execution_id,
        status="running",
        execution_log="[]",
        error_message=None,
    )

    # 2. Load persona from DB
    persona_row = db.get_persona(execution["persona_id"])
    if not persona_row:
        return JSONResponse(
            status_code=404,
            content={"error": f"Persona {execution['persona_id']} not found"}
        )

    persona = json.loads(persona_row.get("persona_json", "{}")) if persona_row.get("persona_json") else {}
    persona.update(persona_row)  # Merge with row data
    persona["website_url"] = execution.get("url") or persona.get("website_url") or ""
    persona["website_domain"] = persona.get("website_domain") or persona["website_url"]

    # EDGE CASE 1: Handle missing credentials
    credentials = persona.get("credentials", {})
    if not credentials or not credentials.get("username"):
        # Try to get credentials from the website record
        website = db.get_website(execution.get("website_id"))
        if website and website.get("default_credentials"):
            try:
                persona["credentials"] = json.loads(website["default_credentials"])
                print(f"✅ Loaded default credentials from website")
            except (json.JSONDecodeError, TypeError):
                pass
        # If still no credentials, continue anyway — run_with_mcp handles sites that don't need login

    # 3. Get scenario — when the persona has a user-saved scenario, that is
    # authoritative across executions for this persona. Otherwise fall back to
    # the exact saved execution scenario.
    execution_scenario = _parse_scenario_json(execution.get("generated_script"))
    persona_scenario = persona.get("scenario") if isinstance(persona.get("scenario"), dict) else None
    persona_actions_source = str(persona.get("actions_site_source") or "").strip().lower()
    scenario_source = ""
    scenario = None

    if (
        persona_actions_source == "user"
        and isinstance(persona_scenario, dict)
        and persona_scenario.get("key_actions")
    ):
        scenario = persona_scenario
        scenario_source = "persona_user"
        if json.dumps(execution_scenario or {}, ensure_ascii=False) != json.dumps(persona_scenario, ensure_ascii=False):
            db.update_playwright_script(payload.execution_id, json.dumps(persona_scenario, ensure_ascii=False))
    elif isinstance(execution_scenario, dict) and execution_scenario.get("key_actions"):
        scenario = execution_scenario
        scenario_source = "execution"
    elif isinstance(persona_scenario, dict) and persona_scenario.get("key_actions"):
        scenario = persona_scenario
        scenario_source = "persona"

    # Fallback: build minimal scenario
    if not scenario:
        scenario = {
            "name": f"Test - {persona.get('objectif', 'Navigation')}",
            "objectif": persona.get("objectif", "Complete the task"),
            "description": persona.get("description", ""),
            "key_actions": persona.get("actions_site", []),
            "success_criteria": [],
            "strict_done_validation": False,
        }
        scenario_source = "fallback"

    website_analysis = _load_latest_website_analysis(
        execution.get("website_id") or persona.get("website_id", ""),
        fallback_url=persona.get("website_url", ""),
    )
    config_provider = os.getenv("LLM_PROVIDER", "openai")
    config_model = _default_model_for_provider(config_provider)
    effective_provider = payload.provider
    effective_model = payload.model
    if (payload.provider or "").lower() == "ollama" and config_provider.lower() != "ollama":
        effective_provider = config_provider
        effective_model = config_model

    sg = ScenarioGenerator(
        provider=effective_provider or config_provider,
        model=effective_model or config_model,
    )
    manual_actions = persona.get("actions_site") if persona_actions_source == "user" else None
    if scenario_source != "execution" and isinstance(manual_actions, list) and manual_actions:
        scenario = sg._build_scenario_with_user_actions(persona, manual_actions, website_analysis)  # noqa: SLF001
        persona["scenario"] = scenario
        db.update_persona_json(execution["persona_id"], persona)
        db.update_playwright_script(payload.execution_id, json.dumps(scenario))
        scenario_source = "manual_actions"
    elif scenario_source not in {"execution", "persona"} and _scenario_needs_refresh(
        scenario,
        sg,
        website_analysis,
        persona.get("website_url", ""),
        persona.get("objectif", "Complete the task"),
    ):
        print(f"🔄 Refreshing stale scenario before execution: {payload.execution_id}")
        scenario = sg.generate(persona, website_analysis)
        persona["scenario"] = scenario
        db.update_persona_json(execution["persona_id"], persona)
        db.update_playwright_script(payload.execution_id, json.dumps(scenario))

    # 4. Get start_url — EDGE CASE 4: Better priority order and protocol handling
    start_url = (
        execution.get("url")
        or persona.get("website_url")
        or persona.get("website_domain")
    )

    if not start_url:
        return JSONResponse(
            status_code=400,
            content={
                "error": "No URL found",
                "detail": (
                    "Persona has no website_url and execution "
                    "has no url. Please re-run test configuration."
                )
            }
        )

    # Ensure URL has protocol
    if start_url and not start_url.startswith("http"):
        start_url = "https://" + start_url

    # 5. Initialize Config and PersonaAgent
    config_path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
    try:
        config = Config(str(config_path))
    except Exception as e:
        print(f"Warning: Could not load config: {e}. Using defaults.")
        config = Config()

    # Override config with request parameters
    config._config["llm"]["provider"] = effective_provider
    if effective_model:
        config._config["llm"]["model"] = effective_model

    agent = PersonaAgent(
        user=persona,
        scenario=scenario,
        config=config,
        use_mcp=True,
    )

    # 6. Run ReAct loop — EDGE CASE 6: Wrap in try/except for crashes
    try:
        result = await agent.run_with_mcp(start_url=start_url)
    except Exception as e:
        error_msg = str(e)
        print(f"❌ run_with_mcp crashed: {error_msg}")

        # Save error to DB
        db.update_playwright_execution(
            execution_id=payload.execution_id,
            status="error",
            execution_log="[]",
            error_message=error_msg,
        )

        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "response": error_msg,
                "steps": 0,
                "steps_detail": [],
            }
        )

    # 7. Update playwright_test_executions record with result
    db.update_playwright_execution(
        execution_id=payload.execution_id,
        status=result.get("status", "error"),
        execution_log=json.dumps(result.get("steps_detail", [])),
        error_message=result.get("response") if result.get("status") == "error" else None,
    )

    # 8. Return result with the scenario that was actually executed so the UI
    # does not keep showing the stale pre-run execution script.
    result_payload = dict(result)
    result_payload["execution_id"] = payload.execution_id
    result_payload["generated_script"] = json.dumps(scenario, ensure_ascii=False)
    result_payload["scenario"] = scenario
    return result_payload


@app.get("/api/playwright/executions")
def get_all_playwright_executions(
    persona_id: Optional[str] = None,
    website_id: Optional[str] = None,
    limit: int = 50,
):
    """Get playwright test execution history, optionally filtered."""
    executions = db.get_playwright_executions(
        persona_id=persona_id,
        website_id=website_id,
        limit=limit,
    )
    return executions


@app.get("/api/playwright/executions/{execution_id}")
def get_playwright_execution_detail(execution_id: str):
    """Get one playwright execution with full detail."""
    execution = db.get_playwright_execution_by_id(execution_id)
    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")
    return execution


@app.get("/api/playwright/executions/{execution_id}/logs")
def get_playwright_execution_logs(
    execution_id: str,
    include_browser_actions: bool = False,
    include_thought: bool = False,
):
    """
    Get normalized logs for one execution.

    By default, noisy browser actions (browser_navigate/browser_click) are filtered out.
    Use include_browser_actions=true to get full raw action flow.
    """
    execution = db.get_playwright_execution_by_id(execution_id)
    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    raw_logs = execution.get("execution_log") or []
    if not isinstance(raw_logs, list):
        raw_logs = []

    normalized_logs = []
    for i, entry in enumerate(raw_logs):
        item = _normalize_execution_log_entry(entry, i)
        action = (item.get("action") or "").strip().lower()

        if not include_browser_actions and action in _NOISY_BROWSER_ACTIONS:
            continue

        if not include_thought:
            item.pop("thought", None)

        normalized_logs.append(item)

    return {
        "execution_id": execution_id,
        "status": execution.get("status"),
        "total_logs": len(raw_logs),
        "returned_logs": len(normalized_logs),
        "filters": {
            "include_browser_actions": include_browser_actions,
            "include_thought": include_thought,
            "excluded_actions": [] if include_browser_actions else sorted(_NOISY_BROWSER_ACTIONS),
        },
        "logs": normalized_logs,
    }


@app.put("/api/playwright/executions/{execution_id}/script")
def update_playwright_script(execution_id: str, payload: UpdatePlaywrightScriptRequest):
    """Replace the generated scenario/script of an existing execution and sync persona_json."""
    new_script = (payload.generated_script or "").strip()
    if not new_script:
        raise HTTPException(status_code=400, detail="generated_script cannot be empty")

    execution = db.get_playwright_execution_by_id(execution_id)
    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    updated = db.update_playwright_script(execution_id, new_script)
    if not updated:
        raise HTTPException(status_code=404, detail="Execution not found")

    parsed_scenario = _parse_scenario_json(new_script)
    persona_id = execution.get("persona_id")
    if parsed_scenario and persona_id:
        _persist_scenario_to_persona(persona_id, parsed_scenario)

    refreshed_execution = db.get_playwright_execution_by_id(execution_id)
    return refreshed_execution


if __name__ == "__main__":
    print("🚀 Persona Automation API starting...")
    print("📊 Dashboard: http://localhost:5173")
    print("🔌 API: http://localhost:5000")

    import uvicorn

    uvicorn.run("frontend.api.app:app", host="0.0.0.0", port=5000, reload=True)
