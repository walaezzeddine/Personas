"""
Module-level helper functions used across multiple routers.
"""

import json
import os
import re
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from .deps import db

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

_NOISY_BROWSER_ACTIONS = {"browser_navigate", "browser_click"}
_RUNNING_STALE_TIMEOUT_SECONDS = 900


# ── General helpers ──────────────────────────────────────────────────────────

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
