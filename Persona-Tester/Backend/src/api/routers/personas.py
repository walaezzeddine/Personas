"""
Persona CRUD and action-related endpoints.
Routes: /api/personas*
"""

import json
import os
import logging

from fastapi import APIRouter, HTTPException

from ..deps import db
from ..schemas import UpdatePersonaActionsRequest, GenerateActionsRequest
from ..helpers import (
    _generate_persona_type_from_behavior,
    _load_persona_and_analysis,
    _default_model_for_provider,
)
from ...agents.persona_action_planner import PersonaActionPlanner

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/personas")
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


@router.get("/api/personas/{persona_id}")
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


@router.post("/api/personas/{persona_id}/toggle")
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


@router.delete("/api/personas/{persona_id}")
def delete_persona(persona_id: str):
    """Delete one persona and its dependent run/execution records."""
    conn = db._connect()
    cursor = conn.cursor()

    cursor.execute("SELECT id, nom FROM personas WHERE id = ?", (persona_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Persona not found")

    persona_name = row[1]

    cursor.execute("SELECT COUNT(*) FROM steps WHERE run_id IN (SELECT id FROM test_runs WHERE persona_id = ?)", (persona_id,))
    deleted_steps = int(cursor.fetchone()[0] or 0)

    cursor.execute("SELECT COUNT(*) FROM test_runs WHERE persona_id = ?", (persona_id,))
    deleted_runs = int(cursor.fetchone()[0] or 0)

    cursor.execute("SELECT COUNT(*) FROM playwright_test_executions WHERE persona_id = ?", (persona_id,))
    deleted_executions = int(cursor.fetchone()[0] or 0)

    cursor.execute(
        "DELETE FROM steps WHERE run_id IN (SELECT id FROM test_runs WHERE persona_id = ?)",
        (persona_id,),
    )
    cursor.execute("DELETE FROM test_runs WHERE persona_id = ?", (persona_id,))
    cursor.execute("DELETE FROM playwright_test_executions WHERE persona_id = ?", (persona_id,))
    cursor.execute("DELETE FROM personas WHERE id = ?", (persona_id,))

    conn.commit()
    conn.close()

    return {
        "success": True,
        "persona_id": persona_id,
        "persona_name": persona_name,
        "deleted": {
            "steps": deleted_steps,
            "test_runs": deleted_runs,
            "playwright_executions": deleted_executions,
            "personas": 1,
        },
        "message": f"Deleted persona {persona_name}",
    }


@router.put("/api/personas/{persona_id}/actions")
def update_persona_actions(persona_id: str, payload: UpdatePersonaActionsRequest):
    """Update the user action plan inside persona_json for a persona."""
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

    synced_scenario = None
    if isinstance(persona_json.get("scenario"), dict):
        synced_scenario = dict(persona_json["scenario"])
        synced_scenario["key_actions"] = cleaned_actions
        synced_scenario["source"] = "user_actions"
        synced_scenario["actions_are_required"] = True
        persona_json["scenario"] = synced_scenario

    cursor.execute(
        "UPDATE personas SET persona_json = ? WHERE id = ?",
        (json.dumps(persona_json, ensure_ascii=False), persona_id),
    )

    synced_executions = 0
    if synced_scenario:
        cursor.execute(
            """
            SELECT id, generated_script
            FROM playwright_test_executions
            WHERE persona_id = ?
            """,
            (persona_id,),
        )
        for execution_id, generated_script in cursor.fetchall():
            try:
                parsed_script = json.loads(generated_script) if generated_script else None
            except (json.JSONDecodeError, TypeError):
                parsed_script = None

            if not isinstance(parsed_script, dict):
                continue

            parsed_script["key_actions"] = cleaned_actions
            cursor.execute(
                """
                UPDATE playwright_test_executions
                SET generated_script = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (json.dumps(parsed_script, ensure_ascii=False), execution_id),
            )
            synced_executions += 1

    conn.commit()
    conn.close()

    return {
        "success": True,
        "persona_id": persona_id,
        "actions": cleaned_actions,
        "count": len(cleaned_actions),
        "scenario_synced": bool(synced_scenario),
        "executions_synced": synced_executions,
        "message": f"Saved {len(cleaned_actions)} actions",
    }


@router.post("/api/personas/{persona_id}/generate-actions")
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
