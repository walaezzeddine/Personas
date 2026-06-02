"""
Test-run endpoints.
Routes: /api/runs*
"""

import json
import os
import time
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..deps import db, _run_coro_sync
from ..schemas import RunPersonaRequest
from ..helpers import _default_model_for_provider

logger = logging.getLogger(__name__)

router = APIRouter()

try:
    from ...utils.config import Config
except Exception as config_error:
    print(f"Warning: Could not import Config: {config_error}")
    Config = None


@router.get("/api/runs")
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


@router.post("/api/runs/start")
def start_persona_run(payload: RunPersonaRequest):
    """Run a navigation test for one persona and store run + steps in DB."""
    from ...agents.persona_agent import PersonaAgent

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

    config_path = Path(__file__).resolve().parents[3] / "config" / "config.yaml"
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


@router.get("/api/runs/{run_id}/steps")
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


@router.get("/api/runs/{run_id}/trace")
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
