"""
Playwright test execution endpoints.
Routes: /api/playwright*
"""

import json
import os
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from ..deps import db
from ..schemas import (
    RunPlaywrightTestRequest,
    RunSavedPlaywrightScriptRequest,
    UpdatePlaywrightScriptRequest,
)
from ..helpers import (
    _default_model_for_provider,
    _load_latest_website_analysis,
    _scenario_needs_refresh,
    _parse_scenario_json,
    _persist_scenario_to_persona,
    _normalize_execution_log_entry,
    _parse_db_timestamp,
    _NOISY_BROWSER_ACTIONS,
    _RUNNING_STALE_TIMEOUT_SECONDS,
)
from ...observability import (
    langfuse_enabled,
    langfuse_flush,
    langfuse_observation,
    langfuse_trace_attributes,
    langfuse_trace_id,
    langfuse_trace_url,
    langfuse_update_observation,
    score_current_run,
)

logger = logging.getLogger(__name__)

router = APIRouter()
PORTAL_QA_HOST = "portal-qa.talansm.com"


def _hostname(value: str | None) -> str:
    candidate = (value or "").strip()
    if not candidate:
        return ""
    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate
    return (urlparse(candidate).hostname or "").lower()


def _uses_portal_qa_url(*values: str | None) -> bool:
    return any(_hostname(value) == PORTAL_QA_HOST for value in values if value)


def _portal_qa_env_credentials() -> dict[str, str]:
    username = os.getenv("FORCED_USERNAME") or os.getenv("SITE_USERNAME") or ""
    password = os.getenv("FORCED_PASSWORD") or os.getenv("SITE_PASSWORD") or ""
    if not username.strip() or not password.strip():
        raise HTTPException(
            status_code=400,
            detail="Missing FORCED_USERNAME/FORCED_PASSWORD in Backend/.env for portal-qa.talansm.com execution",
        )
    return {"username": username.strip(), "password": password.strip()}


def _attach_langfuse_trace_link(execution):
    if not langfuse_enabled() or not isinstance(execution, dict):
        return execution

    execution_id = execution.get("id") or execution.get("execution_id")
    if not execution_id:
        return execution

    trace_id = execution.get("langfuse_trace_id") or langfuse_trace_id(f"playwright:{execution_id}")
    enriched = dict(execution)
    enriched["langfuse_trace_id"] = trace_id
    enriched["langfuse_trace_url"] = execution.get("langfuse_trace_url") or langfuse_trace_url(trace_id)
    return enriched


@router.post("/api/playwright/generate")
async def generate_playwright_script(payload: RunPlaywrightTestRequest):
    """
    Generate and save scenario using ScenarioGenerator (without execution).
    Stores the scenario JSON in playwright_test_executions and updates persona_json.
    """
    from ...tools.scenario_generator import ScenarioGenerator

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


@router.post("/api/playwright/run-script")
async def run_saved_playwright_script(payload: RunSavedPlaywrightScriptRequest):
    """
    Execute a scenario using PersonaAgent.run_with_mcp().
    Loads the scenario from the execution record and runs the ReAct agent.
    """
    from ...utils.config import Config
    from ...agents.persona_agent import PersonaAgent
    from ...tools.scenario_generator import ScenarioGenerator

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

    trace_id = langfuse_trace_id(f"playwright:{payload.execution_id}")
    trace_url = langfuse_trace_url(trace_id) if langfuse_enabled() else None
    run_started_at = time.perf_counter()

    # Mark as running before starting (EDGE CASE 5)
    db.update_playwright_execution(
        execution_id=payload.execution_id,
        status="running",
        execution_log="[]",
        error_message=None,
        langfuse_trace_id=trace_id,
        langfuse_trace_url=trace_url,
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

    if _uses_portal_qa_url(
        execution.get("url"),
        persona.get("website_url"),
        persona.get("website_domain"),
    ):
        persona["credentials"] = _portal_qa_env_credentials()
        print("✅ Loaded portal-qa credentials from Backend/.env for execution")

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
    config_path = Path(__file__).resolve().parents[3] / "config" / "config.yaml"
    try:
        config = Config(str(config_path))
    except Exception as e:
        print(f"Warning: Could not load config: {e}. Using defaults.")
        config = Config()

    # Override config with request parameters
    config._config["llm"]["provider"] = effective_provider
    if effective_model:
        config._config["llm"]["model"] = effective_model

    run_metadata = {
        "execution_id": payload.execution_id,
        "persona_id": execution.get("persona_id"),
        "persona_name": persona.get("nom") or persona.get("name"),
        "website_id": execution.get("website_id"),
        "start_url": start_url,
        "scenario_name": scenario.get("name") if isinstance(scenario, dict) else None,
        "scenario_source": scenario_source,
        "provider": effective_provider or config_provider,
        "model": effective_model or config_model,
        "use_mcp": True,
    }

    with langfuse_observation(
        "persona_tester.playwright_run",
        as_type="agent",
        trace_id=trace_id,
        input={
            "objective": persona.get("objectif"),
            "start_url": start_url,
            "scenario": scenario,
        },
        metadata=run_metadata,
    ) as run_observation:
        # v4: trace name/session/user/tags are set via propagate_attributes,
        # entered here so the run span + all child spans inherit them.
        _trace_attrs = langfuse_trace_attributes(
            name="Persona Tester Playwright Run",
            user_id=str(execution.get("persona_id") or ""),
            session_id=str(payload.execution_id),
            metadata=run_metadata,
            tags=["persona-tester", "playwright", "mcp"],
        )
        _trace_attrs.__enter__()
        try:
            with langfuse_observation(
                "persona_agent.init",
                as_type="span",
                metadata={
                    "persona_id": execution.get("persona_id"),
                    "scenario_source": scenario_source,
                },
            ):
                agent = PersonaAgent(
                    user=persona,
                    scenario=scenario,
                    config=config,
                    use_mcp=True,
                )

            # 6. Run ReAct loop — EDGE CASE 6: Wrap in try/except for crashes
            with langfuse_observation(
                "persona_agent.run_with_mcp",
                as_type="agent",
                input={"start_url": start_url},
                metadata={"max_steps": scenario.get("max_steps") if isinstance(scenario, dict) else None},
            ) as run_with_mcp_observation:
                result = await agent.run_with_mcp(start_url=start_url)
                langfuse_update_observation(
                    run_with_mcp_observation,
                    output={
                        "status": result.get("status"),
                        "steps": result.get("steps"),
                        "response": result.get("response"),
                    },
                    level="ERROR" if result.get("status") == "error" else "DEFAULT",
                    status_message=result.get("response") if result.get("status") == "error" else None,
                )
            langfuse_update_observation(
                run_observation,
                output={
                    "status": result.get("status"),
                    "steps": result.get("steps"),
                    "response": result.get("response"),
                },
                level="ERROR" if result.get("status") == "error" else "DEFAULT",
                status_message=result.get("response") if result.get("status") == "error" else None,
            )
            _run_succeeded = result.get("status") in {"success", "completed"}
            score_current_run(
                success=_run_succeeded,
                pass_rate=1.0 if _run_succeeded else 0.0,
                status=str(result.get("status") or "unknown"),
                metadata={
                    "steps": result.get("steps"),
                    "execution_id": payload.execution_id,
                },
            )
        except Exception as e:
            error_msg = str(e)
            duration_ms = int((time.perf_counter() - run_started_at) * 1000)
            print(f"❌ run_with_mcp crashed: {error_msg}")
            langfuse_update_observation(
                run_observation,
                output={"status": "error", "response": error_msg, "steps": 0},
                level="ERROR",
                status_message=error_msg,
            )
            score_current_run(
                success=False,
                pass_rate=0.0,
                status="error",
                metadata={"execution_id": payload.execution_id},
            )

            # Save error to DB
            db.update_playwright_execution(
                execution_id=payload.execution_id,
                status="error",
                execution_log="[]",
                error_message=error_msg,
                langfuse_trace_id=trace_id,
                langfuse_trace_url=trace_url,
                duration_ms=duration_ms,
            )

            error_payload = {
                "status": "error",
                "response": error_msg,
                "steps": 0,
                "steps_detail": [],
                "duration_ms": duration_ms,
            }
            if langfuse_enabled():
                error_payload["langfuse_trace_id"] = trace_id
                error_payload["langfuse_trace_url"] = trace_url
            langfuse_flush()
            return JSONResponse(status_code=500, content=error_payload)
        finally:
            langfuse_flush()
            try:
                _trace_attrs.__exit__(None, None, None)
            except Exception:
                pass

    duration_ms = int((time.perf_counter() - run_started_at) * 1000)
    result["duration_ms"] = int(result.get("duration_ms") or duration_ms)

    # 7. Update playwright_test_executions record with result
    db.update_playwright_execution(
        execution_id=payload.execution_id,
        status=result.get("status", "error"),
        execution_log=json.dumps(result.get("steps_detail", [])),
        error_message=result.get("response") if result.get("status") == "error" else None,
        langfuse_trace_id=trace_id,
        langfuse_trace_url=trace_url,
        duration_ms=result["duration_ms"],
    )

    # 8. Return result with the scenario that was actually executed so the UI
    # does not keep showing the stale pre-run execution script.
    result_payload = dict(result)
    result_payload["execution_id"] = payload.execution_id
    result_payload["generated_script"] = json.dumps(scenario, ensure_ascii=False)
    result_payload["scenario"] = scenario
    if langfuse_enabled():
        result_payload["langfuse_trace_id"] = trace_id
        result_payload["langfuse_trace_url"] = trace_url
    return result_payload


@router.get("/api/playwright/executions")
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
    return [_attach_langfuse_trace_link(execution) for execution in executions]


@router.get("/api/playwright/executions/{execution_id}")
def get_playwright_execution_detail(execution_id: str):
    """Get one playwright execution with full detail."""
    execution = db.get_playwright_execution_by_id(execution_id)
    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")
    return _attach_langfuse_trace_link(execution)


@router.get("/api/playwright/executions/{execution_id}/logs")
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


@router.put("/api/playwright/executions/{execution_id}/script")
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
