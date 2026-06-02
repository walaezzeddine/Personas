"""
Persona generation and test-configuration endpoints.
Routes: /api/generate, /api/test-config*
"""

import json
import os
import time
import logging
import asyncio
from pathlib import Path
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException

from ..deps import db
from ..schemas import (
    GeneratePersonasRequest,
    TestConfigurationRequest,
    TestConfigurationAuthenticatedRequest,
)
from ..helpers import _default_model_for_provider
from ...agents.persona_generator import PersonaGenerator
from ...tools.website_analyzer import WebsiteAnalyzer
from ...tools.crawler_orchestrator import run_authenticated_crawl_and_analyze_async

logger = logging.getLogger(__name__)

router = APIRouter()
PORTAL_QA_HOST = "portal-qa.talansm.com"


async def _generate_scenario_async(sg, persona_data: dict, website_analysis: dict, gherkin_text: str) -> dict:
    """Run the synchronous scenario LLM call off the FastAPI event loop."""
    def _generate() -> dict:
        if gherkin_text.strip():
            return sg.generate_with_gherkin_guidance(
                persona_data,
                website_analysis,
                gherkin_text,
            )
        return sg.generate(persona_data, website_analysis)

    return await asyncio.to_thread(_generate)


def _compose_test_objective(participant_task: str, gherkin_text: str | None = None) -> str:
    """Return the user-facing objective only; Gherkin is stored separately as guidance."""
    return (participant_task or "").strip()


def _attach_gherkin_guidance(website_analysis: dict, gherkin_text: str | None, objective: str) -> None:
    """Keep Gherkin as scenario-generation guidance without polluting persona objectives."""
    gherkin = (gherkin_text or "").strip()
    if not gherkin:
        return

    from ...tools.scenario_generator import ScenarioGenerator

    website_analysis["gherkin_scenario"] = gherkin
    website_analysis["gherkin_summary"] = ScenarioGenerator._select_relevant_gherkin_summary(
        gherkin,
        objective=objective,
    )
    website_analysis["gherkin_guidance"] = ScenarioGenerator._build_gherkin_guidance(
        gherkin,
        objective=objective,
    )


def _hostname(value: str | None) -> str:
    candidate = (value or "").strip()
    if not candidate:
        return ""
    if not candidate.startswith(("http://", "https://")):
        candidate = "https://" + candidate
    return (urlparse(candidate).hostname or "").lower()


def _uses_portal_qa_env_credentials(config: TestConfigurationAuthenticatedRequest) -> bool:
    return _hostname(config.url) == PORTAL_QA_HOST


def _authenticated_credentials(config: TestConfigurationAuthenticatedRequest) -> dict[str, str]:
    if _uses_portal_qa_env_credentials(config):
        username = os.getenv("FORCED_USERNAME") or os.getenv("SITE_USERNAME") or ""
        password = os.getenv("FORCED_PASSWORD") or os.getenv("SITE_PASSWORD") or ""
        if not username.strip() or not password.strip():
            raise HTTPException(
                status_code=400,
                detail="Missing FORCED_USERNAME/FORCED_PASSWORD in Backend/.env for portal-qa.talansm.com",
            )
        return {"username": username.strip(), "password": password.strip()}

    username = (config.username or "").strip()
    password = (config.password or "").strip()
    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password are required for authenticated crawl")
    return {"username": username, "password": password}


def _persona_llm_config(default_provider: str, default_model: str | None) -> tuple[str, str | None]:
    """Allow persona generation to use a less-filtered LLM while remaining LLM-authored."""
    provider = os.getenv("PERSONA_LLM_PROVIDER", "").strip() or default_provider
    model = os.getenv("PERSONA_LLM_MODEL", "").strip()
    if not model:
        if provider == default_provider:
            model = default_model or _default_model_for_provider(provider)
        else:
            model = _default_model_for_provider(provider)
    return provider, model


def _scenario_llm_config(default_provider: str, default_model: str | None) -> tuple[str, str | None]:
    """Allow scenario generation to follow the persona LLM unless explicitly overridden."""
    provider = os.getenv("SCENARIO_LLM_PROVIDER", "").strip() or default_provider
    model = os.getenv("SCENARIO_LLM_MODEL", "").strip()
    if not model:
        if provider == default_provider:
            model = default_model or _default_model_for_provider(provider)
        else:
            model = _default_model_for_provider(provider)
    return provider, model


@router.post("/api/generate")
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


@router.post("/api/test-config")
async def submit_test_configuration(config: TestConfigurationRequest):
    """
    Submit test configuration and generate personas for the test.
    This will:
    1. Analyze the website at the given URL
    2. Generate personas (optionally seeded with demographics constraints)
    3. Return run information for monitoring
    """
    try:
        start_time = time.time()
        print(f"\n📋 Processing test configuration for {config.url}")
        test_objective = _compose_test_objective(config.participantTask, config.gherkinText)

        # Add website to database
        website_id = db.add_website(config.url, site_type="test", description=f"Task: {test_objective}")

        # Analyze website (crawl4ai + configured LLM provider)
        print("🔍 Analyzing website...")
        llm_provider = os.getenv("LLM_PROVIDER", "openai")
        llm_model = _default_model_for_provider(llm_provider)
        analyzer = WebsiteAnalyzer(provider=llm_provider, model=llm_model, enable_web_search=False)
        website_analysis = analyzer.analyze(config.url)
        website_analysis["test_objective"] = test_objective
        _attach_gherkin_guidance(website_analysis, config.gherkinText, test_objective)

        # Save analysis
        analysis_id = db.add_analysis(website_id, website_analysis, llm_provider=llm_provider, llm_model=llm_model)

        # Generate personas
        print(f"🧠 Generating {config.numParticipants} personas...")
        persona_provider, persona_model = _persona_llm_config(llm_provider, llm_model)
        print(f"   Persona LLM: {persona_provider}/{persona_model}")
        persona_gen = PersonaGenerator(provider=persona_provider, model=persona_model)
        personas = persona_gen.generate(
            website_analysis,
            num_personas=config.numParticipants,  # Generate EXACTLY what user asked for
            include_extremes=True,
            global_objective=test_objective,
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
            llm_provider=persona_provider,
            llm_model=persona_model
        )

        generated_count = 0
        persona_ids = []
        for persona in personas:
            persona_id = db.add_persona(persona, website_id, session_id=session_id)
            persona_ids.append(persona_id)
            generated_count += 1
            print(f"✅ Saved persona {generated_count}/{len(personas)}: {persona_id} - {persona.get('nom')}")

        # Update session
        duration = time.time() - start_time
        db.complete_generation_session(session_id, generated_count, duration)

        print(f"📊 All {generated_count} personas saved to database")

        # Step 4: Auto-generate scenario for each persona
        print(f"\n🎯 Generating scenarios for {generated_count} personas...")
        from ...tools.scenario_generator import ScenarioGenerator

        scenario_provider, scenario_model = _scenario_llm_config(persona_provider, persona_model)
        print(f"   Scenario LLM: {scenario_provider}/{scenario_model}")
        sg = ScenarioGenerator(
            provider=scenario_provider,
            model=scenario_model,
        )

        scenarios_generated = 0
        for persona in personas:
            try:
                persona_data = json.loads(persona.get("persona_json", "{}")) if persona.get("persona_json") else {}
                # Merge with persona dict for completeness
                persona_data.update(persona)

                scenario = await _generate_scenario_async(
                    sg,
                    persona_data,
                    website_analysis,
                    config.gherkinText,
                )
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
                "task": test_objective,
                "demographics_fields": len(config.demographics),
            }
        }

    except Exception as e:
        print(f"❌ Test configuration failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/test-config-authenticated")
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
        start_time = time.time()
        print(f"\n📋 Processing authenticated test configuration for {config.url}")
        test_objective = _compose_test_objective(config.participantTask, config.gherkinText)
        credentials = _authenticated_credentials(config)

        website_id = db.add_website(config.url, site_type="test", description=f"Task: {test_objective}")

        print("🕷️ Running authenticated crawler...")
        website_analysis = await run_authenticated_crawl_and_analyze_async(
            website_url=config.url,
            credentials=credentials,
            objective=test_objective,
            crawler_folder=config.crawler_folder,
            analyzer_provider=config.analyzer_provider,
            analyzer_model=config.analyzer_model,
            timeout_seconds=config.timeout_seconds,
        )
        website_analysis["test_objective"] = test_objective
        _attach_gherkin_guidance(website_analysis, config.gherkinText, test_objective)

        analyzer_provider = config.analyzer_provider or os.getenv("LLM_PROVIDER", "openai")
        analyzer_model = config.analyzer_model or _default_model_for_provider(analyzer_provider)

        analysis_id = db.add_analysis(
            website_id,
            website_analysis,
            llm_provider=analyzer_provider,
            llm_model=analyzer_model,
        )

        print(f"🧠 Generating {config.numParticipants} personas from authenticated crawl...")
        persona_provider, persona_model = _persona_llm_config(analyzer_provider, analyzer_model)
        print(f"   Persona LLM: {persona_provider}/{persona_model}")
        persona_gen = PersonaGenerator(provider=persona_provider, model=persona_model)
        personas = persona_gen.generate(
            website_analysis,
            num_personas=config.numParticipants,
            include_extremes=True,
            global_objective=test_objective,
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
            llm_provider=persona_provider,
            llm_model=persona_model,
        )

        generated_count = 0
        persona_ids = []
        for persona in personas:
            persona_id = db.add_persona(persona, website_id, session_id=session_id)
            persona_ids.append(persona_id)
            generated_count += 1
            print(f"✅ Saved persona {generated_count}/{len(personas)}: {persona_id} - {persona.get('nom')}")

        duration = time.time() - start_time
        db.complete_generation_session(session_id, generated_count, duration)

        print(f"📊 All {generated_count} personas saved to database")

        print(f"\n🎯 Generating scenarios for {generated_count} personas...")
        from ...tools.scenario_generator import ScenarioGenerator

        scenario_provider, scenario_model = _scenario_llm_config(persona_provider, persona_model)
        print(f"   Scenario LLM: {scenario_provider}/{scenario_model}")
        sg = ScenarioGenerator(
            provider=scenario_provider,
            model=scenario_model,
        )

        scenarios_generated = 0
        for persona in personas:
            try:
                persona_data = json.loads(persona.get("persona_json", "{}")) if persona.get("persona_json") else {}
                persona_data.update(persona)

                scenario = await _generate_scenario_async(
                    sg,
                    persona_data,
                    website_analysis,
                    config.gherkinText,
                )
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
                "task": test_objective,
                "demographics_fields": len(config.demographics),
            },
        }

    except Exception as e:
        print(f"❌ Authenticated test configuration failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/test-config/status/{session_id}")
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
