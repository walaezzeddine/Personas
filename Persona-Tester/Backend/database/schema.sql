-- Canonical SQLite schema for Persona Tester.
-- Runtime migrations in src/models/db_manager.py should stay compatible with this file.

CREATE TABLE IF NOT EXISTS websites (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    domain TEXT NOT NULL,
    type TEXT NOT NULL,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS website_analyses (
    id TEXT PRIMARY KEY,
    website_id TEXT NOT NULL,
    description TEXT,
    features_detected TEXT,
    llm_provider TEXT NOT NULL,
    llm_model TEXT,
    raw_json TEXT,
    analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (website_id) REFERENCES websites(id)
);

CREATE TABLE IF NOT EXISTS generation_sessions (
    id TEXT PRIMARY KEY,
    website_id TEXT NOT NULL,
    analysis_id TEXT,
    personas_requested INTEGER NOT NULL,
    personas_generated INTEGER NOT NULL,
    llm_provider TEXT NOT NULL,
    llm_model TEXT,
    duration_sec REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (website_id) REFERENCES websites(id)
);

CREATE TABLE IF NOT EXISTS personas (
    id TEXT PRIMARY KEY,
    website_id TEXT NOT NULL,
    generation_session_id TEXT,
    nom TEXT NOT NULL,
    type_persona TEXT,
    device TEXT DEFAULT 'desktop',
    vitesse TEXT DEFAULT 'moyenne',
    patience_sec INTEGER DEFAULT 30,
    objectif TEXT,
    json_file_path TEXT,
    generated_by_llm BOOLEAN DEFAULT 1,
    is_active BOOLEAN DEFAULT 1,
    persona_json TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (website_id) REFERENCES websites(id)
);

CREATE TABLE IF NOT EXISTS test_runs (
    id TEXT PRIMARY KEY,
    persona_id TEXT NOT NULL,
    llm_provider TEXT NOT NULL,
    llm_model TEXT NOT NULL,
    status TEXT NOT NULL,
    steps_count INTEGER DEFAULT 0,
    duration_sec REAL,
    vision_enabled BOOLEAN DEFAULT 0,
    error_message TEXT,
    report_path TEXT,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    FOREIGN KEY (persona_id) REFERENCES personas(id)
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_number INTEGER NOT NULL,
    thought TEXT,
    action TEXT,
    action_input TEXT,
    result TEXT,
    is_error BOOLEAN DEFAULT 0,
    error_message TEXT,
    duration_ms INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES test_runs(id)
);

CREATE TABLE IF NOT EXISTS playwright_test_executions (
    id TEXT PRIMARY KEY,
    persona_id TEXT NOT NULL,
    website_id TEXT NOT NULL,
    run_id TEXT,
    url TEXT NOT NULL,
    dom_snapshot TEXT,
    generated_script TEXT NOT NULL,
    browser_name TEXT DEFAULT 'chromium',
    status TEXT DEFAULT 'pending',
    execution_log TEXT,
    error_message TEXT,
    screenshot_base64 TEXT,
    duration_ms INTEGER,
    langfuse_trace_id TEXT,
    langfuse_trace_url TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    completed_at DATETIME,
    FOREIGN KEY (persona_id) REFERENCES personas(id),
    FOREIGN KEY (website_id) REFERENCES websites(id)
);

CREATE INDEX IF NOT EXISTS idx_playwright_executions_persona
    ON playwright_test_executions(persona_id);
CREATE INDEX IF NOT EXISTS idx_playwright_executions_website
    ON playwright_test_executions(website_id);
CREATE INDEX IF NOT EXISTS idx_playwright_executions_status
    ON playwright_test_executions(status);
CREATE INDEX IF NOT EXISTS idx_playwright_executions_created
    ON playwright_test_executions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_playwright_executions_updated
    ON playwright_test_executions(updated_at DESC);
