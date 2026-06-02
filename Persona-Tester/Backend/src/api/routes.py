"""
Persona Automation Dashboard - FastAPI Backend
Thin app factory: imports app from deps and mounts all domain routers.
"""

from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
print(f"📝 Loading .env from: {env_path}")
print(f"📝 .env exists: {env_path.exists()}")

from .deps import app  # noqa: E402  (must come after load_dotenv)
from .routers import stats, websites, personas, generation, runs, playwright  # noqa: E402

app.include_router(stats.router)
app.include_router(websites.router)
app.include_router(personas.router)
app.include_router(generation.router)
app.include_router(runs.router)
app.include_router(playwright.router)
