"""
Crawler Orchestrator - Bridges the crawler/ folder with Backend/Persona-Tester pipeline.

Orchestrates:
1. Run authenticated crawler (crawler/main.py) with credentials + config
2. Read crawler output (results.json)
3. Pass pre-crawled pages to WebsiteAnalyzer.analyze_from_crawled_pages()
4. Return structured analysis for PersonaGenerator
"""

import json
import subprocess
import asyncio
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import os
from urllib.parse import urlparse
from dotenv import load_dotenv

from .website_analyzer import WebsiteAnalyzer


class CrawlerOrchestrator:
    """
    Manages the authenticated crawl pipeline:
    - Invokes crawler/main.py with environment credentials
    - Reads crawler output
    - Feeds to WebsiteAnalyzer for LLM synthesis
    """

    def __init__(
        self,
        crawler_folder: Optional[str] = None,
        analyzer_provider: Optional[str] = None,
        analyzer_model: Optional[str] = None,
    ):
        """
        Args:
            crawler_folder: Path to crawler/ root (auto-detected if None)
            analyzer_provider: LLM provider for WebsiteAnalyzer ('openai', 'ollama', 'google', 'github', 'groq')
            analyzer_model: LLM model name (uses provider default if None)
        """
        if crawler_folder is None:
            # Auto-detect: go up from Backend/src/tools to workspace root, then find crawler/
            self.crawler_folder = Path(__file__).resolve().parents[4] / "crawler"
        else:
            self.crawler_folder = Path(crawler_folder)

        if not self.crawler_folder.exists():
            raise FileNotFoundError(f"Crawler folder not found: {self.crawler_folder}")

        self.config_yaml = self.crawler_folder / "config.yaml"
        self.results_json = self.crawler_folder / "output" / "results.json"
        self.main_py = self.crawler_folder / "main.py"

        resolved_provider = analyzer_provider or os.getenv("LLM_PROVIDER", "openai")

        self.analyzer = WebsiteAnalyzer(
            provider=resolved_provider,
            model=analyzer_model,
        )

    @staticmethod
    def _normalize_url(url: str) -> str:
        normalized = str(url or "").strip()
        if normalized and not normalized.startswith(("http://", "https://")):
            normalized = "https://" + normalized
        return normalized.rstrip("/")

    @staticmethod
    def _build_crawler_env(
        website_url: str,
        credentials: Dict[str, str],
        objective: str | None = None,
        login_url: str | None = None,
    ) -> Dict[str, str]:
        """
        Build a stable subprocess environment for the crawler.

        Some crawler dependencies import scientific Python stacks that try to
        allocate many BLAS threads on startup. On constrained Windows machines
        that can fail before the crawl even begins, so we cap those thread
        counts conservatively for the child process only.
        """
        env = os.environ.copy()
        env["SITE_USERNAME"] = credentials["username"]
        env["SITE_PASSWORD"] = credentials["password"]
        env["CRAWL_BASE_URL"] = website_url
        env["CRAWL_LOGIN_URL"] = login_url or website_url

        domain = urlparse(website_url).netloc or "site"
        safe_domain = "".join(char if char.isalnum() else "_" for char in domain).strip("_")
        env["CRAWL_SESSION_STATE_FILE"] = f"output/auth_state_{safe_domain or 'site'}.json"
        if objective:
            env["CRAWL_OBJECTIVE"] = objective

        for key in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ):
            env.setdefault(key, "1")

        return env

    def run_authenticated_crawl_and_analyze(
        self,
        website_url: str,
        credentials: Dict[str, str],
        objective: str | None = None,
        timeout_seconds: int = 300,
        login_url: str | None = None,
    ) -> Dict[str, Any]:
        """
        Execute the full pipeline:
        1. Run crawler with credentials
        2. Read results.json
        3. Analyze with WebsiteAnalyzer
        4. Return structured analysis
        
        Args:
            website_url: The website to crawl (e.g., https://example.com)
            credentials: Dict with 'username' and 'password'
            timeout_seconds: Max time to wait for crawler to finish
            
        Returns:
            Analysis dict from WebsiteAnalyzer.analyze_from_crawled_pages()
        """
        print(f"🚀 Starting authenticated crawl pipeline for {website_url}")

        website_url = self._normalize_url(website_url)
        login_url = self._normalize_url(login_url) if login_url else website_url
        if not website_url:
            raise ValueError("website_url is required for authenticated crawling")

        # Validate credentials
        if not credentials.get("username") or not credentials.get("password"):
            raise ValueError("credentials dict must have 'username' and 'password'")

        # Validate crawler structure
        if not self.main_py.exists():
            raise FileNotFoundError(f"crawler/main.py not found: {self.main_py}")

        # Set environment variables for the crawler
        env = self._build_crawler_env(
            website_url=website_url,
            credentials=credentials,
            objective=objective,
            login_url=login_url,
        )

        # Run crawler subprocess
        try:
            print(f"   1/3 Running crawler subprocess...")
            result = subprocess.run(
                [sys.executable, str(self.main_py)],
                cwd=str(self.crawler_folder),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )

            if result.returncode != 0:
                stderr = result.stderr or "(no error output)"
                stdout = (result.stdout or "").strip()
                details = stderr
                if stdout:
                    details = f"{stderr}\nCrawler stdout:\n{stdout[:1000]}"
                raise RuntimeError(f"Crawler failed: {details}")

            print(f"   ✓ Crawler completed successfully")
            out = result.stdout or ""
            print(f"   Crawler output:\n{out[:500]}")

        except subprocess.TimeoutExpired:
            raise TimeoutError(f"Crawler timed out after {timeout_seconds} seconds")
        except Exception as e:
            raise RuntimeError(f"Failed to run crawler: {e}")

        # Read results.json
        try:
            print(f"   2/3 Reading crawler results...")
            if not self.results_json.exists():
                raise FileNotFoundError(f"Crawler output not found: {self.results_json}")

            with open(self.results_json, "r", encoding="utf-8") as f:
                pages = json.load(f)

            if not isinstance(pages, list) or not pages:
                raise ValueError(f"Invalid or empty results.json: {pages}")

            print(f"   ✓ Loaded {len(pages)} pages from crawler output")

        except Exception as e:
            raise RuntimeError(f"Failed to read crawler results: {e}")

        # Analyze with WebsiteAnalyzer
        try:
            print(f"   3/3 Analyzing crawled pages with LLM...")
            analysis = self.analyzer.analyze_from_crawled_pages(
                pages=pages,
                website_url=website_url,
            )
            if str(analysis.get("analysis_status") or "").endswith("fallback"):
                print(
                    "   ! Analysis degraded: "
                    + str(analysis.get("analysis_warning") or analysis.get("error") or "fallback context used")
                )
            print(f"   ✓ Analysis complete")
            return analysis

        except Exception as e:
            raise RuntimeError(f"Failed to analyze crawler output: {e}")


async def run_authenticated_crawl_and_analyze_async(
    website_url: str,
    credentials: Dict[str, str],
    objective: str | None = None,
    crawler_folder: Optional[str] = None,
    analyzer_provider: Optional[str] = None,
    analyzer_model: Optional[str] = None,
    timeout_seconds: int = 300,
    login_url: str | None = None,
) -> Dict[str, Any]:
    """
    Async wrapper for the orchestrator (for use in FastAPI endpoints).
    
    Args:
        website_url: The website to crawl
        credentials: Dict with 'username' and 'password'
        crawler_folder: Path to crawler/ root (auto-detected if None)
        analyzer_provider: LLM provider (defaults to LLM_PROVIDER env var)
        analyzer_model: LLM model name
        timeout_seconds: Timeout for crawler subprocess
        
    Returns:
        Analysis dict from WebsiteAnalyzer
    """
    orchestrator = CrawlerOrchestrator(
        crawler_folder=crawler_folder,
        analyzer_provider=analyzer_provider,
        analyzer_model=analyzer_model,
    )
    
    # Run in a thread pool to avoid blocking the event loop
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        orchestrator.run_authenticated_crawl_and_analyze,
        website_url,
        credentials,
        objective,
        timeout_seconds,
        login_url,
    )
