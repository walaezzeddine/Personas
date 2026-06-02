"""
Website Analyzer - LLM 1 (crawl4ai-powered)
Analyzes a website to understand its structure, features, and target audience.

Pipeline
--------
1. Crawl the homepage + a handful of internal pages with crawl4ai
   (real headless browser → SPA-safe, with pruning + overlay/cookie removal).
2. Stitch the pruned markdown of all pages into a compact "site brief".
3. Ask the LLM to turn the brief into a structured JSON analysis AND a
   persona-generator-friendly markdown context (`llm_context`).

Output: Dict with the legacy JSON schema PLUS:
   - `llm_context`           — compact markdown brief for downstream LLM prompts
   - `pages_crawled`         — list of {url, title, word_count}
   - `crawl_engine`          — "crawl4ai" | "fallback"

If `crawl4ai` is not installed or the crawl fails, falls back to the previous
urllib + HTMLParser + DuckDuckGo path so existing deployments keep working.
"""

import os
import json
import asyncio
import re
from typing import Dict, Any, List, Tuple, Optional
from urllib.parse import urlparse, urljoin
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .web_search_tool import WebSearchTool

try:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
    from crawl4ai.content_filter_strategy import PruningContentFilter
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
    CRAWL4AI_AVAILABLE = True
except ImportError:
    CRAWL4AI_AVAILABLE = False


# Per-page markdown budget when building the stitched site brief.
# Keeps the final LLM prompt within a sane token window even for content-heavy pages.
_PER_PAGE_MARKDOWN_CHARS = 2500
_MAX_INTERNAL_PAGES = 4  # homepage + up to 3 internal pages


class WebsiteAnalyzer:
    """
    LLM-powered website analyzer that:
    1. Crawls the website with crawl4ai (real browser, JS-aware, pruned markdown)
    2. Builds a compact, LLM-friendly site brief across the homepage and key internal pages
    3. Synthesizes a rich JSON analysis + a `llm_context` markdown field for the persona generator
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = None,
        temperature: float = 0.4,
        enable_web_search: bool = False,
        max_internal_pages: int = _MAX_INTERNAL_PAGES,
    ):
        """
        Args:
            provider: LLM provider ('ollama', 'openai', 'github', 'google', 'groq')
            model: Model name (defaults per provider)
            temperature: LLM temperature for the synthesis step (keep low for factuality)
            enable_web_search: Optional DDG enrichment for sites that block crawling
            max_internal_pages: Cap on pages fetched during the shallow deep crawl
        """
        self.provider = provider
        self.temperature = temperature
        self.llm = self._init_llm(provider, model)
        self.enable_web_search = enable_web_search
        self.web_search = WebSearchTool(max_results=3) if enable_web_search else None
        self.max_internal_pages = max(1, int(max_internal_pages))

    # ──────────────────────────────────────────────────────────────────────
    # LLM initialization
    # ──────────────────────────────────────────────────────────────────────

    def _init_llm(self, provider: str, model: str = None) -> ChatOpenAI:
        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            return ChatOpenAI(
                model=model or os.getenv("OLLAMA_MODEL", "qwen2"),
                base_url=base_url,
                api_key="ollama",
                temperature=self.temperature,
                max_tokens=5000,
            )
        if provider == "google":
            google_key = os.getenv("GOOGLE_API_KEY")
            if not google_key:
                raise ValueError("GOOGLE_API_KEY not set in .env")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-1.5-flash",
                google_api_key=google_key,
                temperature=self.temperature,
                max_output_tokens=5000,
            )
        elif provider == "github":
            api_key = os.getenv("GITHUB_TOKEN")
            if not api_key:
                raise ValueError("GITHUB_TOKEN not set in .env")
            return ChatOpenAI(
                model=model or "gpt-4o-mini",
                base_url="https://models.github.ai/inference",
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=5000,
            )
        elif provider == "groq":
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY not set in .env")
            return ChatOpenAI(
                model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=5000,
            )
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set in .env")
            base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "https://api.openai.com/v1"
            return ChatOpenAI(
                model=model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                base_url=base_url,
                api_key=api_key,
                temperature=self.temperature,
                max_tokens=5000,
            )

    # ──────────────────────────────────────────────────────────────────────
    # Public entry point
    # ──────────────────────────────────────────────────────────────────────

    def analyze(self, url: str, enable_scraping: bool = True) -> Dict[str, Any]:
        """
        Analyze a website and return a structured description plus an
        LLM-friendly markdown context.
        """
        print(f"🔍 Analyzing website: {url}")
        parsed = urlparse(url)
        domain = parsed.netloc or url

        crawl_engine = "disabled"
        site_brief = ""
        pages_crawled: List[Dict[str, Any]] = []

        if enable_scraping:
            if CRAWL4AI_AVAILABLE:
                try:
                    # nest_asyncio lets run_until_complete work inside an already-running loop.
                    import nest_asyncio

                    nest_asyncio.apply()
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                    site_brief, pages_crawled = loop.run_until_complete(
                        self._crawl_with_crawl4ai(url)
                    )
                    crawl_engine = "crawl4ai" if site_brief else "crawl4ai-empty"
                except RuntimeError as e:
                    print(f"⚠️  crawl4ai run failed ({e}); falling back to legacy scraper")
                    crawl_engine = "fallback"
                except Exception as e:
                    print(f"⚠️  crawl4ai error: {e}; falling back to legacy scraper")
                    crawl_engine = "fallback"
            else:
                print("ℹ️  crawl4ai not installed — using legacy scraper")
                crawl_engine = "fallback"

            if not site_brief:
                legacy_text, legacy_ok = self._legacy_fetch(url)
                if legacy_ok:
                    site_brief = self._format_legacy_brief(url, domain, legacy_text)
                    pages_crawled = [{"url": url, "title": domain, "word_count": len(legacy_text.split())}]
                    if crawl_engine == "disabled":
                        crawl_engine = "fallback"
        else:
            print("ℹ️  Scraping disabled — URL-only analysis")
            crawl_engine = "disabled"

        # Optional DDG enrichment — only really useful when crawling produced nothing.
        web_search_context = ""
        if self.enable_web_search and self.web_search and (not site_brief or crawl_engine == "disabled"):
            try:
                search_info = self.web_search.search_website_info(url)
                web_search_context = search_info.get("combined_context", "")
                print(f"   ✓ DDG enrichment: {search_info.get('num_results', 0)} results")
            except Exception as e:
                print(f"   ⚠️ Web search failed: {e}")

        analysis = self._synthesize(
            url=url,
            domain=domain,
            site_brief=site_brief,
            web_search_context=web_search_context,
        )

        if pages_crawled:
            enriched_pages: List[Dict[str, Any]] = []
            for page in pages_crawled:
                if not isinstance(page, dict):
                    continue
                raw_text = str(page.get("markdown") or page.get("content") or "")
                page_controls = self._normalize_controls(page.get("observed_controls") or [])
                if not page_controls:
                    page_controls = self._extract_controls_from_text(raw_text)
                page_required = self._normalize_required_labels(page.get("required_field_labels") or [])
                if not page_required:
                    page_required = self._extract_required_field_labels_from_text(raw_text)
                enriched = self._build_page_structured_evidence(
                    page_url=page.get("url", ""),
                    page_title=page.get("title", domain),
                    raw_text=raw_text,
                    page_controls=page_controls,
                    page_required=page_required,
                )
                merged = dict(page)
                merged.update(enriched)
                if "task_fields" not in merged:
                    merged["task_fields"] = [control["label"] for control in page_controls[:18]]
                enriched_pages.append(merged)
            pages_crawled = enriched_pages

        analysis["pages_crawled"] = pages_crawled
        analysis["crawl_engine"] = crawl_engine
        analysis["scraping_enabled"] = enable_scraping
        analysis["scraping_successful"] = bool(site_brief)
        analysis["web_search_enabled"] = self.enable_web_search
        analysis["analysis_type"] = (
            "crawl4ai" if crawl_engine == "crawl4ai"
            else "fallback-scraper" if crawl_engine == "fallback"
            else "url-based"
        )
        if pages_crawled:
            structured = self._aggregate_page_structured_evidence(pages_crawled)
            analysis.update(structured)
        return analysis

    def analyze_from_crawled_pages(
        self, 
        pages: List[Dict[str, Any]], 
        website_url: str
    ) -> Dict[str, Any]:
        """
        Analyze pre-crawled pages (from authenticated crawler).
        Takes pages list from crawler/output/results.json and synthesizes analysis.
        
        Args:
            pages: List of dicts with {url, markdown, title, status, ...}
            website_url: The base URL of the website
            
        Returns:
            Same format as analyze() — includes llm_context, pages_crawled, etc.
        """
        print(f"🔍 Analyzing {len(pages)} pre-crawled pages from authenticated crawler")
        parsed = urlparse(website_url)
        domain = parsed.netloc or website_url
        
        # Filter only successful pages and build site brief.
        # The authenticated crawler stores rendered text in `content`.
        successful_pages = [
            p for p in pages
            if p.get("status") == "success" and (p.get("markdown") or p.get("content"))
        ]
        successful_pages.sort(
            key=lambda page: (
                0 if str(page.get("capture_type") or "").lower() == "task-flow" else 1,
                page.get("url", ""),
            )
        )
        
        if not successful_pages:
            print("⚠️  No successful pages found in crawler output")
            return self._minimal_fallback(
                website_url, 
                domain, 
                "No successfully crawled pages from authenticated crawler",
                ""
            )
        
        # Stitch markdown from all successful pre-crawled pages. Authenticated
        # crawls are usually already shallow and task-focused, so dropping pages
        # here can hide relevant modules or form details from the LLM context.
        observed_controls: List[Dict[str, str]] = []
        required_field_labels: List[str] = []
        pages_for_brief = [
            self._page_for_brief_from_crawler_page(
                p,
                domain,
                observed_controls,
                required_field_labels,
            )
            for p in successful_pages
        ]
        
        site_brief = self._build_site_brief(website_url, pages_for_brief)
        
        # Optional web search enrichment (same as analyze())
        web_search_context = ""
        if self.enable_web_search and self.web_search and not site_brief:
            try:
                search_info = self.web_search.search_website_info(website_url)
                web_search_context = search_info.get("combined_context", "")
                print(f"   ✓ DDG enrichment: {search_info.get('num_results', 0)} results")
            except Exception as e:
                print(f"   ⚠️ Web search failed: {e}")
        
        # Synthesize with LLM
        analysis = self._synthesize(
            url=website_url,
            domain=domain,
            site_brief=site_brief,
            web_search_context=web_search_context,
        )
        
        # Add metadata
        analysis["pages_crawled"] = pages_for_brief
        analysis["crawl_engine"] = "authenticated-crawler"
        analysis["scraping_enabled"] = True
        analysis["scraping_successful"] = True
        analysis["web_search_enabled"] = self.enable_web_search
        analysis["analysis_type"] = "authenticated-crawl"
        analysis["num_pages_crawled"] = len(pages)
        analysis["num_pages_successful"] = len(successful_pages)
        analysis["observed_controls"] = observed_controls[:80]
        analysis["required_field_labels"] = self._unique_keep_order(required_field_labels)[:16]
        analysis.update(self._aggregate_page_structured_evidence(pages_for_brief))
        
        return analysis

    @classmethod
    def _page_for_brief_from_crawler_page(
        cls,
        page: Dict[str, Any],
        domain: str,
        observed_controls: List[Dict[str, str]],
        required_field_labels: List[str],
    ) -> Dict[str, Any]:
        """Normalize a crawler page into analyzer brief data and extract lightweight control evidence."""
        raw_text = str(page.get("markdown") or page.get("content") or "")
        page_controls = cls._normalize_controls(page.get("observed_controls") or [])
        if not page_controls:
            page_controls = cls._extract_controls_from_text(raw_text)

        page_required = cls._normalize_required_labels(page.get("required_field_labels") or [])
        if not page_required:
            page_required = cls._extract_required_field_labels_from_text(raw_text)

        for control in page_controls:
            if control not in observed_controls:
                observed_controls.append(control)
        for label in page_required:
            if label not in required_field_labels:
                required_field_labels.append(label)

        task_fields = [control["label"] for control in page_controls[:18]]

        markdown = raw_text[:_PER_PAGE_MARKDOWN_CHARS]
        if task_fields:
            markdown = (
                markdown
                + "\n\n### Observed Controls\n"
                + "\n".join(f'- {control["kind"]}: {control["label"]}' for control in page_controls[:12])
            )
        if page_required:
            markdown += (
                "\n\n### Required Fields\n"
                + "\n".join(f"- {label}" for label in page_required[:8])
            )

        enriched = cls._build_page_structured_evidence(
            page_url=page.get("url", ""),
            page_title=page.get("title", domain),
            raw_text=raw_text,
            page_controls=page_controls,
            page_required=page_required,
        )

        return {
            "url": page.get("url", ""),
            "title": page.get("title", domain),
            "word_count": len(raw_text.split()),
            "markdown": markdown,
            "task_fields": task_fields,
            "page_role": enriched["page_role"],
            "page_keywords": enriched["page_keywords"],
            "observed_tables": enriched["observed_tables"],
            "observed_dialogs": enriched["observed_dialogs"],
            "observed_verification_targets": enriched["observed_verification_targets"],
        }

    @staticmethod
    def _normalize_controls(controls: Any) -> List[Dict[str, str]]:
        normalized: List[Dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        if not isinstance(controls, list):
            return normalized
        for item in controls:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "").strip().lower()
            label = re.sub(r"\s+", " ", str(item.get("label") or "")).strip()
            if not kind or not label:
                continue
            key = (kind, label.lower())
            if key in seen:
                continue
            seen.add(key)
            normalized.append({"kind": kind, "label": label})
        return normalized

    @staticmethod
    def _normalize_required_labels(labels: Any) -> List[str]:
        normalized: List[str] = []
        seen: set[str] = set()
        if not isinstance(labels, list):
            return normalized
        for value in labels:
            label = re.sub(r"\s+", " ", str(value or "")).strip()
            if not label:
                continue
            key = label.lower()
            if key in seen:
                continue
            seen.add(key)
            normalized.append(label)
        return normalized

    @staticmethod
    def _keyword_tokens(*values: str) -> List[str]:
        stopwords = {
            "the", "and", "for", "with", "from", "that", "this", "into", "over",
            "your", "their", "then", "when", "using", "visible", "relevant",
            "site", "website", "page", "workflow", "state", "area", "path",
            "name", "title", "button", "link", "field", "option",
            "une", "des", "les", "pour", "avec", "dans", "sur", "ces",
            "a", "an", "to", "of", "in", "on",
        }
        tokens: List[str] = []
        for value in values:
            for token in re.findall(r"[a-z0-9&]+", str(value or "").lower()):
                if len(token) > 2 and token not in stopwords and token not in tokens:
                    tokens.append(token)
        return tokens

    @classmethod
    def _derive_page_keywords(
        cls,
        page_url: str,
        page_title: str,
        raw_text: str,
        page_controls: List[Dict[str, str]],
        page_required: List[str],
    ) -> List[str]:
        samples: List[str] = [page_url, page_title]
        samples.extend(control.get("label", "") for control in page_controls[:16])
        samples.extend(page_required[:8])
        samples.append(raw_text[:1200])
        keywords = cls._keyword_tokens(*samples)
        preferred = [
            token for token in keywords
            if token in {
                "projects", "project", "users", "user", "assign", "assigned", "assignment",
                "actions", "search", "forms", "form", "status", "roles", "email",
                "confirm", "save", "create", "publish",
            }
        ]
        remaining = [token for token in keywords if token not in preferred]
        return (preferred + remaining)[:12]

    @classmethod
    def _infer_page_role(
        cls,
        page_url: str,
        page_title: str,
        raw_text: str,
        page_controls: List[Dict[str, str]],
        page_required: List[str],
    ) -> str:
        haystack = " ".join(
            [
                str(page_url or ""),
                str(page_title or ""),
                str(raw_text or "")[:1200],
                " ".join(control.get("label", "") for control in page_controls[:16]),
                " ".join(page_required[:8]),
            ]
        ).lower()
        path = urlparse(str(page_url or "")).path.lower().rstrip("/")
        control_labels = " ".join(control.get("label", "") for control in page_controls[:24]).lower()
        if any(token in haystack for token in ["sign in", "enter your password", "/login", "verifypassword", "callback"]):
            return "auth"
        if any(token in haystack for token in ["assign user", "assign the applicant user", "confirm assignment"]):
            return "assignment"
        if (
            re.search(r"/(?:new|create|builder|edit)(?:/|$)", path)
            or page_required
            or re.search(r"\b(?:create|new|publish|submit)\b|\bsave\b", control_labels)
        ):
            return "create"
        if any(token in haystack for token in ["search all columns", "page 1 of", "actions column", "showing **1-10**"]):
            return "list"
        if any(token in haystack for token in ["assigned projects", "assigned users", "success", "confirmation"]):
            return "verification"
        path_leaf = path.rsplit("/", 1)[-1] if path else ""
        if re.fullmatch(r"[a-z0-9-]+s", path_leaf or ""):
            return "list"
        return "detail"

    @classmethod
    def _extract_observed_tables(
        cls,
        page_url: str,
        page_title: str,
        raw_text: str,
        page_controls: List[Dict[str, str]],
    ) -> List[Dict[str, Any]]:
        haystack = " ".join([str(page_url or ""), str(page_title or ""), str(raw_text or "")]).lower()
        has_table_signal = any(token in haystack for token in ["search all columns", "page 1 of", "actions column", "showing **1-10**", "table"])
        if not has_table_signal:
            return []

        # Derive table name from actual page title rather than hardcoded candidates
        name = page_title.strip() if page_title and len(page_title.strip()) < 50 else "Records"

        column_candidates = [
            "Name", "Status", "Actions", "Type", "Description", "User", "Users",
            "Project", "Projects", "Role", "Email",
        ]
        columns = [candidate for candidate in column_candidates if candidate.lower() in haystack][:8]

        action_markers = ("assign", "edit", "view", "delete", "open", "manage", "publish", "save")
        row_actions = [
            control.get("label", "")
            for control in page_controls
            if control.get("kind") in {"button", "link", "option"}
            and any(marker in str(control.get("label", "")).lower() for marker in action_markers)
        ]
        row_actions = cls._unique_keep_order(row_actions)[:8]

        return [{
            "name": name,
            "columns": columns,
            "row_actions": row_actions,
        }]

    @classmethod
    def _extract_observed_dialogs(
        cls,
        page_title: str,
        raw_text: str,
        page_controls: List[Dict[str, str]],
    ) -> List[Dict[str, Any]]:
        haystack = " ".join([str(page_title or ""), str(raw_text or "")]).lower()
        title = ""
        for candidate in ("Assign User", "Confirm Assignment", "Enter your password", "Sign in"):
            if candidate.lower() in haystack:
                title = candidate
                break
        if not title and any(
            re.search(r"\b(?:create|new|publish|submit)\b|\bsave\b", str(control.get("label", "")).lower())
            for control in page_controls
        ):
            title = "Create"
        if not title:
            return []

        fields = [
            control.get("label", "")
            for control in page_controls
            if control.get("kind") == "field"
        ]
        actions = [
            control.get("label", "")
            for control in page_controls
            if control.get("kind") in {"button", "link", "option"}
        ]
        return [{
            "title": title,
            "fields": cls._unique_keep_order(fields)[:8],
            "actions": cls._unique_keep_order(actions)[:8],
        }]

    @classmethod
    def _extract_verification_targets(
        cls,
        raw_text: str,
        page_controls: List[Dict[str, str]],
    ) -> List[str]:
        haystack = " ".join([str(raw_text or ""), " ".join(control.get("label", "") for control in page_controls)]).lower()
        targets: List[str] = []
        for candidate in (
            "Assigned Projects",
            "Assigned Users",
            "Project Users",
            "Assignments",
            "Success",
            "Confirmation",
            "Status",
        ):
            if candidate.lower() in haystack and candidate not in targets:
                targets.append(candidate)
        return targets[:8]

    @classmethod
    def _build_page_structured_evidence(
        cls,
        page_url: str,
        page_title: str,
        raw_text: str,
        page_controls: List[Dict[str, str]],
        page_required: List[str],
    ) -> Dict[str, Any]:
        return {
            "page_role": cls._infer_page_role(page_url, page_title, raw_text, page_controls, page_required),
            "page_keywords": cls._derive_page_keywords(page_url, page_title, raw_text, page_controls, page_required),
            "observed_tables": cls._extract_observed_tables(page_url, page_title, raw_text, page_controls),
            "observed_dialogs": cls._extract_observed_dialogs(page_title, raw_text, page_controls),
            "observed_verification_targets": cls._extract_verification_targets(raw_text, page_controls),
        }

    @classmethod
    def _aggregate_page_structured_evidence(cls, pages: List[Dict[str, Any]]) -> Dict[str, Any]:
        page_roles: List[Dict[str, str]] = []
        page_keywords: List[str] = []
        observed_tables: List[Dict[str, Any]] = []
        observed_dialogs: List[Dict[str, Any]] = []
        observed_verification_targets: List[str] = []

        seen_roles: set[tuple[str, str]] = set()
        seen_tables: set[str] = set()
        seen_dialogs: set[str] = set()

        for page in pages:
            if not isinstance(page, dict):
                continue

            role = str(page.get("page_role") or "").strip()
            url = str(page.get("url") or "").strip()
            title = str(page.get("title") or "").strip()
            if role and url and (url, role) not in seen_roles:
                seen_roles.add((url, role))
                page_roles.append({"url": url, "title": title, "role": role})

            for keyword in page.get("page_keywords") or []:
                if keyword not in page_keywords:
                    page_keywords.append(keyword)

            for table in page.get("observed_tables") or []:
                key = json.dumps(table, sort_keys=True)
                if key not in seen_tables:
                    seen_tables.add(key)
                    observed_tables.append(table)

            for dialog in page.get("observed_dialogs") or []:
                key = json.dumps(dialog, sort_keys=True)
                if key not in seen_dialogs:
                    seen_dialogs.add(key)
                    observed_dialogs.append(dialog)

            for target in page.get("observed_verification_targets") or []:
                if target not in observed_verification_targets:
                    observed_verification_targets.append(target)

        return {
            "page_roles": page_roles[:24],
            "page_keywords": page_keywords[:40],
            "observed_tables": observed_tables[:24],
            "observed_dialogs": observed_dialogs[:24],
            "observed_verification_targets": observed_verification_targets[:24],
        }

    # ──────────────────────────────────────────────────────────────────────
    # crawl4ai fetch
    # ──────────────────────────────────────────────────────────────────────

    async def _crawl_with_crawl4ai(self, url: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Crawl the homepage + up to N internal pages, pruning boilerplate and
        returning a single stitched markdown brief.
        """
        browser_config = BrowserConfig(
            headless=True,
            java_script_enabled=True,
            verbose=False,
        )

        md_generator = DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(threshold=0.45, threshold_type="fixed")
        )

        run_config = CrawlerRunConfig(
            markdown_generator=md_generator,
            cache_mode=CacheMode.BYPASS,
            word_count_threshold=20,
            excluded_tags=["script", "style", "nav", "footer", "aside", "noscript"],
            remove_overlay_elements=True,
            exclude_external_links=True,
            page_timeout=25000,
        )

        pages: List[Dict[str, Any]] = []

        async with AsyncWebCrawler(config=browser_config) as crawler:
            root_result = await crawler.arun(url=url, config=run_config)
            if not getattr(root_result, "success", False):
                return "", []

            root_md = self._best_markdown(root_result)
            root_title = self._safe_title(root_result, url)
            pages.append({
                "url": url,
                "title": root_title,
                "word_count": len(root_md.split()),
                "markdown": root_md[:_PER_PAGE_MARKDOWN_CHARS],
            })

            internal = self._pick_internal_links(root_result, url, self.max_internal_pages - 1)
            print(f"   ✓ Homepage fetched ({len(root_md)} chars). Following {len(internal)} internal pages…")

            for link in internal:
                try:
                    sub_result = await crawler.arun(url=link, config=run_config)
                    if not getattr(sub_result, "success", False):
                        continue
                    md = self._best_markdown(sub_result)
                    if not md or len(md.split()) < 40:
                        continue
                    pages.append({
                        "url": link,
                        "title": self._safe_title(sub_result, link),
                        "word_count": len(md.split()),
                        "markdown": md[:_PER_PAGE_MARKDOWN_CHARS],
                    })
                except Exception as e:
                    print(f"   ⚠️ Could not crawl {link}: {e}")

        brief = self._build_site_brief(url, pages)
        # Strip the per-page markdown from the returned metadata to keep it DB-friendly.
        meta = [{k: v for k, v in p.items() if k != "markdown"} for p in pages]
        return brief, meta

    @staticmethod
    def _best_markdown(result: Any) -> str:
        """Prefer pruned `fit_markdown`, fall back to `raw_markdown`, then plain string."""
        md_obj = getattr(result, "markdown", None)
        if md_obj is None:
            return ""
        if isinstance(md_obj, str):
            return md_obj
        fit = getattr(md_obj, "fit_markdown", None)
        if fit:
            return fit
        raw = getattr(md_obj, "raw_markdown", None)
        if raw:
            return raw
        return str(md_obj)

    @staticmethod
    def _safe_title(result: Any, fallback: str) -> str:
        meta = getattr(result, "metadata", None) or {}
        title = meta.get("title") if isinstance(meta, dict) else None
        return (title or fallback).strip()[:120]

    def _pick_internal_links(self, result: Any, base_url: str, limit: int) -> List[str]:
        """
        Pick up to `limit` internal links that look useful for understanding
        the site's functionality (login, pricing, products, about, features, etc).
        """
        if limit <= 0:
            return []

        links_obj = getattr(result, "links", None) or {}
        internal_links = links_obj.get("internal", []) if isinstance(links_obj, dict) else []

        parsed_base = urlparse(base_url)
        base_host = parsed_base.netloc.lower()

        # Priority keywords — pages most likely to describe user-facing functionality.
        priority_keywords = [
            "login", "sign-in", "signin", "register", "sign-up", "signup",
            "pricing", "plans", "product", "feature", "service", "shop",
            "cart", "checkout", "account", "dashboard", "docs", "how-it-works",
            "about", "faq", "help", "support",
        ]

        scored: List[Tuple[int, str]] = []
        seen = set()
        for item in internal_links:
            href = item.get("href") if isinstance(item, dict) else str(item)
            if not href:
                continue
            full = urljoin(base_url, href).split("#")[0].rstrip("/")
            if not full or full == base_url.rstrip("/"):
                continue
            if full in seen:
                continue
            parsed = urlparse(full)
            if parsed.netloc and parsed.netloc.lower() != base_host:
                continue
            seen.add(full)

            lower = full.lower()
            score = sum(2 for kw in priority_keywords if kw in lower)
            # Prefer shorter paths (closer to root = usually more informative hubs).
            path_depth = len([p for p in parsed.path.split("/") if p])
            score -= path_depth
            scored.append((score, full))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return [url for _, url in scored[:limit]]

    @staticmethod
    def _build_site_brief(root_url: str, pages: List[Dict[str, Any]]) -> str:
        """Stitch per-page markdown into one brief the LLM can reason over."""
        if not pages:
            return ""
        chunks: List[str] = [f"# Site snapshot for {root_url}", ""]
        for i, page in enumerate(pages, 1):
            chunks.append(f"## Page {i}: {page['title']}")
            chunks.append(f"_URL: {page['url']} — ~{page['word_count']} words_")
            chunks.append("")
            chunks.append(page.get("markdown", "").strip())
            chunks.append("")
        return "\n".join(chunks).strip()

    # ──────────────────────────────────────────────────────────────────────
    # Legacy fetch — kept as a safety net
    # ──────────────────────────────────────────────────────────────────────

    def _legacy_fetch(self, url: str, timeout: int = 10) -> Tuple[str, bool]:
        from urllib.request import urlopen, Request
        import ssl

        print(f"📥 Legacy fetch: {url}")
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        # Try with proper SSL verification first.
        try:
            with urlopen(request, timeout=timeout) as response:
                content = response.read(50000)
                return self._html_to_text(content.decode("utf-8", errors="ignore")), True
        except ssl.SSLError:
            pass  # fall through to no-verify attempt below
        except Exception as e:
            print(f"⚠️  urllib failed: {e}")
        # Fall back to disabled SSL verification only for sites with self-signed/expired certs.
        try:
            context = ssl.create_default_context()
            context.check_hostname = False
            context.verify_mode = ssl.CERT_NONE
            with urlopen(request, timeout=timeout, context=context) as response:
                content = response.read(50000)
                return self._html_to_text(content.decode("utf-8", errors="ignore")), True
        except Exception as e:
            print(f"⚠️  urllib (no-SSL) failed: {e}")

        try:
            import requests
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                return self._html_to_text(resp.text[:50000]), True
            print(f"⚠️  HTTP {resp.status_code}")
        except ImportError:
            print("⚠️  requests library not available")
        except Exception as e:
            print(f"⚠️  requests failed: {e}")
        return "", False

    @staticmethod
    def _html_to_text(html: str) -> str:
        try:
            from html.parser import HTMLParser

            class Extractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.parts: List[str] = []
                    self.skip = False

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style"):
                        self.skip = True

                def handle_endtag(self, tag):
                    if tag in ("script", "style"):
                        self.skip = False

                def handle_data(self, data):
                    if not self.skip:
                        cleaned = data.strip()
                        if cleaned:
                            self.parts.append(cleaned)

            ex = Extractor()
            ex.feed(html)
            return "\n".join(ex.parts)[:3000]
        except Exception:
            import re
            text = re.sub(r"<[^>]+>", " ", html)
            return re.sub(r"\s+", " ", text)[:3000]

    @staticmethod
    def _format_legacy_brief(url: str, domain: str, text: str) -> str:
        return (
            f"# Site snapshot for {url}\n\n"
            f"## Page 1: {domain}\n"
            f"_URL: {url} — fallback scraper (no JS rendering)_\n\n"
            f"{text.strip()}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # LLM synthesis
    # ──────────────────────────────────────────────────────────────────────

    def _synthesize(
        self,
        url: str,
        domain: str,
        site_brief: str,
        web_search_context: str,
    ) -> Dict[str, Any]:
        search_section = ""
        if web_search_context:
            search_section = (
                "**External web context (use to fill gaps only):**\n"
                f"{web_search_context[:1500]}\n\n---\n"
            )

        if not site_brief:
            site_brief = f"(No content could be fetched — analyze based on the URL only.)"

        # Truncate defensively to keep the prompt inside the LLM's window.
        site_brief = site_brief[:9000]

        prompt = f"""
You are profiling a website so that another LLM can generate realistic user personas and test scenarios.

**Website URL:** {url}
**Domain:** {domain}

{search_section}**Site snapshot (markdown extracted from a real browser crawl):**
{site_brief}

---

Return ONE JSON object with EXACTLY these keys:

{{
  "domain": "{domain}",
  "url": "{url}",
  "site_type": "e-commerce | banking | social | news | saas | demo | education | blog | travel | other",
  "primary_purpose": "One sentence: what END USERS come here to do.",
  "description": "2-3 sentences describing the site's real-world functionality.",
  "industry": "finance | retail | travel | media | health | education | tech | other",
  "pricing_model": "free | freemium | paid | subscription | marketplace | demo | unknown",
  "target_audience": [
    {{"segment": "name", "characteristics": "who they are", "motivation": "why they visit", "goals": ["goal1", "goal2"]}}
  ],
  "key_features": ["Feature 1 (grounded in the snapshot)", "Feature 2", "..."],
  "user_actions": ["login", "search", "add to cart", "transfer money", ...],
  "user_journey": {{
    "entry_point": "How users arrive",
    "key_steps": ["Step 1", "Step 2", "Step 3"],
    "conversion_goal": "What the site wants the user to accomplish"
  }},
  "forms_and_inputs": ["Login form (username/password)", "Search bar", "..."],
  "navigation_patterns": "Brief description of how users get around (top nav, sidebar, tabs, SPA, etc.)",
  "user_pain_points": ["Plausible frustration 1", "Plausible frustration 2"],
  "competitive_advantages": ["Advantage 1", "Advantage 2"],
  "design_style": "minimalist | modern | corporate | creative | cluttered | other",
  "estimated_audience_size": "large | medium | small",
  "llm_context": "A 300-500 word markdown brief written FOR a persona-generation LLM. Use these sections (keep the headings): ### Site Purpose\\n### Primary User Segments\\n### Key User Flows\\n### Forms & Inputs\\n### Navigation\\n### Likely Pain Points\\n### Test Scenario Hooks. Be concrete and grounded in the snapshot above. This field is the MOST IMPORTANT output — it will be pasted directly into another LLM's prompt."
}}

Rules:
- Ground everything in the snapshot. Do NOT invent features that aren't suggested by the content.
- If a field is genuinely unknowable, use "unknown" (string) or [] (list) — never make things up.
- `llm_context` MUST be valid markdown inside a JSON string (escape newlines as \\n).
- Return ONLY the JSON object, no prose, no code fence.
"""

        messages = [
            SystemMessage(content=(
                "You are a senior web analyst. You profile websites so that a "
                "persona-generation LLM downstream can produce realistic user "
                "personas and test scenarios grounded in the site's actual "
                "functionality. Always respond with a single valid JSON object."
            )),
            HumanMessage(content=prompt),
        ]

        try:
            print("🤖 Synthesizing analysis with LLM…")
            response = self.llm.invoke(messages)
            response_text = response.content if hasattr(response, "content") else str(response)
            try:
                analysis = self._extract_json(response_text)
            except Exception as parse_error:
                print(f"Analysis JSON parse failed; retrying with strict JSON prompt: {parse_error}")
                retry_messages = messages + [
                    HumanMessage(content=(
                        "Your previous response was not valid JSON. Rewrite it as ONE valid JSON object "
                        "matching the requested schema. Return JSON only: no markdown, no prose, no code fences, "
                        "no comments. Escape all newlines inside string values as \\n.\n\n"
                        "Invalid response to rewrite:\n"
                        f"{response_text[:6000]}"
                    ))
                ]
                retry_response = self.llm.invoke(retry_messages)
                retry_text = retry_response.content if hasattr(retry_response, "content") else str(retry_response)
                analysis = self._extract_json(retry_text)
            # Belt and suspenders: ensure url/domain are set correctly
            analysis["domain"] = analysis.get("domain") or domain
            analysis["url"] = analysis.get("url") or url
            analysis["analysis_status"] = "llm_synthesized"
            analysis["analysis_warning"] = ""
            # Ensure llm_context exists even if model omitted it
            if not analysis.get("llm_context"):
                analysis["llm_context"] = self._synthesize_fallback_context(analysis, site_brief)
                analysis["analysis_warning"] = "LLM omitted llm_context; synthesized deterministic context from structured analysis."
            return analysis
        except Exception as e:
            print(f"❌ Synthesis failed: {e}")
            fallback = self._structured_fallback_from_brief(url, domain, str(e), site_brief)
            fallback["analysis_status"] = "degraded_fallback"
            fallback["analysis_warning"] = (
                "LLM analysis JSON could not be parsed after retry; personas/scenarios were grounded "
                "from crawler-derived fallback context."
            )
            return fallback

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Robustly pull a JSON object out of an LLM response."""
        # Remove markdown fences first so they do not interfere with brace matching.
        cleaned = re.sub(r"```(?:json)?\s*", "", text)
        cleaned = re.sub(r"\s*```", "", cleaned)

        start_idx = cleaned.find("{")
        if start_idx == -1:
            raise ValueError("No JSON object found in LLM response")

        in_string = False
        escape = False
        brace_depth = 0
        end_idx = -1
        for index in range(start_idx, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                brace_depth += 1
            elif char == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    end_idx = index + 1
                    break

        candidate_texts: List[str] = []
        if end_idx != -1:
            candidate_texts.append(cleaned[start_idx:end_idx])

        last_close = cleaned.rfind("}")
        if last_close != -1 and last_close + 1 > start_idx:
            candidate_texts.append(cleaned[start_idx:last_close + 1])

        decoder = json.JSONDecoder()
        parse_errors: List[str] = []
        for candidate in candidate_texts:
            json_text = re.sub(r",(\s*[}\]])", r"\1", candidate)
            try:
                return json.loads(json_text)
            except json.JSONDecodeError as exc:
                parse_errors.append(exc.msg)
                try:
                    parsed, _ = decoder.raw_decode(json_text)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError as raw_exc:
                    parse_errors.append(raw_exc.msg)

            repaired = WebsiteAnalyzer._repair_json_fragment(json_text)
            if repaired != json_text:
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError as repair_exc:
                    parse_errors.append(repair_exc.msg)
                    try:
                        parsed, _ = decoder.raw_decode(repaired)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError as raw_repair_exc:
                        parse_errors.append(raw_repair_exc.msg)

        if end_idx == -1:
            raise ValueError("Unmatched braces in LLM response")
        raise ValueError(f"Invalid JSON in LLM response: {'; '.join(dict.fromkeys(parse_errors))}")

    @staticmethod
    def _repair_json_fragment(text: str) -> str:
        """Attempt a minimal repair for truncated JSON objects."""
        if not text:
            return text

        stack: List[str] = []
        in_string = False
        escape = False
        result_chars: List[str] = []

        for char in text:
            result_chars.append(char)
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char in "{[":
                stack.append("}" if char == "{" else "]")
            elif char in "}]":
                if stack and stack[-1] == char:
                    stack.pop()

        repaired = "".join(result_chars).rstrip()
        if in_string:
            repaired += '"'

        if stack:
            repaired = re.sub(r",\s*$", "", repaired)
            repaired += "".join(reversed(stack))

        repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)
        return repaired

    @staticmethod
    def _clean_markdown_text(text: str) -> str:
        text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def _extract_required_field_labels_from_text(text: str) -> List[str]:
        labels: List[str] = []
        if not text:
            return labels
        patterns = [
            r'(?:textbox|combobox|checkbox|radio)\s+"([^"]*\*[^"]*)"',
            r'-\s+(?:field|textbox|combobox|checkbox|radio):\s*([^"\n]*\*[^"\n]*)',
        ]
        for pattern in patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                normalized = " ".join(str(match).split()).strip()
                if normalized and normalized not in labels:
                    labels.append(normalized)
        return labels

    @staticmethod
    def _extract_controls_from_text(text: str) -> List[Dict[str, str]]:
        controls: List[Dict[str, str]] = []
        seen = set()
        if not text:
            return controls

        def add(kind: str, label: str) -> None:
            normalized = " ".join(str(label or "").split()).strip()
            if not normalized:
                return
            key = (kind.lower(), normalized.lower())
            if key in seen:
                return
            seen.add(key)
            controls.append({"kind": kind.lower(), "label": normalized})

        for match in re.findall(r'button\s+"([^"]+)"', text, flags=re.IGNORECASE):
            add("button", match)
        for match in re.findall(r'link\s+"([^"]+)"', text, flags=re.IGNORECASE):
            add("link", match)
        for match in re.findall(r'(?:textbox|combobox|checkbox|radio)\s+"([^"]+)"', text, flags=re.IGNORECASE):
            add("field", match)
        for match in re.findall(r'option\s+"([^"]+)"', text, flags=re.IGNORECASE):
            add("option", match)

        block_patterns = {
            "BUTTONS:": "button",
            "LINKS:": "link",
            "FORM CONTROLS:": "field",
            "VISIBLE OPTIONS:": "option",
        }
        for header, kind in block_patterns.items():
            idx = text.find(header)
            if idx == -1:
                continue
            block = text[idx:].split("\n\n", 1)[0]
            for raw_line in block.splitlines()[1:]:
                raw_line = raw_line.strip()
                if raw_line.startswith("- "):
                    label = re.sub(r"\s+ref=.*$", "", raw_line[2:]).strip()
                    add(kind, label)

        return controls

    @classmethod
    def _extract_pages_from_brief(cls, site_brief: str) -> List[Dict[str, str]]:
        pages: List[Dict[str, str]] = []
        if not site_brief:
            return pages

        pattern = re.compile(
            r"## Page \d+: (?P<title>.+?)\n_URL: (?P<url>.+?) — ~(?P<words>\d+) words_\n\n(?P<body>.*?)(?=\n## Page \d+: |\Z)",
            re.S,
        )
        for match in pattern.finditer(site_brief):
            pages.append(
                {
                    "title": match.group("title").strip(),
                    "url": match.group("url").strip(),
                    "body": cls._clean_markdown_text(match.group("body")),
                }
            )
        return pages

    @staticmethod
    def _unique_keep_order(values: List[str]) -> List[str]:
        output: List[str] = []
        seen = set()
        for value in values:
            compact = " ".join(str(value).split()).strip()
            if compact and compact not in seen:
                output.append(compact)
                seen.add(compact)
        return output

    @staticmethod
    def _synthesize_fallback_context(analysis: Dict[str, Any], site_brief: str) -> str:
        """Build a passable llm_context from structured fields when the LLM forgets it."""
        feats = analysis.get("key_features") or []
        actions = analysis.get("user_actions") or []
        segments = analysis.get("target_audience") or []
        pains = analysis.get("user_pain_points") or []
        journey = analysis.get("user_journey") or {}
        forms = analysis.get("forms_and_inputs") or []
        parts = [
            "### Site Purpose",
            analysis.get("primary_purpose") or analysis.get("description") or "Unknown.",
            "",
            "### Primary User Segments",
        ]
        for s in segments[:4]:
            if isinstance(s, dict):
                parts.append(f"- **{s.get('segment', 'user')}** — {s.get('characteristics', '')}. Goals: {', '.join(s.get('goals', []) or [])}")
            else:
                parts.append(f"- {s}")
        parts += ["", "### Key User Flows"]
        for step in (journey.get("key_steps") or actions[:5] or ["Browse the site"]):
            parts.append(f"- {step}")
        parts += ["", "### Forms & Inputs"]
        parts += [f"- {f}" for f in forms[:6]] or ["- (none detected)"]
        parts += ["", "### Navigation"]
        parts.append(analysis.get("navigation_patterns") or "Standard top navigation.")
        parts += ["", "### Likely Pain Points"]
        parts += [f"- {p}" for p in pains[:5]] or ["- Slow pages", "- Unclear labels"]
        parts += ["", "### Test Scenario Hooks"]
        parts += [f"- {f}" for f in feats[:5]] or ["- General browsing"]
        return "\n".join(parts)

    @classmethod
    def _derive_analysis_from_brief(cls, url: str, domain: str, site_brief: str, err: str) -> Dict[str, Any]:
        """Build a structured analysis directly from crawled content when JSON synthesis fails."""
        pages = cls._extract_pages_from_brief(site_brief)
        if not pages:
            return cls._minimal_fallback(url, domain, err, site_brief)

        bodies = [p["body"] for p in pages if p.get("body")]
        combined = " ".join(bodies)
        combined_lower = combined.lower()

        # Nav labels from actual page titles (not hardcoded portal strings)
        nav_labels: List[str] = cls._unique_keep_order(
            [p["title"] for p in pages if p.get("title") and len(p["title"]) < 60]
        )

        # Detect generic action verbs present in actual content
        _action_verbs = [
            ("search", "search for records"),
            ("filter", "filter records by criteria"),
            ("creat", "create new entries"),
            ("edit", "edit existing records"),
            ("delet", "delete records"),
            ("view", "view record details"),
            ("upload", "upload files or documents"),
            ("download", "download files or reports"),
            ("submit", "submit forms"),
            ("login", "log in to the platform"),
            ("register", "register an account"),
            ("checkout", "complete a purchase checkout"),
            ("add to cart", "add items to cart"),
            ("book", "make a booking or reservation"),
            ("paginat", "paginate through result lists"),
        ]
        user_actions: List[str] = []
        for needle, label in _action_verbs:
            if needle in combined_lower:
                user_actions.append(label)

        # Detect form inputs from markdown patterns in combined content
        forms_and_inputs: List[str] = []
        input_patterns = re.findall(
            r"(?:input|field|textbox|textarea|select|dropdown|checkbox|radio|search)[^\n]{0,60}",
            combined_lower,
        )
        for pat in input_patterns[:10]:
            snippet = pat.strip().capitalize()
            if len(snippet) > 6:
                forms_and_inputs.append(snippet)

        # Generic filter headers (e.g., "Status Filter", "Date Filter")
        filter_headers = re.findall(r"\b([A-Z][A-Za-z ]{2,30}) [Ff]ilter\b", combined)
        for header in filter_headers[:8]:
            forms_and_inputs.append(f"{header.strip()} filter field")

        # Pain points from structural cues in content
        pain_points: List[str] = []
        if "page 1 of" in combined_lower or "showing" in combined_lower:
            pain_points.append("Large paginated result sets can slow down record discovery")
        if "error" in combined_lower or "failed" in combined_lower:
            pain_points.append("Error states may interrupt user flows")
        if "loading" in combined_lower:
            pain_points.append("Perceived performance may affect user patience")

        # Classify site type heuristically from actual content
        _ecomm = {"cart", "checkout", "product", "shop", "price", "buy", "order"}
        _auth  = {"login", "sign in", "logout", "dashboard", "account", "profile"}
        _blog  = {"blog", "article", "post", "author", "published", "category"}
        _admin = {"admin", "manage", "users", "roles", "permissions", "settings", "reports"}
        _saas  = {"workspace", "project", "task", "integration", "api key", "subscription"}

        def _score(keywords: set) -> int:
            return sum(1 for k in keywords if k in combined_lower)

        scores = {
            "ecommerce": _score(_ecomm),
            "blog": _score(_blog),
            "saas": _score(_saas),
            "portal": _score(_admin),
            "webapp": _score(_auth),
        }
        site_type = max(scores, key=scores.get) if any(scores.values()) else "website"

        # Build purpose from actual domain + nav labels
        page_areas = ", ".join(nav_labels[:5]) if nav_labels else domain
        primary_purpose = f"Users interact with {domain} across areas including: {page_areas}."
        description = (
            f"This website ({domain}) covers sections such as {page_areas}. "
            "The analysis is based on crawled page content."
        )

        # Target audience heuristic
        if site_type in ("portal", "saas", "webapp") and _score(_auth) > 0:
            audience_segment = "authenticated users and staff"
            audience_chars = "users who log in to manage content or records"
            audience_goals = ["find information quickly", "manage records", "complete tasks"]
        else:
            audience_segment = "general visitors"
            audience_chars = "people browsing the website for information or services"
            audience_goals = ["find relevant content", "navigate to desired sections"]

        # Key features from page titles
        key_features = cls._unique_keep_order(
            [f"{title} section" for title in nav_labels[:6] if title]
        ) or ["Content browsing", "Navigation between sections"]

        user_actions = cls._unique_keep_order(user_actions) or ["browse content", "navigate sections"]
        forms_and_inputs = cls._unique_keep_order(forms_and_inputs)
        pain_points = cls._unique_keep_order(pain_points)

        nav_pattern = (
            f"Navigation across sections: {', '.join(nav_labels[:5])}"
            if nav_labels
            else "Standard page navigation"
        )

        analysis = {
            "domain": domain,
            "url": url,
            "site_type": site_type,
            "primary_purpose": primary_purpose,
            "description": description,
            "industry": "unknown",
            "pricing_model": "unknown",
            "target_audience": [
                {
                    "segment": audience_segment,
                    "characteristics": audience_chars,
                    "motivation": "accomplish their goals on the platform",
                    "goals": audience_goals,
                }
            ],
            "key_features": key_features,
            "user_actions": user_actions,
            "user_journey": {
                "entry_point": pages[0].get("title", "homepage") if pages else "homepage",
                "key_steps": user_actions[:5] or ["navigate to a section", "find desired content"],
                "conversion_goal": "complete intended tasks efficiently",
            },
            "forms_and_inputs": forms_and_inputs or [],
            "navigation_patterns": nav_pattern,
            "user_pain_points": pain_points or [],
            "competitive_advantages": [],
            "design_style": "unknown",
            "estimated_audience_size": "unknown",
            "llm_context": "",
            "error": err,
            "analysis_status": "degraded_fallback",
            "analysis_warning": "Structured analysis was derived from crawled text after LLM synthesis failed.",
            "recovery_mode": "structured-brief-fallback",
        }
        analysis["llm_context"] = cls._synthesize_fallback_context(analysis, site_brief)
        return analysis

    @classmethod
    def _structured_fallback_from_brief(cls, url: str, domain: str, err: str, site_brief: str) -> Dict[str, Any]:
        derived = cls._derive_analysis_from_brief(url, domain, site_brief, err)
        if derived.get("llm_context"):
            return derived
        return cls._minimal_fallback(url, domain, err, site_brief)

    @staticmethod
    def _minimal_fallback(url: str, domain: str, err: str, site_brief: str) -> Dict[str, Any]:
        return {
            "domain": domain,
            "url": url,
            "site_type": "other",
            "primary_purpose": f"Website at {domain}",
            "description": f"Could not synthesize a full analysis ({err}).",
            "industry": "unknown",
            "pricing_model": "unknown",
            "target_audience": [
                {"segment": "general visitor", "characteristics": "unknown", "motivation": "unknown", "goals": []}
            ],
            "key_features": [],
            "user_actions": ["browse", "navigate"],
            "user_journey": {"entry_point": "homepage", "key_steps": [], "conversion_goal": "unknown"},
            "forms_and_inputs": [],
            "navigation_patterns": "unknown",
            "user_pain_points": [],
            "competitive_advantages": [],
            "design_style": "unknown",
            "estimated_audience_size": "unknown",
            "llm_context": (
                f"### Site Purpose\nUnknown — analyzer could not synthesize details.\n\n"
                f"### Notes\nError: {err}\n\n"
                f"### Raw snapshot (truncated)\n{site_brief[:1200] if site_brief else '(empty)'}"
            ),
            "error": err,
            "analysis_status": "minimal_fallback",
            "analysis_warning": "Only minimal analysis was available; generated outputs may be less grounded.",
        }

    # ──────────────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────────────

    def save_analysis(self, analysis: Dict[str, Any], output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        print(f"✅ Analysis saved to {output_path}")

    def print_analysis(self, analysis: Dict[str, Any]) -> None:
        print("\n" + "=" * 80)
        print(f"Website Analysis: {analysis.get('domain', 'Unknown')}")
        print("=" * 80)
        for key in [
            "site_type",
            "primary_purpose",
            "pricing_model",
            "key_features",
            "user_actions",
            "target_audience",
            "estimated_audience_size",
            "crawl_engine",
        ]:
            if key in analysis:
                value = analysis[key]
                if isinstance(value, str):
                    print(f"📌 {key.replace('_', ' ').title()}: {value}")
                elif isinstance(value, list):
                    print(f"📌 {key.replace('_', ' ').title()}:")
                    for item in value:
                        print(f"   • {item}")
        print("=" * 80 + "\n")
