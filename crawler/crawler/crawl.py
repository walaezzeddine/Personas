"""Full site recursive crawl using Crawl4AI with authenticated session."""

from __future__ import annotations

import asyncio
import logging
import re
from urllib.parse import urljoin, urlparse
from typing import Any

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright


class SessionExpiredError(Exception):
    """Raised when the authenticated session expires during crawling."""


def _is_internal_link(url: str, base_url: str) -> bool:
    """Return True only when the URL stays within the base domain."""
    return urlparse(url).netloc.lower() == urlparse(base_url).netloc.lower()


def _is_file_url(url: str, excluded_extensions: list) -> bool:
    """Return True when the URL path ends with an excluded file extension."""
    path = urlparse(url).path.lower()
    return any(path.endswith(extension.lower()) for extension in excluded_extensions)


def _looks_like_session_expiry(error: Exception) -> bool:
    """Detect whether a crawl error looks like an expired authenticated session."""
    message = str(error).lower()
    return any(
        indicator in message
        for indicator in ["unauthorized", "forbidden", "session", "login", "401", "403", "auth"]
    )


def _extract_links_from_markdown(markdown: str, base_url: str) -> list:
    """Extract links from markdown content using multiple patterns."""
    extracted = []
    
    if not markdown:
        return extracted
    
    # Pattern 1: [text](url) markdown format
    md_links = re.findall(r"\[.*?\]\((https?://[^\)]+)\)", markdown)
    extracted.extend(md_links)
    
    # Pattern 2: Direct URLs in text
    url_pattern = r"https?://[^\s\)\]\}\"<>]+"
    url_links = re.findall(url_pattern, markdown)
    extracted.extend(url_links)
    
    # Pattern 3: Relative paths like /path or ./path
    relative_pattern = r"(?:^|\s|href=['\"]?|data-href=['\"]?)(/[a-zA-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*)"
    relative_matches = re.findall(relative_pattern, markdown, re.MULTILINE)
    for rel in relative_matches:
        if rel and rel != "/" and not rel.startswith("/static/"):
            absolute = urljoin(base_url, rel)
            extracted.append(absolute)
    
    # Pattern 4: Look for onclick or data attributes with routes
    # E.g., onclick="navigate('/dashboard')" or data-route="/forms"
    route_pattern = r"(?:navigate|route|href|to)['\"]?\s*\(['\"]?(/[a-zA-Z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*)['\"]?"
    route_matches = re.findall(route_pattern, markdown, re.IGNORECASE)
    for route in route_matches:
        if route and route != "/" and not route.startswith("/static/"):
            absolute = urljoin(base_url, route)
            extracted.append(absolute)
    
    return extracted


def _extract_links_from_html_structure(markdown: str, base_url: str) -> list:
    """Extract links from HTML structures that may be in markdown conversion."""
    extracted = []
    
    # Pattern for href in HTML-like strings that made it to markdown
    href_pattern = r"href=['\"]([^'\"]+)['\"]"
    hrefs = re.findall(href_pattern, markdown)
    
    for href in hrefs:
        if href.startswith("http"):
            extracted.append(href)
        elif href.startswith("/"):
            extracted.append(urljoin(base_url, href))
    
    return extracted


def _task_requires_creation(task: str) -> bool:
    lowered = str(task or "").lower()
    return any(marker in lowered for marker in ["create", "new", "add", "build", "submit", "publish"])


def _task_requires_targeted_flow(task: str) -> bool:
    lowered = str(task or "").lower()
    return any(
        marker in lowered
        for marker in [
            "create", "new", "add", "build", "submit", "publish",
            "assign", "assignment", "applicant", "project", "user", "users",
        ]
    )


def _task_is_assignment(task: str) -> bool:
    lowered = str(task or "").lower()
    return any(marker in lowered for marker in ["assign", "assignment"]) and any(
        marker in lowered for marker in ["project", "user", "applicant"]
    )


def _task_target_hints(task: str) -> list[str]:
    lowered = str(task or "").lower()
    hints: list[str] = []
    if "funding" in lowered or "round" in lowered:
        hints.extend(["funding", "round", "rounds"])
    if "form" in lowered:
        hints.extend(["form", "forms", "builder"])
    if "user" in lowered:
        hints.extend(["user", "users"])
    if "project" in lowered:
        hints.extend(["project", "projects"])
    if "document" in lowered or "upload" in lowered or "file" in lowered:
        hints.extend(["document", "documents", "upload", "file"])
    if "organisation" in lowered or "organization" in lowered:
        hints.extend(["organisation", "organization"])
    if "report" in lowered:
        hints.extend(["report", "reports"])
    if "assign" in lowered:
        hints.extend(["assign", "assignment", "actions"])
    if "applicant" in lowered:
        hints.extend(["applicant"])
    return hints or ["create", "new", "add"]


def _score_task_candidate(url: str, content: str, task: str) -> int:
    lowered_url = str(url or "").lower()
    lowered_content = str(content or "").lower()
    score = 0
    creation_task = _task_requires_creation(task)
    assignment_task = _task_is_assignment(task)
    for hint in _task_target_hints(task):
        if hint in lowered_url:
            score += 5
        if hint in lowered_content:
            score += 2
    if creation_task and ("create" in lowered_url or "new" in lowered_url):
        score += 6
    if assignment_task:
        if any(token in lowered_url for token in ["/projects", "/users"]):
            score += 6
        if any(token in lowered_content for token in ["actions", "assign", "project", "user", "users"]):
            score += 3
    return score


def _guess_task_seed_urls(base_url: str, task: str) -> list[str]:
    base = base_url.rstrip("/")
    guesses: list[str] = []
    lowered = str(task or "").lower()
    if _task_is_assignment(task):
        guesses.extend([
            f"{base}/projects",
            f"{base}/users",
            f"{base}/projects/list",
            f"{base}/projects/manage",
        ])
    if "project" in lowered:
        guesses.extend([
            f"{base}/projects",
            f"{base}/projects/new",
            f"{base}/projects/create",
            f"{base}/project",
        ])
    if "funding" in lowered or "round" in lowered:
        guesses.extend([
            f"{base}/funding-rounds",
            f"{base}/funding-rounds/new",
            f"{base}/funding-rounds/create",
            f"{base}/rounds",
        ])
    if "user" in lowered:
        guesses.extend([
            f"{base}/users",
            f"{base}/users/new",
            f"{base}/users/create",
        ])
    if "document" in lowered or "upload" in lowered or "file" in lowered:
        guesses.extend([
            f"{base}/documents",
            f"{base}/projects/documents",
            f"{base}/uploads",
        ])
    if "form" in lowered:
        guesses.extend([
            f"{base}/forms",
            f"{base}/forms/create",
            f"{base}/forms/new",
            f"{base}/form-builder",
        ])
    return list(dict.fromkeys(guesses))


def _normalize_control_label(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:200]


def _dedupe_controls(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for item in items:
        kind = str(item.get("kind") or "").strip().lower()
        label = _normalize_control_label(item.get("label"))
        if not kind or not label:
            continue
        key = (kind, label.lower())
        if key in seen:
            continue
        seen.add(key)
        normalized: dict[str, Any] = {"kind": kind, "label": label}
        if item.get("required"):
            normalized["required"] = True
        deduped.append(normalized)
    return deduped


def _extract_required_labels_from_controls(controls: list[dict[str, Any]]) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    for control in controls:
        if not control.get("required"):
            continue
        label = _normalize_control_label(control.get("label"))
        key = label.lower()
        if not label or key in seen:
            continue
        seen.add(key)
        labels.append(label)
    return labels


def _extract_controls_from_markdown_text(markdown: str) -> list[dict[str, Any]]:
    """Lightweight fallback control extraction for regular crawled pages."""
    controls: list[dict[str, Any]] = []

    def add(kind: str, label: str, required: bool = False) -> None:
        normalized = _normalize_control_label(label)
        if not normalized:
            return
        item: dict[str, Any] = {"kind": kind, "label": normalized}
        if required:
            item["required"] = True
        controls.append(item)

    for match in re.findall(r"\[([^\]]+)\]\((https?://[^\)]+|/[^\)]+)\)", markdown or ""):
        label = match[0]
        add("link", label)

    for match in re.findall(r"([A-Za-z][A-Za-z0-9&/\- ]+\*)", markdown or ""):
        lowered = match.lower()
        if "showing" in lowered or "page " in lowered:
            continue
        add("field", match, required=True)

    for match in re.findall(r"Filter ([A-Za-z][A-Za-z0-9&/\- ]+)", markdown or ""):
        add("field", f"{match.strip()} filter field")

    headings = re.findall(r"^#\s+(.+)$", markdown or "", flags=re.MULTILINE)
    for heading in headings[:5]:
        add("section", heading)

    return _dedupe_controls(controls)


async def _extract_structured_controls_from_page(page: Any) -> dict[str, Any]:
    """Capture a compact structured inventory of visible controls from the live page."""
    payload = await page.evaluate(
        """() => {
            const clean = (value) => (value || '').replace(/\\s+/g, ' ').trim();
            const controls = [];
            const seen = new Set();

            const add = (kind, label, required = false) => {
                const cleaned = clean(label);
                if (!cleaned) return;
                const key = `${String(kind || '').toLowerCase()}::${cleaned.toLowerCase()}`;
                if (seen.has(key)) return;
                seen.add(key);
                const item = { kind: String(kind || '').toLowerCase(), label: cleaned };
                if (required) item.required = true;
                controls.push(item);
            };

            const labelFor = (el) => {
                const direct = clean(el.getAttribute('aria-label'))
                    || clean(el.getAttribute('placeholder'))
                    || clean(el.getAttribute('name'))
                    || clean(el.getAttribute('id'));
                if (direct) return direct;
                if (el.labels && el.labels.length) {
                    const joined = clean(Array.from(el.labels).map((node) => node.innerText || node.textContent || '').join(' '));
                    if (joined) return joined;
                }
                const id = el.getAttribute('id');
                if (id) {
                    const lbl = document.querySelector(`label[for="${CSS.escape(id)}"]`);
                    const text = clean(lbl && (lbl.innerText || lbl.textContent || ''));
                    if (text) return text;
                }
                const wrapper = el.closest('label');
                if (wrapper) {
                    const clone = wrapper.cloneNode(true);
                    clone.querySelectorAll('input, textarea, select, [role="combobox"], [role="textbox"]').forEach((node) => node.remove());
                    const text = clean(clone.innerText || clone.textContent || '');
                    if (text) return text;
                }
                return '';
            };

            document.querySelectorAll('input, textarea, select, [role="combobox"], [role="textbox"], [role="checkbox"], [role="radio"]').forEach((el) => {
                if (!(el instanceof HTMLElement)) return;
                const style = window.getComputedStyle(el);
                if (style.visibility === 'hidden' || style.display === 'none') return;
                if (el instanceof HTMLInputElement && el.type === 'hidden') return;
                const role = (el.getAttribute('role') || '').toLowerCase();
                const tag = el.tagName.toLowerCase();
                let kind = 'field';
                if (tag === 'textarea' || role === 'textbox') kind = 'textbox';
                else if (tag === 'select' || role === 'combobox') kind = 'combobox';
                else if (role === 'checkbox' || (el instanceof HTMLInputElement && el.type === 'checkbox')) kind = 'checkbox';
                else if (role === 'radio' || (el instanceof HTMLInputElement && el.type === 'radio')) kind = 'radio';
                const label = labelFor(el);
                const required = !!el.getAttribute('required') || el.getAttribute('aria-required') === 'true' || /\\*/.test(label);
                add(kind, label, required);
            });

            document.querySelectorAll('button, [role="button"]').forEach((el) => {
                if (!(el instanceof HTMLElement)) return;
                const style = window.getComputedStyle(el);
                if (style.visibility === 'hidden' || style.display === 'none') return;
                add('button', el.innerText || el.textContent || '');
            });

            document.querySelectorAll('a[href]').forEach((el) => {
                if (!(el instanceof HTMLElement)) return;
                const style = window.getComputedStyle(el);
                if (style.visibility === 'hidden' || style.display === 'none') return;
                add('link', el.innerText || el.textContent || '');
            });

            document.querySelectorAll('[role="option"], option').forEach((el) => {
                if (!(el instanceof HTMLElement)) return;
                const style = window.getComputedStyle(el);
                if (style.visibility === 'hidden' || style.display === 'none') return;
                add('option', el.innerText || el.textContent || '');
            });

            return { controls };
        }"""
    )

    controls = _dedupe_controls((payload or {}).get("controls") or [])
    return {
        "observed_controls": controls[:120],
        "required_field_labels": _extract_required_labels_from_controls(controls)[:32],
    }


async def _extract_task_snapshot(page: Any) -> dict[str, Any]:
    title = await page.title()
    current_url = page.url
    visible_text = await page.evaluate(
        """() => (document.body && document.body.innerText ? document.body.innerText : '').replace(/\\s+/g, ' ').trim()"""
    )
    fields = await page.evaluate(
        """() => {
            const seen = new Set();
            const values = [];
            const push = (text) => {
                const cleaned = (text || '').replace(/\\s+/g, ' ').trim();
                if (cleaned && !seen.has(cleaned)) {
                    seen.add(cleaned);
                    values.push(cleaned);
                }
            };
            document.querySelectorAll('label').forEach(el => push(el.innerText));
            document.querySelectorAll('input, textarea, select').forEach(el => {
                push(el.getAttribute('aria-label'));
                push(el.getAttribute('placeholder'));
                push(el.getAttribute('name'));
                push(el.getAttribute('id'));
            });
            document.querySelectorAll('button, a, [role="button"]').forEach(el => push(el.innerText));
            return values.slice(0, 120);
        }"""
    )

    content_parts = [
        f"Task workflow URL: {current_url}",
        f"Page title: {title}",
        "Visible text snapshot:",
        str(visible_text or "")[:12000],
    ]
    if fields:
        content_parts.extend(["Detected fields and actions:", " | ".join(str(item) for item in fields[:120])])

    structured = await _extract_structured_controls_from_page(page)
    observed_controls = structured.get("observed_controls", [])
    required_field_labels = structured.get("required_field_labels", [])

    return {
        "url": current_url,
        "title": title,
        "content": "\n".join(part for part in content_parts if part).strip(),
        "links": [],
        "status": "success",
        "error": None,
        "capture_type": "task-flow",
        "task_fields": fields[:120] if isinstance(fields, list) else [],
        "observed_controls": observed_controls,
        "required_field_labels": required_field_labels,
    }


async def _capture_task_specific_pages(
    config: dict[str, Any],
    auth_state_path: str,
    existing_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    logger = logging.getLogger("authenticated_crawler")
    task = str((config.get("task") or {}).get("objective") or "").strip()
    if not _task_requires_targeted_flow(task):
        return []

    logger.info("🎯 Task-aware crawl enabled for objective: %s", task)

    candidate_pages = sorted(
        existing_results,
        key=lambda page: _score_task_candidate(page.get("url", ""), page.get("content", ""), task),
        reverse=True,
    )
    candidate_urls = [page.get("url", "") for page in candidate_pages if page.get("url")]
    candidate_urls.extend(_guess_task_seed_urls(config["site"]["base_url"], task))
    candidate_urls = list(dict.fromkeys(url for url in candidate_urls if url))

    if _task_is_assignment(task):
        click_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in [r"\bassign\b", r"\buser\b", r"\busers\b", r"\bmanage\b", r"\bedit\b"]
        ]
    else:
        click_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in [r"\bcreate\b", r"\bnew\b", r"\badd\b", r"\bbuild\b"]
        ]

    captured: list[dict[str, Any]] = []

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            context = await browser.new_context(storage_state=auth_state_path)
            page = await context.new_page()
            page.set_default_timeout(5000)

            for candidate_url in candidate_urls[:8]:
                try:
                    logger.info("🔎 Task-aware probe: %s", candidate_url)
                    await page.goto(candidate_url, wait_until="domcontentloaded", timeout=30000)
                    await page.wait_for_timeout(1500)
                    direct_snapshot = await _extract_task_snapshot(page)
                    direct_text = str(direct_snapshot.get("content") or "").lower()
                    if _task_is_assignment(task):
                        if any(token in direct_text for token in ["project", "projects", "actions", "assign", "user", "users"]):
                            direct_snapshot["url"] = f"{direct_snapshot['url']}#task-direct"
                            direct_snapshot["trigger_text"] = "direct task route"
                            captured.append(direct_snapshot)
                    elif any(token in candidate_url.lower() for token in ["/projects", "/funding-rounds", "/users", "/documents"]):
                        if any(
                            token in direct_text
                            for token in [
                                "create",
                                "new",
                                "save",
                                "project",
                                "funding",
                                "user",
                                "document",
                                "upload",
                                "organisation",
                                "organization",
                                "type",
                            ]
                        ):
                            direct_snapshot["url"] = f"{direct_snapshot['url']}#task-direct"
                            direct_snapshot["trigger_text"] = "direct task route"
                            captured.append(direct_snapshot)
                    elif (
                        any(token in candidate_url.lower() for token in ["/create", "/new", "builder"])
                        and any(token in direct_text for token in ["name", "description", "save", "submit", "required", "field"])
                    ):
                        direct_snapshot["url"] = f"{direct_snapshot['url']}#task-direct"
                        direct_snapshot["trigger_text"] = "direct task route"
                        return [direct_snapshot]
                except Exception as nav_error:
                    logger.warning("⚠️ Could not open task candidate %s: %s", candidate_url, nav_error)
                    continue

                interactive = page.locator("button, a, [role='button']")
                total = min(await interactive.count(), 80)

                for index in range(total):
                    try:
                        locator = interactive.nth(index)
                        text = " ".join((await locator.inner_text(timeout=1000)).split())
                        if not text or not any(pattern.search(text) for pattern in click_patterns):
                            continue
                        if not await locator.is_visible():
                            continue

                        logger.info("🖱️ Opening task workflow via visible action: %s", text[:80])
                        await locator.click(timeout=2000)
                        await page.wait_for_timeout(1800)
                        try:
                            await page.wait_for_load_state("domcontentloaded", timeout=4000)
                        except PlaywrightTimeoutError:
                            pass

                        snapshot = await _extract_task_snapshot(page)
                        if snapshot["url"] == candidate_url:
                            snapshot["url"] = f"{snapshot['url']}#task-flow"
                        snapshot["trigger_text"] = text[:120]
                        captured.append(snapshot)
                        if _task_is_assignment(task):
                            # For assignment tasks, keep both the list page and the opened workflow page when available.
                            deduped: list[dict[str, Any]] = []
                            seen_urls: set[str] = set()
                            for item in captured:
                                normalized_url = str(item.get("url") or "")
                                if normalized_url in seen_urls:
                                    continue
                                seen_urls.add(normalized_url)
                                deduped.append(item)
                            return deduped
                        return captured
                    except Exception:
                        continue
        finally:
            await browser.close()

    logger.warning("⚠️ No task-specific workflow page could be opened for objective: %s", task)
    return captured


async def crawl_full_site(config: dict, auth_state_path: str) -> list:
    """Recursively crawl internal pages starting from the configured base URL."""
    logger = logging.getLogger("authenticated_crawler")

    browser_config = BrowserConfig(
        browser_type="chromium",
        headless=True,
        storage_state=auth_state_path,
    )
    run_config = CrawlerRunConfig(
        wait_for="js:() => document.body && document.body.innerText.length > 100",
        session_id=config["session"]["session_id"],
        page_timeout=config["site"]["timeout_per_page"] * 1000,
        js_code="window.scrollTo(0, document.body.scrollHeight);",
        delay_before_return_html=6.0,
    )

    base_url = config["site"]["base_url"]
    max_pages = config["site"]["max_pages"]
    excluded_extensions = config["crawl"]["excluded_extensions"]
    spa_seed_routes = config["site"]["spa_seed_routes"]

    visited = set()
    queue = [base_url]
    task = str((config.get("task") or {}).get("objective") or "").strip()
    for guessed in _guess_task_seed_urls(base_url, task):
        if guessed not in queue:
            queue.append(guessed)
    results = []

    async with AsyncWebCrawler(config=browser_config) as crawler:
        while queue and len(visited) < max_pages:
            url = queue.pop(0)

            if url in visited:
                continue
            if not _is_internal_link(url, base_url):
                continue
            if _is_file_url(url, excluded_extensions):
                continue

            logger.info("🕷️ Crawling (%s/%s): %s", len(visited) + 1, max_pages, url)

            try:
                result = await crawler.arun(url, config=run_config)
                metadata = getattr(result, "metadata", {}) or {}
                links = getattr(result, "links", {}) or {}
                internal_links = links.get("internal", []) if isinstance(links, dict) else []
                external_links = links.get("external", []) if isinstance(links, dict) else []

                page_data = {
                    "url": url,
                    "title": metadata.get("title", ""),
                    "content": getattr(result, "markdown", "") or "",
                    "links": [],
                    "status": "success",
                    "error": None,
                    "capture_type": "crawl",
                    "task_fields": [],
                    "observed_controls": _extract_controls_from_markdown_text(getattr(result, "markdown", "") or ""),
                    "required_field_labels": [],
                }
                page_data["required_field_labels"] = _extract_required_labels_from_controls(page_data["observed_controls"])

                # Extract links from Crawl4AI's native links dict
                for link in [*internal_links, *external_links]:
                    href = link.get("href", "") if isinstance(link, dict) else ""
                    if not href:
                        continue
                    absolute_href = urljoin(url, href)
                    if not _is_internal_link(absolute_href, base_url):
                        continue
                    if absolute_href not in visited:
                        queue.append(absolute_href)
                    if absolute_href not in page_data["links"]:
                        page_data["links"].append(absolute_href)

                # Enhanced extraction: Parse markdown for links
                markdown_links = _extract_links_from_markdown(getattr(result, "markdown", "") or "", base_url)
                for discovered_url in markdown_links:
                    if not _is_internal_link(discovered_url, base_url):
                        continue
                    if discovered_url not in page_data["links"]:
                        page_data["links"].append(discovered_url)
                    if discovered_url not in visited:
                        queue.append(discovered_url)

                # Enhanced extraction: Parse HTML structures from markdown
                html_links = _extract_links_from_html_structure(getattr(result, "markdown", "") or "", base_url)
                for discovered_url in html_links:
                    if not _is_internal_link(discovered_url, base_url):
                        continue
                    if discovered_url not in page_data["links"]:
                        page_data["links"].append(discovered_url)
                    if discovered_url not in visited:
                        queue.append(discovered_url)

                if len(page_data["links"]) == 0 and len(visited) == 0:
                    base = base_url.rstrip("/")
                    for route in spa_seed_routes:
                        seed = f"{base}{route}"
                        if seed not in visited and seed not in queue:
                            queue.append(seed)
                    logger.warning("⚠️ No links found on home page. First page content preview: %s...", 
                                   page_data["content"][:200])
                    logger.warning("⚠️ Injecting SPA seed URLs as fallback: %s", spa_seed_routes)

                results.append(page_data)
                visited.add(url)
                logger.info("✅ Done: %s — %s links found", url, len(page_data["links"]))
            except asyncio.TimeoutError as error:
                logger.warning("⚠️ Failed: %s — %s", url, error)
                results.append(
                    {
                        "url": url,
                        "title": "",
                        "content": "",
                        "links": [],
                        "status": "failed",
                        "error": str(error),
                    }
                )
                visited.add(url)
                continue
            except Exception as error:
                if _looks_like_session_expiry(error):
                    logger.error("❌ Session expired while crawling %s: %s", url, error)
                    raise SessionExpiredError(str(error)) from error

                logger.warning("⚠️ Failed: %s — %s", url, error)
                results.append(
                    {
                        "url": url,
                        "title": "",
                        "content": "",
                        "links": [],
                        "status": "failed",
                        "error": str(error),
                    }
                )
                visited.add(url)
                continue

    task_captures = await _capture_task_specific_pages(config, auth_state_path, results)
    if task_captures:
        results.extend(task_captures)

    logger.info("🏁 Crawl complete: %s pages visited", len(visited))
    return results
