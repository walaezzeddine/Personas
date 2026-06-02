"""
DOM Extractor Module
Extracts structured content from web pages for LLM consumption.
"""

from typing import Dict, List, Any, Optional
import re


class SnapshotCompressor:
    """
    Compresses raw Playwright MCP snapshots into structured, site-specific formats.

    Extracts only actionable content based on website type:
    - E-commerce: products, prices, add-to-cart buttons
    - Banking: form inputs, account links, action buttons
    - SaaS/Marketing: CTAs, navigation, form fields
    - Booking: search form, date picker, hotel cards, sort controls
    """

    def __init__(self, max_chars: int = 12000, max_products: Optional[int] = None):
        """
        Initialize compressor with limits.

        Args:
            max_chars: Maximum characters in compressed output
            max_products: Maximum products to include (None = no limit)
        """
        self.max_chars = max_chars
        self.max_products = max_products

    def compress(self, raw: str, site_type: str = "other",
                 max_chars: Optional[int] = None,
                 max_products: Optional[int] = None) -> str:
        """
        Compress raw snapshot based on site type.

        Args:
            raw: Raw snapshot string from Playwright MCP
            site_type: Type of site (ecommerce, banking, saas, booking, other)
            max_chars: Override max characters for this call
            max_products: Override max products for this call

        Returns:
            Compressed, structured snapshot text
        """
        max_chars = max_chars or self.max_chars
        max_prod = max_products or self.max_products

        # Handle repr'd strings from tool results
        if "\\n" in raw and ("'text':" in raw or "### " in raw):
            raw = raw.replace('\\n', '\n').replace("\\'", "'")

        # Strip navbar noise
        raw = self._strip_navbar_noise(raw)

        # Extract page header
        parts = self._extract_header(raw)

        # Route based on site type
        site_type_lower = site_type.lower()

        if site_type_lower in ["e-commerce", "ecommerce", "shop"]:
            parts.extend(self._extract_ecommerce(raw, max_prod))
        elif site_type_lower in ["saas", "marketing", "software"]:
            parts.extend(self._extract_saas(raw))
        elif site_type_lower in ["banking", "finance", "financial"]:
            parts.extend(self._extract_banking(raw))
        elif site_type_lower == "booking":
            parts.extend(self._extract_booking(raw))
        else:
            parts.extend(self._extract_generic(raw))

        result = "\n\n".join(parts)

        # Truncate if needed
        if len(result) > max_chars:
            return result[:max_chars] + "\n... (truncated)"
        return result

    def _strip_navbar_noise(self, raw: str) -> str:
        """Remove repeated navbar/header elements."""
        # Remove tournament selector block
        raw = re.sub(
            r'combobox "Tournament Select".*?(?=\n- |\Z)',
            '', raw, flags=re.DOTALL
        )
        # Remove unread messages noise
        raw = re.sub(
            r'link "Unread Messages".*?generic "Number of Unread.*?\n',
            '', raw, flags=re.DOTALL
        )
        # Remove ad iframes
        raw = re.sub(
            r'iframe \[ref=f\d+[^\]]*\].*?(?=\n- [a-z]|\Z)',
            '', raw, flags=re.DOTALL
        )
        # Remove googleadservices links
        raw = re.sub(
            r'- /url: https://www\.googleadservices\.com.*?\n',
            '', raw
        )
        return raw

    def _extract_header(self, raw: str) -> List[str]:
        """Extract URL and title from snapshot."""
        parts = []
        url_m = re.search(r'(?:Page URL|URL):\s*(.+)', raw)
        title_m = re.search(r'(?:Page Title|Title):\s*(.+)', raw)

        if url_m:
            parts.append(f"URL: {url_m.group(1).strip()}")
        if title_m:
            parts.append(f"Title: {title_m.group(1).strip()}")

        return parts

    def _extract_ecommerce(self, raw: str, max_products: Optional[int] = None) -> List[str]:
        """Extract products: names, prices, and 'Add to cart' refs."""
        parts = []

        # Normalize heading format
        raw = re.sub(
            r'\bheading\s+(\[[^\]]*\]\s*\[ref=e\d+\][^\n:]*?):\s*((?:Rs\.?|USD|EUR|GBP|\$|€|£)\s*[\d.,]+)',
            lambda m: f'heading "{m.group(2)}" {m.group(1).strip()}',
            raw
        )

        # Extract prices
        prices = list(re.finditer(
            r'heading\s+"((?:Rs\.?|USD|EUR|GBP|\$|€|£)\s*[\d.,]+)".*?\[ref=(e\d+)\]', raw))
        # Extract names
        names = list(re.finditer(
            r'paragraph\s*\[ref=(e\d+)\]:\s*(.+)', raw))
        # Extract view links
        views = list(re.finditer(
            r'link\s+"[^"]*[Vv]iew [Pp]roduct[^"]*"\s*\[ref=(e\d+)\]', raw))

        # Demoblaze support
        demoblaze_products = []
        for lm in re.finditer(r'link\s+"([^"]+)"\s*\[ref=(e\d+)\]', raw):
            name = lm.group(1).strip()
            ref = lm.group(2)
            if re.search(r'home|contact|about|cart|log in|sign up', name, re.IGNORECASE):
                continue
            snippet = raw[lm.start(): lm.start() + 500]
            if re.search(r'/url:\s*prod\.html\?idp_=\d+', snippet, re.IGNORECASE):
                price_m = re.search(r'heading\s+"((?:Rs\.?|USD|EUR|GBP|\$|€|£)\s*[\d.,]+)"', snippet)
                if price_m:
                    demoblaze_products.append((name, price_m.group(1).strip(), ref))

        # Group by View Product links
        products = []
        used_prices = set()

        for view_m in views:
            view_ref = view_m.group(1)
            view_pos = view_m.start()

            # Find nearest price
            best_price = None
            best_price_dist = 999999
            best_price_idx = -1
            for i, price_m in enumerate(prices):
                if i in used_prices:
                    continue
                dist = view_pos - price_m.start()
                if 0 < dist < 2000 and dist < best_price_dist:
                    best_price = price_m.group(1)
                    best_price_dist = dist
                    best_price_idx = i
            if best_price_idx >= 0:
                used_prices.add(best_price_idx)

            # Find nearest name
            price_pos = prices[best_price_idx].start() if best_price_idx >= 0 else view_pos
            best_name = None
            best_name_dist = 999999
            for name_m in names:
                nm = name_m.group(2).strip()
                dist = abs(name_m.start() - price_pos)
                if dist < best_name_dist and dist < 500:
                    best_name = nm
                    best_name_dist = dist

            if best_name and best_price:
                products.append((best_name, best_price, view_ref))

        # Merge Demoblaze products
        products.extend(demoblaze_products)

        # Deduplicate
        seen = set()
        unique = []
        for name, price, ref in products:
            key = name.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(f"- {name} | {price} | View ref={ref}")

        if unique:
            if max_products:
                unique = unique[:max_products]
            parts.append("PRODUCTS:\n" + "\n".join(unique))

        # Other elements
        textboxes = re.findall(r'textbox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        buttons = re.findall(r'button\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        links = re.findall(r'link\s+"([^"]+)"\s*\[ref=(e\d+)\]', raw)

        extras = []
        for label, ref in textboxes[:3]:
            extras.append(f"- textbox \"{label}\" ref={ref}")
        for label, ref in buttons[:3]:
            extras.append(f"- button \"{label}\" ref={ref}")

        important_link_re = re.compile(
            r'transfer|accounts overview|account activity|open new account|bill pay|find transactions|logout|log in',
            re.IGNORECASE
        )
        for label, ref in links:
            if important_link_re.search(label):
                extras.append(f"- link \"{label}\" ref={ref}")

        if len(extras) > 12:
            extras = extras[:12]
        if extras:
            parts.append("OTHER:\n" + "\n".join(extras))

        # Fallback if no products
        if not unique:
            keep_re = re.compile(
                r'((?:Rs\.?|USD|EUR|GBP|\$|€|£)\s*[\d.,]+)|add to cart|view product|textbox|button|cart|buy|price',
                re.IGNORECASE
            )
            skip_re = re.compile(r'banner|navigation|contentinfo|footer|copyright|subscribe|Category|Brands', re.IGNORECASE)
            lines = [line.strip() for line in raw.splitlines()
                     if line.strip() and not skip_re.search(line) and keep_re.search(line)]
            if lines:
                parts.append("CONTENT:\n" + "\n".join(lines))

        return parts

    def _extract_saas(self, raw: str) -> List[str]:
        """Extract CTA buttons, navigation links, and form fields for SaaS/marketing."""
        parts = []

        # Cookie banner
        cookie_buttons = re.findall(
            r'button\s+"([^"]*(?:accept|allow|agree|deny|reject)[^"]*)"\s*\[ref=(e\d+)\]',
            raw, re.IGNORECASE)
        if cookie_buttons:
            parts.append("COOKIE BANNER (dismiss first):\n" +
                        "\n".join([f"- {label} ref={ref}" for label, ref in cookie_buttons[:3]]))

        # CTA buttons
        cta_buttons = re.findall(
            r'button\s+"([^"]*(?:sign up|get started|try free|request demo|pricing)[^"]*)"\s*\[ref=(e\d+)\]',
            raw, re.IGNORECASE)
        if cta_buttons:
            parts.append("CTA BUTTONS:\n" +
                        "\n".join([f"- button \"{label}\" ref={ref}" for label, ref in cta_buttons[:5]]))

        # Navigation
        nav_links = re.findall(
            r'link\s+"([^"]*(?:home|about|features|pricing|blog|docs|help|contact)[^"]*)"\s*\[ref=(e\d+)\]',
            raw, re.IGNORECASE)
        if nav_links:
            parts.append("NAVIGATION:\n" +
                        "\n".join([f"- link \"{label}\" ref={ref}" for label, ref in nav_links[:8]]))

        # Form fields
        textboxes = re.findall(r'textbox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        selects = re.findall(r'combobox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        submit_buttons = re.findall(
            r'button\s+"([^"]*(?:submit|start|sign|get|try|send)[^"]*)"\s*\[ref=(e\d+)\]',
            raw, re.IGNORECASE)

        form_fields = []
        for label, ref in textboxes[:3]:
            form_fields.append(f"- textbox \"{label}\" ref={ref}")
        for label, ref in selects[:2]:
            form_fields.append(f"- select \"{label}\" ref={ref}")
        for label, ref in submit_buttons[:2]:
            form_fields.append(f"- submit \"{label}\" ref={ref}")

        if form_fields:
            parts.append("FORM FIELDS:\n" + "\n".join(form_fields))

        return parts

    def _extract_banking(self, raw: str) -> List[str]:
        """Extract form inputs, banking links, and action buttons."""
        parts = []

        # Form inputs
        textboxes = re.findall(r'textbox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        if textboxes:
            parts.append("FORM INPUTS:\n" +
                        "\n".join([f"- input \"{label}\" ref={ref}" for label, ref in textboxes[:5]]))

        # Banking links
        banking_links = re.findall(r'link\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        banking_patterns = re.compile(
            r'transfer|accounts|account activity|statements|bill pay|payments|loans|cards|deposits|withdrawals|login|logout',
            re.IGNORECASE
        )
        filtered_links = [f"- link \"{label}\" ref={ref}"
                         for label, ref in banking_links
                         if banking_patterns.search(label)]
        if filtered_links:
            parts.append("BANKING ACTIONS:\n" + "\n".join(filtered_links[:8]))

        # Action buttons
        buttons = re.findall(r'button\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        if buttons:
            parts.append("ACTIONS:\n" +
                        "\n".join([f"- button \"{label}\" ref={ref}" for label, ref in buttons[:4]]))

        return parts

    def _extract_booking(self, raw: str) -> List[str]:
        """Extract Booking.com-specific actionable elements."""
        parts = []

        # Regex patterns
        skip_label_re = re.compile(
            r"tarifs|langue|devise|adultes|enfant|chambre|date d'arriv|date de départ|effacer|accéder au contenu|connexion|s'inscrire",
            re.IGNORECASE
        )
        promo_re = re.compile(r"offres|deal|promotion|promo|économies", re.IGNORECASE)
        search_input_re = re.compile(r"où allez-vous|destination|where are you going|search|ville|city", re.IGNORECASE)
        hotel_link_re = re.compile(r"hotel|appartement|studio|auberge|hostel|résidence|suite", re.IGNORECASE)
        booking_cta_re = re.compile(r"voir les disponibilit|je réserve|réserver|sélectionner|select room|availability", re.IGNORECASE)
        calendar_day_re = re.compile(r"\b(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)\b", re.IGNORECASE)
        date_flex_re = re.compile(r"inclure les dates|flexible|plus ou moins|\d+\s*jour", re.IGNORECASE)
        sort_re = re.compile(r"trier par|prix : plus bas|prix croissant|prix décroissant|lowest price|cheapest", re.IGNORECASE)

        # Extract elements
        links = re.findall(r'link\s+"([^"]+)"\s*\[ref=(e\d+)\]', raw)
        buttons = re.findall(r'button\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        textboxes = re.findall(r'textbox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        comboboxes = re.findall(r'combobox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        searchboxes = re.findall(r'searchbox\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        generics = re.findall(r'generic\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)

        promo_links, sort_controls, search_form, date_picker, date_flex, hotel_links, ctas = [], [], [], [], [], [], []

        # Search form
        for label, ref in textboxes + comboboxes + searchboxes + generics:
            s = (label or "").strip()
            if search_input_re.search(s):
                search_form.append(f'- search input "{s}" ref={ref}')

        # Buttons
        for label, ref in buttons:
            s = (label or "").strip()
            if not s:
                continue
            if date_flex_re.search(s):
                date_flex.append(f'- date flexibility "{s}" ref={ref}')
            elif calendar_day_re.search(s):
                date_picker.append(f'- calendar day "{s}" ref={ref}')
            elif re.search(r"rechercher|search", s, re.IGNORECASE):
                search_form.append(f'- search button "{s}" ref={ref}')

        # Links
        for label, ref in links:
            s = (label or "").strip()
            if not s or skip_label_re.search(s):
                continue
            if calendar_day_re.search(s):
                date_picker.append(f'- calendar day "{s}" ref={ref}')
            elif promo_re.search(s):
                promo_links.append(f"- promo link \"{s}\" ref={ref}")
            elif sort_re.search(s):
                sort_controls.append(f"- sort link \"{s}\" ref={ref}")
            elif hotel_link_re.search(s):
                hotel_links.append(f"- hotel link \"{s}\" ref={ref}")
            elif booking_cta_re.search(s):
                ctas.append(f"- cta link \"{s}\" ref={ref}")

        # More button categorization
        for label, ref in buttons:
            s = (label or "").strip()
            if not s or skip_label_re.search(s):
                continue
            if promo_re.search(s):
                promo_links.append(f"- promo button \"{s}\" ref={ref}")
            elif sort_re.search(s):
                sort_controls.append(f"- sort button \"{s}\" ref={ref}")
            elif booking_cta_re.search(s):
                ctas.append(f"- cta button \"{s}\" ref={ref}")

        # Build parts
        if promo_links:
            parts.append("PROMO DEALS:\n" + "\n".join(list(dict.fromkeys(promo_links))[:10]))
        if search_form:
            parts.append("SEARCH FORM:\n" + "\n".join(list(dict.fromkeys(search_form))[:8]))
        if date_picker:
            parts.append("DATE PICKER (use these refs for check-in/check-out):\n" +
                        "\n".join(list(dict.fromkeys(date_picker))[:20]))
        if date_flex:
            parts.append("DATE FLEXIBILITY CONTROLS:\n" + "\n".join(list(dict.fromkeys(date_flex))[:8]))
        if sort_controls:
            parts.append("SORT CONTROLS:\n" + "\n".join(list(dict.fromkeys(sort_controls))[:8]))
        if hotel_links:
            parts.append("HOTELS:\n" + "\n".join(list(dict.fromkeys(hotel_links))[:15]))
        if ctas:
            parts.append("BOOKING CTAS:\n" + "\n".join(list(dict.fromkeys(ctas))[:12]))

        # Fallback
        if not hotel_links and not ctas and not promo_links:
            fallback = [f"- link \"{label}\" ref={ref}"
                       for label, ref in links
                       if (label or "").strip() and not skip_label_re.search(label)]
            if fallback:
                parts.append("LINKS:\n" + "\n".join(fallback[:20]))

        return parts

    def _extract_generic(self, raw: str) -> List[str]:
        """Generic fallback extraction for unknown site types."""
        parts = []

        # Cookie banner
        cookie_buttons = re.findall(
            r'button\s+"([^"]*(?:accept|allow|agree|deny|reject)[^"]*)"\s*\[ref=(e\d+)\]',
            raw, re.IGNORECASE)
        if cookie_buttons:
            parts.append("COOKIE BANNER (dismiss first):\n" +
                        "\n".join([f"- {label} ref={ref}" for label, ref in cookie_buttons[:3]]))

        # Buttons, links, and generic form controls
        buttons = re.findall(r'button\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)
        links = re.findall(r'link\s+"([^"]+)"\s*\[ref=(e\d+)\]', raw)
        def _extract_form_controls(item_type: str) -> List[tuple[str, str, str]]:
            controls: List[tuple[str, str, str]] = []
            lines = raw.splitlines()
            pattern = re.compile(rf'{item_type}\s+"([^"]*)"[^\n]*?\[ref=(e\d+)\](?::\s*(.*))?', re.IGNORECASE)
            seen_refs = set()

            for idx, line in enumerate(lines):
                match = pattern.search(line)
                if not match:
                    continue

                base_indent = len(line) - len(line.lstrip())
                label = " ".join(str(match.group(1) or "").split()).strip()
                ref = str(match.group(2) or "").strip()
                inline_value = " ".join(str(match.group(3) or "").split()).strip()
                value = inline_value if inline_value and inline_value != "|" else ""

                for child_line in lines[idx + 1:idx + 5]:
                    child_indent = len(child_line) - len(child_line.lstrip())
                    if child_indent <= base_indent:
                        break
                    stripped = child_line.strip()
                    if not stripped.startswith("-"):
                        break
                    value_match = re.match(r'-\s+/?(?:text|value):\s*(.+)$', stripped, flags=re.IGNORECASE)
                    generic_match = re.match(r'-\s+generic:\s*(.+)$', stripped, flags=re.IGNORECASE)
                    if value_match:
                        value = " ".join(value_match.group(1).split()).strip()
                        break
                    if generic_match:
                        candidate_value = " ".join(generic_match.group(1).split()).strip()
                        if candidate_value and candidate_value not in {"*", "|"}:
                            value = candidate_value
                            break

                if ref and ref not in seen_refs:
                    controls.append((label, ref, value))
                    seen_refs.add(ref)

            return controls

        textboxes = _extract_form_controls("textbox")
        comboboxes = _extract_form_controls("combobox")
        textareas = _extract_form_controls("textarea")
        options = re.findall(r'(?:option|menuitem|listitem)\s+"([^"]*)".*?\[ref=(e\d+)\]', raw)

        # Filter sticky header noise
        sticky_noise_re = re.compile(
            r"tarifs|langue|devise|adultes|enfant|chambre|date d'arriv|date de départ|effacer|accéder au contenu|connexion|s'inscrire",
            re.IGNORECASE
        )

        filtered_buttons = [(l, r) for l, r in buttons if l and not sticky_noise_re.search(l)]
        filtered_links = [(l, r) for l, r in links if l and not sticky_noise_re.search(l)]
        filtered_textboxes = [(l, r, v) for l, r, v in textboxes if not sticky_noise_re.search(l or "")]
        filtered_comboboxes = [(l, r, v) for l, r, v in comboboxes if not sticky_noise_re.search(l or "")]
        filtered_textareas = [(l, r, v) for l, r, v in textareas if not sticky_noise_re.search(l or "")]

        def _prioritize_form_controls(items: List[tuple[str, str, str]]) -> List[tuple[str, str, str]]:
            form_hint_re = re.compile(
                r"name|description|type|status|frequency|email|password|phone|address|title|search|select|choose",
                re.IGNORECASE,
            )
            def _score(item: tuple[str, str, str]) -> tuple[int, int, str]:
                label = (item[0] or "").strip()
                label_lower = label.lower()
                required_rank = 0 if "*" in label else 1
                noise_rank = 1 if label_lower.startswith(("filter ", "search ")) else 0
                hint_rank = 0 if form_hint_re.search(label) else 1
                return (required_rank, noise_rank, hint_rank, label_lower)

            return sorted(items, key=_score)

        def _format_form_control(item_type: str, label: str, ref: str, value: str = "") -> str:
            cleaned_value = " ".join(str(value or "").split()).strip()
            if "password" in (label or "").lower() and cleaned_value:
                cleaned_value = "<redacted>"
            if len(cleaned_value) > 120:
                cleaned_value = cleaned_value[:117] + "..."
            value_part = f' value="{cleaned_value.replace(chr(34), chr(39))}"' if cleaned_value else ""
            return f"- {item_type} \"{label}\" ref={ref}{value_part}"

        def _extract_grid_rows(limit: int = 5) -> List[str]:
            rows: List[str] = []
            lines = raw.splitlines()
            row_pattern = re.compile(
                r'(?:row|tr)\s+"?([^"\[]*)"?[^\n]*(?:\[ref=e\d+\]|ref=e\d+)?',
                re.IGNORECASE,
            )
            child_pattern = re.compile(
                r'(?:gridcell|cell|button|link|menuitem)\s+"([^"]+)"[^\n]*(?:\[ref=(e\d+)\]|ref=(e\d+))?',
                re.IGNORECASE,
            )
            for idx, line in enumerate(lines):
                if len(rows) >= limit:
                    break
                row_match = row_pattern.search(line)
                if not row_match:
                    continue
                base_indent = len(line) - len(line.lstrip())
                cells: List[str] = []
                row_label = " ".join(str(row_match.group(1) or "").split()).strip()
                if row_label and row_label.lower() not in {"row", "table row"}:
                    cells.append(row_label[:140])
                for child_line in lines[idx + 1: idx + 20]:
                    child_indent = len(child_line) - len(child_line.lstrip())
                    if child_indent <= base_indent:
                        break
                    child_match = child_pattern.search(child_line)
                    if not child_match:
                        continue
                    label = " ".join(str(child_match.group(1) or "").split()).strip()
                    ref = child_match.group(2) or child_match.group(3) or ""
                    if not label:
                        continue
                    suffix = f" ref={ref}" if ref and re.search(r"\b(view|details?|edit|open)\b", label, re.IGNORECASE) else ""
                    entry = f"{label[:120]}{suffix}"
                    if entry not in cells:
                        cells.append(entry)
                row_text = " | ".join(cells)
                if row_text and row_text not in rows:
                    rows.append(row_text)
            return rows

        if filtered_buttons:
            parts.append("BUTTONS:\n" + "\n".join([f"- {label} ref={ref}" for label, ref in filtered_buttons[:10]]))
        if filtered_links:
            parts.append("LINKS:\n" + "\n".join([f"- {label} ref={ref}" for label, ref in filtered_links[:12]]))

        form_controls = []
        for label, ref, value in _prioritize_form_controls(filtered_textboxes)[:8]:
            form_controls.append(_format_form_control("textbox", label, ref, value))
        for label, ref, value in _prioritize_form_controls(filtered_textareas)[:4]:
            form_controls.append(_format_form_control("textarea", label, ref, value))
        for label, ref, value in _prioritize_form_controls(filtered_comboboxes)[:8]:
            form_controls.append(_format_form_control("combobox", label, ref, value))

        if form_controls:
            parts.append("FORM CONTROLS:\n" + "\n".join(form_controls))

        grid_rows = _extract_grid_rows()
        if grid_rows:
            parts.append("DATA GRID ROWS:\n" + "\n".join(f"- {row}" for row in grid_rows))

        visible_options = []
        for label, ref in options[:12]:
            cleaned = (label or "").strip()
            if cleaned:
                visible_options.append(f"- option \"{cleaned}\" ref={ref}")
        if visible_options:
            parts.append("VISIBLE OPTIONS:\n" + "\n".join(visible_options))

        return parts


# Keep existing functions for backward compatibility


async def extract_page_content(page, content_limit: int = 1500) -> Dict[str, Any]:
   
    
    try:
        # Get basic page info
        url = page.url
        title = await page.title()
        
        # Extract clickable elements (buttons, links)
        clickables = await _extract_clickables(page)
        
        # Extract form inputs
        inputs = await _extract_inputs(page)
        
        # Extract main text content
        text_content = await _extract_text_content(page, content_limit)
        
        # Extract any visible error messages
        errors = await _extract_errors(page)
        
        # Extract product info if present
        products = await _extract_products(page)
        
        # Extract scroll position
        scroll_position = await _extract_scroll_position(page)
        
        # Extract navigation state (back/forward availability)
        nav_state = await _extract_nav_state(page)
        
        # Extract current category
        category = await _extract_category(page)
        
        # Extract visible modal/popup content (e.g. cart confirmation)
        modal = await _extract_modal(page)
        
        return {
            "url": url,
            "title": title,
            "clickables": clickables,
            "inputs": inputs,
            "text_content": text_content,
            "errors": errors,
            "products": products,
            "scroll_position": scroll_position,
            "nav_state": nav_state,
            "category": category,
            "modal": modal
        }
        
    except Exception as e:
        # Fallback to simple extraction
        return {
            "url": page.url,
            "title": "",
            "text_content": await page.inner_text("body")[:content_limit] if await page.inner_text("body") else "",
            "error": str(e)
        }


async def _extract_clickables(page, limit: int = 20) -> List[Dict[str, str]]:
    """Extract visible buttons and links."""
    clickables = []
    
    try:
        # Extract buttons
        buttons = await page.query_selector_all("button:visible, [role='button']:visible")
        for btn in buttons[:limit // 2]:
            text = await btn.inner_text()
            if text and text.strip():
                clickables.append({
                    "type": "button",
                    "text": text.strip()[:50]
                })
        
        # Extract important links
        links = await page.query_selector_all("a:visible")
        for link in links[:limit // 2]:
            text = await link.inner_text()
            href = await link.get_attribute("href")
            if text and text.strip() and href:
                clickables.append({
                    "type": "link",
                    "text": text.strip()[:50],
                    "href": href[:100] if href else ""
                })
    except:
        pass
    
    return clickables[:limit]


async def _extract_inputs(page, limit: int = 10) -> List[Dict[str, str]]:
    """Extract form inputs."""
    inputs = []
    
    try:
        input_elements = await page.query_selector_all("input:visible, textarea:visible, select:visible")
        for inp in input_elements[:limit]:
            input_type = await inp.get_attribute("type") or "text"
            name = await inp.get_attribute("name") or ""
            placeholder = await inp.get_attribute("placeholder") or ""
            
            inputs.append({
                "type": input_type,
                "name": name,
                "placeholder": placeholder
            })
    except:
        pass
    
    return inputs


async def _extract_text_content(page, limit: int = 1500) -> str:
    """Extract main text content."""
    try:
        # Try to get main content areas first
        selectors = ["main", "article", "#content", ".content", "[role='main']", "body"]
        
        for selector in selectors:
            try:
                element = await page.query_selector(selector)
                if element:
                    text = await element.inner_text()
                    if text and len(text.strip()) > 100:
                        # Clean up whitespace
                        lines = [line.strip() for line in text.split('\n') if line.strip()]
                        cleaned = '\n'.join(lines)
                        return cleaned[:limit]
            except:
                continue
        
        # Fallback to body
        text = await page.inner_text("body")
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        cleaned = '\n'.join(lines)
        return cleaned[:limit]
        
    except:
        return ""


async def _extract_errors(page) -> List[str]:
    """Extract visible error messages."""
    errors = []
    
    try:
        # Common error selectors
        error_selectors = [
            ".error", ".error-message", "[role='alert']",
            ".alert-danger", ".alert-error", ".notification-error",
            "#error", ".form-error", ".validation-error"
        ]
        
        for selector in error_selectors:
            try:
                elements = await page.query_selector_all(f"{selector}:visible")
                for el in elements:
                    text = await el.inner_text()
                    if text and text.strip():
                        errors.append(text.strip()[:200])
            except:
                continue
    except:
        pass
    
    return errors[:5]


async def _extract_products(page, limit: int = 50) -> List[Dict[str, str]]:
    """Extract product information and tag each Add-to-cart button with a unique id."""
    products = []
    
    try:
        # Common product container selectors (order matters: most specific first)
        product_selectors = [
            ".product-image-wrapper",
            ".single-products",
            ".features_items .col-sm-4",
            ".product", ".product-card", ".product-item",
            "[data-product]", ".item", ".card"
        ]

        for selector in product_selectors:
            try:
                elements = await page.query_selector_all(f"{selector}:visible")
                if elements:
                    idx = 0
                    for el in elements[:limit]:
                        # Try to get name from <p> inside .productinfo, then fallback to first line
                        name = ""
                        price = ""
                        try:
                            name_el = await el.query_selector(".productinfo p, .product-name, h4, h5")
                            if name_el:
                                name = (await name_el.inner_text()).strip()[:100]
                            price_el = await el.query_selector(".productinfo h2, .product-price, .price")
                            if price_el:
                                price = (await price_el.inner_text()).strip()[:50]
                        except:
                            pass

                        # Fallback: parse inner_text lines
                        if not name:
                            text = await el.inner_text()
                            if text:
                                lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
                                for line in lines:
                                    if not any(c in line for c in ["$", "\u20ac", "TND", "DT", "Rs"]) and len(line) > 2:
                                        name = line[:100]
                                        break
                        if not price:
                            text = await el.inner_text()
                            if text:
                                for line in text.strip().split("\n"):
                                    if any(c in line for c in ["$", "\u20ac", "TND", "DT", "Rs"]):
                                        price = line.strip()[:50]
                                        break

                        if name:
                            idx += 1
                            btn_id = f"add-to-cart-{idx}"
                            # Extract detail link (View Product / product details)
                            detail_link = ""
                            try:
                                detail_el = await el.query_selector(
                                    "a[href*='product_details'], a:has-text('View Product')"
                                )
                                if detail_el:
                                    href = await detail_el.get_attribute("href")
                                    if href:
                                        detail_link = href if href.startswith("/") else f"/{href}"
                            except:
                                pass
                            # Tag the first "Add to cart" style button inside this product
                            btn = await el.query_selector(
                                "a.add-to-cart, a[data-product-id], "
                                "button.add-to-cart, [class*='add-to-cart'], "
                                "button, a.btn, "
                                "a[href*='add_to_cart'], input[type='submit']"
                            )
                            if btn:
                                await btn.evaluate(
                                    '(el, id) => el.setAttribute("data-btn-id", id)',
                                    btn_id
                                )
                            products.append({
                                "name": name,
                                "price": price,
                                "btn_id": btn_id,
                                "detail": detail_link
                            })
                    if products:
                        break
            except:
                continue
    except:
        pass

    return products[:limit]


async def _extract_scroll_position(page) -> str:
    """Determine current scroll position: top, middle, or bottom."""
    try:
        position = await page.evaluate("""
            () => {
                const scrollTop = window.scrollY || document.documentElement.scrollTop;
                const scrollHeight = document.documentElement.scrollHeight;
                const clientHeight = document.documentElement.clientHeight;
                if (scrollHeight <= clientHeight) return 'top';
                const ratio = scrollTop / (scrollHeight - clientHeight);
                if (ratio < 0.15) return 'top';
                if (ratio > 0.85) return 'bottom';
                return 'middle';
            }
        """)
        return position
    except:
        return "unknown"


async def _extract_nav_state(page) -> Dict[str, bool]:
    """Check if browser back/forward navigation is available."""
    try:
        can_go_back = await page.evaluate("() => window.history.length > 1")
        return {
            "back_available": bool(can_go_back),
            "forward_available": False  # conservative default
        }
    except:
        return {"back_available": False, "forward_available": False}


async def _extract_modal(page) -> str:
    """Detect visible modal/popup overlays and return their text content.

    This is critical for sites like automationexercise.com where
    clicking 'Add to cart' opens a Bootstrap modal confirmation
    (e.g. 'Your product has been added to cart!  Continue Shopping | View Cart').

    Also checks for feedback stored by execute_action (page._cart_feedback)
    after auto-dismissing the modal, so the agent still gets confirmation
    even if the modal was already closed.
    """
    # 1) Check stored feedback from execute_action (modal already dismissed)
    try:
        feedback = getattr(page, '_cart_feedback', None)
        if feedback:
            # Clear it so we don't report it twice
            page._cart_feedback = None
            return feedback
    except:
        pass

    # 2) Check for a currently-visible modal or overlay
    try:
        modal_text = await page.evaluate("""
            () => {
                const isVisible = (el) => {
                    if (!el) return false;
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    return style && style.display !== 'none' && style.visibility !== 'hidden' && style.opacity !== '0' && rect.width > 0 && rect.height > 0;
                };

                // automationexercise.com specific: #cartModal
                const cartModal = document.querySelector('#cartModal');
                if (cartModal && isVisible(cartModal)) {
                    const body = cartModal.querySelector('.modal-body') || cartModal;
                    return body.innerText.trim();
                }

                const selectors = [
                    '.modal.show', '.modal.in', '.modal[style*="display: block"]',
                    '[role="dialog"]', '[role="alertdialog"]', '[aria-modal="true"]',
                    '.popup', '.popup.show', '.dialog', '.dialog.show', '.overlay', '.drawer', '.sheet',
                    '[class*="modal"]', '[class*="dialog"]', '[class*="popup"]', '[class*="overlay"]', '[class*="backdrop"]'
                ];

                const visibleCandidates = [];
                for (const selector of selectors) {
                    document.querySelectorAll(selector).forEach(el => {
                        if (isVisible(el)) visibleCandidates.push(el);
                    });
                }

                if (!visibleCandidates.length) {
                    const fixedLayers = Array.from(document.querySelectorAll('body *')).filter(el => {
                        if (!isVisible(el)) return false;
                        const style = window.getComputedStyle(el);
                        const position = style.position;
                        const zIndex = parseInt(style.zIndex || '0', 10);
                        const text = (el.innerText || '').trim();
                        return text && (position === 'fixed' || position === 'sticky' || zIndex >= 1000);
                    });
                    visibleCandidates.push(...fixedLayers.slice(0, 5));
                }

                const modal = visibleCandidates.sort((a, b) => {
                    const aRect = a.getBoundingClientRect();
                    const bRect = b.getBoundingClientRect();
                    const aArea = aRect.width * aRect.height;
                    const bArea = bRect.width * bRect.height;
                    return bArea - aArea;
                })[0];

                if (modal) {
                    const body = modal.querySelector('.modal-body, .modal-content, [role="document"]') || modal;
                    const text = (body.innerText || body.textContent || '').trim();
                    if (text) {
                        return text;
                    }
                    const closeLabel = modal.querySelector('button[aria-label*="close" i], [data-dismiss="modal"], .close, [class*="close"]');
                    if (closeLabel) {
                        return 'Popup overlay visible with close control';
                    }
                    return 'Popup overlay visible';
                }
                return '';
            }
        """)
        return modal_text if modal_text else ""
    except:
        return ""


async def _extract_category(page) -> str:
    """Extract current category from breadcrumb or active sidebar link."""
    try:
        # Try breadcrumb first
        breadcrumb_sels = [
            ".breadcrumb", ".breadcrumbs", "[aria-label='breadcrumb']",
            ".panel-group .panel-title a.active",
            ".left-sidebar .panel-body a[style*='color']"
        ]
        for sel in breadcrumb_sels:
            try:
                el = await page.query_selector(sel)
                if el:
                    text = (await el.inner_text()).strip()
                    if text and len(text) < 100:
                        return text
            except:
                continue

        # Try active category in sidebar
        try:
            active_cats = await page.query_selector_all(".panel-body ul li a")
            for a in active_cats:
                style = await a.get_attribute("style") or ""
                if "color" in style or "bold" in style:
                    parent_panel = await a.evaluate(
                        '(el) => el.closest(".panel")?.querySelector(".panel-title a")?.textContent || ""'
                    )
                    cat_text = (await a.inner_text()).strip()
                    if parent_panel and cat_text:
                        return f"{parent_panel.strip()} > {cat_text}"
        except:
            pass

        # Fallback: check page title for category hints
        title = await page.title()
        if title:
            for keyword in ["Tops", "Dress", "Saree", "Tshirt", "Jeans", "Men", "Women", "Kids"]:
                if keyword.lower() in title.lower():
                    return keyword

        return ""
    except:
        return ""


def format_for_llm(extracted: Dict[str, Any]) -> str:
    """
    Format extracted page content for LLM consumption.
    
    Format exact demandé:
    CLICKABLES: Products | Cart | Login | Search
    INPUTS: search_input (placeholder: Search Products)
    PRODUCTS: Blue Top - 500 TND | Men Tshirt - 400 TND
    ERRORS: aucune
    
    Args:
        extracted: Dictionary from extract_page_content()
        
    Returns:
        Formatted string for LLM prompt
    """
    parts = []
    
    # URL and title
    parts.append(f"URL: {extracted.get('url', 'Unknown')}")
    if extracted.get('title'):
        parts.append(f"Page Title: {extracted['title']}")
    
    # NAVIGATION state
    nav = extracted.get('nav_state', {})
    back = nav.get('back_available', False)
    forward = nav.get('forward_available', False)
    parts.append(f"\nNAVIGATION: back_available={back} | forward_available={forward}")

    # SCROLL position
    scroll_pos = extracted.get('scroll_position', 'unknown')
    parts.append(f"SCROLL: position={scroll_pos}")

    # CURRENT_CATEGORY
    category = extracted.get('category', '')
    if category:
        parts.append(f"CURRENT_CATEGORY: {category}")
    
    # CLICKABLES - format: Products | Cart | Login
    if extracted.get('clickables'):
        clickable_texts = [item['text'] for item in extracted['clickables'][:15] if item.get('text')]
        parts.append(f"\nCLICKABLES: {' | '.join(clickable_texts)}")
    else:
        parts.append("\nCLICKABLES: aucun")
    
    # INPUTS - format: search_input (placeholder: Search Products)
    if extracted.get('inputs'):
        input_descs = []
        for inp in extracted['inputs'][:5]:
            name = inp.get('name', inp.get('type', 'input'))
            placeholder = inp.get('placeholder', '')
            if placeholder:
                input_descs.append(f"{name} (placeholder: {placeholder})")
            else:
                input_descs.append(name)
        parts.append(f"INPUTS: {' | '.join(input_descs)}")
    else:
        parts.append("INPUTS: aucun")
    
    # PRODUCTS - indexed list with unique btn ids and detail links
    if extracted.get('products'):
        parts.append("PRODUCTS:")
        for i, prod in enumerate(extracted['products'], 1):
            price_str = f" - {prod['price']}" if prod.get('price') else ""
            btn_id = prod.get('btn_id', f'add-to-cart-{i}')
            line = f"  [{i}] {prod['name']}{price_str} - btn: {btn_id}"
            if prod.get('detail'):
                line += f"\n       → To see details: Action=navigate Target={prod['detail']}"
            parts.append(line)
    else:
        parts.append("PRODUCTS: aucun visible")
    
    # MODAL / POPUP OVERLAY (e.g. cart confirmation)
    modal = extracted.get('modal', '')
    if modal:
        parts.append(f"\nMODAL_POPUP: {modal}")

    # ERRORS
    if extracted.get('errors'):
        parts.append(f"ERRORS: {' | '.join(extracted['errors'])}")
    else:
        parts.append("ERRORS: aucune")
    
    # Main content (optional, shorter)
    if extracted.get('text_content'):
        content = extracted['text_content'][:500]
        parts.append(f"\nPAGE CONTENT:\n{content}")
    
    return '\n'.join(parts)
