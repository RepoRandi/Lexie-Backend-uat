"""
SAL Style Guide 2021 — Build citation from structured fields.
Server-side implementation; used by /build-citation-preview endpoint.
"""

import re
from datetime import datetime
from typing import Any, Optional


def _normalize_field_value(key: str, value: Any) -> str:
    """Normalize a field value for display. AI may return authors as array."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        if key == "authors":
            return " & ".join(
                str(x) if isinstance(x, str) else str(x) for x in value
            )
        return ", ".join(str(x) if isinstance(x, str) else str(x) for x in value)
    if isinstance(value, dict):
        return ""
    return str(value).strip()


def _val(fields: dict, key: str) -> str:
    """Get trimmed string value from fields, normalizing arrays/objects."""
    v = fields.get(key)
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (list, dict)):
        normalized = _normalize_field_value(key, v)
        return normalized.strip() if normalized else ""
    return str(v).strip() or ""


def _ensure_ends_with_period(s: str) -> str:
    """Ensure citation ends with a full stop (footnote/bibliography style)."""
    if not s or not isinstance(s, str):
        return s
    t = s.strip()
    if not t:
        return s
    if t.endswith("."):
        return s
    return t + "."


def _format_current_date() -> str:
    """Format current date for citation (SAL style: day month year)."""
    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    d = datetime.now()
    return f"{d.day} {months[d.month - 1]} {d.year}"


def _is_journal_page_range_string(s: str) -> bool:
    """True if pinpoint looks like a page range (pp) vs single page / para-style ref (p)."""
    t = (s or "").strip()
    if re.search(r"\d+\s*[–—]\s*\d+", t):
        return True
    if re.search(r"\d+\s+to\s+\d+", t, re.I):
        return True
    if re.match(r"^\d+\s*,\s*\d", t):
        return True
    m = re.match(r"^(\d+)\s*-\s*(\d+)$", t)
    if m:
        a, b = m.group(1), m.group(2)
        if len(a) <= 2 and len(b) >= 3 and b.startswith("0"):
            return False
        if len(a) <= 2 and len(b) <= 2:
            return True
        return True
    return False


def _format_journal_article_page_pinpoint(pinpoint: str) -> str:
    """
    Journal page pinpoints: ' at p X' or ' at pp X'. Case law omits p/pp (handled elsewhere).
    Strips leading 'at' / 'p' / 'pp' if the user pasted a fragment.
    """
    if not pinpoint or not str(pinpoint).strip():
        return ""
    s = str(pinpoint).strip()
    s = re.sub(r"^at\s+", "", s, flags=re.I)
    if re.match(r"^pp\.?\s+", s, re.I):
        s = re.sub(r"^pp\.?\s+", "", s, flags=re.I).strip()
        return f" at pp {s}"
    if re.match(r"^p\.?\s+", s, re.I):
        s = re.sub(r"^p\.?\s+", "", s, flags=re.I).strip()
        return f" at pp {s}" if _is_journal_page_range_string(s) else f" at p {s}"
    return f" at pp {s}" if _is_journal_page_range_string(s) else f" at p {s}"


def build_citation_from_fields(
    citation_type: str,
    fields: Optional[dict] = None,
    include_electronic_access: bool = True,
) -> str:
    """
    Build a formatted citation string from type and structured fields.
    Follows SAL Style Guide 2021.

    Args:
        citation_type: One of case, legislation, government_publication,
            book, article, unpublished, international.
        fields: Dict of field key -> value (strings, arrays normalized).
        include_electronic_access: Whether to add URL/accessed date for articles.

    Returns:
        Formatted citation string ending with a full stop.
    """
    f = fields or {}
    val = lambda k: _val(f, k)
    placeholder = lambda hint: f"[FILL IN – {hint}]"
    req = lambda k, hint: val(k) or placeholder(hint)

    if citation_type == "case":
        name = req("caseName", "case name")
        year = req("year", "year")
        bracket = f"({year})" if val("yearBracket") == "round" else f"[{year}]"
        vol = val("volume")
        report = req("lawReport", "law report")
        page = req("firstPage", "first page")
        cite = f"{name} {bracket}"
        if vol:
            cite += f" {vol}"
        cite += f" {report} {page}"
        if val("pinpointValue"):
            cite += f" at [{val('pinpointValue')}]" if val("pinpointType") == "paragraph" else f" at {val('pinpointValue')}"
        if val("court"):
            cite += f" ({val('court')})"
        return _ensure_ends_with_period(cite)

    if citation_type == "legislation":
        title = req("title", "short title")
        cit_type = val("citationType")
        cap = val("capOrAct")
        year = val("year")
        rev_ed = val("revEdYear")
        pin = val("pinpoint")
        juris = val("jurisdiction")
        cite = title

        if cit_type == "revised_pre2021":
            cite += f" ({cap or placeholder('Cap number')}, {rev_ed or placeholder('Rev Ed year')} Rev Ed)"
        elif cit_type == "revised_post2021":
            cite += f" {year or placeholder('enactment year')} ({rev_ed or placeholder('Rev Ed year')} Rev Ed)"
        elif cit_type == "unrevised":
            cite += f" {year or placeholder('year')} ({cap or placeholder('Act number')})"
        elif cit_type == "constitution":
            cite = f"Constitution of the Republic of Singapore ({rev_ed or '1985 Rev Ed, 1999 Reprint'})"
        elif cit_type == "subsidiary":
            cite += f" ({cap or placeholder('Cap number, SubLeg ref')}, {rev_ed or placeholder('Rev Ed year')} Rev Ed)"
        elif cit_type == "bill":
            cite += f" Bill (Bill {cap or placeholder('No X/Year')})"
        elif cit_type == "foreign":
            if year:
                cite += f" {year}"
            if juris:
                cite += f" ({juris})"
        else:
            if cap:
                cite += f" ({cap})"
            if year:
                cite += f" {year}"

        if cit_type != "foreign" and pin:
            cite += f" {pin}"
        if cit_type == "foreign" and pin:
            cite += f" {pin}"
        return _ensure_ends_with_period(cite)

    if citation_type == "government_publication":
        pub_type = val("pubType")
        if pub_type == "debate":
            title = req("title", "Singapore Parliamentary Debates, Official Report")
            date = req("date", "date")
            vol = val("volume")
            col = val("column")
            speaker = val("speaker")
            position = val("position")
            cite = f"{title} ({date})"
            if vol:
                cite += f" vol {vol}"
            if col:
                use_cols = "–" in col or "-" in col
                cite += f" at col{'s' if use_cols else ''} {col}"
            if speaker:
                cite += f" ({speaker}"
                if position:
                    cite += f", {position}"
                cite += ")"
            return _ensure_ends_with_period(cite)
        # paper
        title = req("title", "title")
        date = req("date", "date")
        pin = val("pinpoint")
        chairman = val("chairman")
        cite = f"{title} ({date})"
        if pin:
            cite += f" at {pin}"
        if chairman:
            cite += f" (Chairman: {chairman})"
        return _ensure_ends_with_period(cite)

    if citation_type == "book":
        authors = val("authors")
        title = req("title", "title")
        editor = val("editor")
        publisher = req("publisher", "publisher")
        ed = val("edition")
        year = req("year", "year")
        vol = val("volume")

        cite = ""
        if authors:
            cite = f"{authors}, "
        if vol:
            cite += f"{title} {vol}"
        else:
            cite += title
        if editor:
            cite += f" ({editor})"
        pub_part = publisher
        if ed:
            pub_part += f", {ed}"
        pub_part += f", {year}"
        cite += f" ({pub_part})"
        if val("pinpointValue"):
            prefix = "para" if val("pinpointType") == "para" else "p"
            cite += f" at {prefix} {val('pinpointValue')}"
        return _ensure_ends_with_period(cite)

    if citation_type == "article":
        authors = req("authors", "author(s)")
        art_title = req("articleTitle", "article title")
        access_date = val("accessDate") or _format_current_date()

        if val("bookTitle"):
            book_title = val("bookTitle")
            editor = val("editor")
            publisher = val("publisher")
            edition = val("edition")
            year = req("year", "year")
            ch = val("chapter")
            cite = f'{authors}, "{art_title}" in {book_title}'
            if editor:
                cite += f" ({editor})"
            pub_part = publisher or placeholder("publisher")
            if edition:
                pub_part += f", {edition}"
            pub_part += f", {year}"
            cite += f" ({pub_part})"
            if ch:
                cite += f" {ch}"
            if val("pinpointValue"):
                cite += _format_journal_article_page_pinpoint(val("pinpointValue"))
            if include_electronic_access and f.get("includeElectronicAccess", True) and val("url"):
                cite += f" <{val('url')}>"
                cite += f" (accessed {access_date})"
            return _ensure_ends_with_period(cite)

        journal = req("journal", "journal")
        year = req("year", "year")
        vol = val("volume")
        page = req("firstPage", "first page")
        year_bracket = val("yearBracket")

        if year_bracket == "square" or not vol:
            year_part = f"[{year}]"
        else:
            year_part = f"({year}) {vol}"

        cite = f'{authors}, "{art_title}" {year_part} {journal} {page}'
        if val("pinpointValue"):
            cite += _format_journal_article_page_pinpoint(val("pinpointValue"))
        if include_electronic_access and f.get("includeElectronicAccess", True) and val("url"):
            cite += f" <{val('url')}>"
            cite += f" (accessed {access_date})"
        return _ensure_ends_with_period(cite)

    if citation_type == "unpublished":
        sub_type = val("subType")
        author = req("author", "author")
        title = req("title", "title")
        date = req("date", "date/year")

        if sub_type == "thesis":
            degree = val("degree") or placeholder("degree")
            institution = val("institution") or placeholder("institution")
            archived = val("archivedAt")
            cite = f"{author}, {title} ({date}) (unpublished {degree} thesis, {institution}"
            if archived:
                cite += f", archived at {archived}"
            cite += ")"
            return _ensure_ends_with_period(cite)
        if sub_type == "manuscript":
            conference = val("conference")
            cite = f'{author}, "{title}"'
            if conference:
                cite += f", {conference}"
            cite += f" ({date})"
            if val("pinpoint"):
                cite += f" {val('pinpoint')}"
            cite += " (unpublished"
            if val("archivedAt"):
                cite += f", archived at {val('archivedAt')}"
            cite += ")"
            return _ensure_ends_with_period(cite)
        if sub_type == "working_paper":
            series = val("wpSeries") or placeholder("working paper series")
            cite = f'{author}, "{title}" ({series}, {date})'
            if val("pinpoint"):
                cite += f" {val('pinpoint')}"
            return _ensure_ends_with_period(cite)
        if sub_type == "forthcoming":
            journal = val("journal") or placeholder("journal")
            vol = val("volume")
            year_part = f"({date}) {vol}" if vol else f"[{date}]"
            return _ensure_ends_with_period(f'{author}, "{title}" {year_part} {journal} [forthcoming]')
        if sub_type == "letter":
            recipient = val("recipient") or placeholder("recipient")
            return f"Letter from {author} to {recipient} ({date})"
        if sub_type == "interview":
            position = val("position")
            cite = f"Interview with {author}"
            if position:
                cite += f", {position}"
            cite += f" ({date})"
            return _ensure_ends_with_period(cite)

        cite = f"{author}, {title} ({date})"
        if val("details"):
            cite += f" ({val('details')})"
        return _ensure_ends_with_period(cite)

    if citation_type == "international":
        sub_type = val("subType")
        name = req("name", "name/title")
        date = req("date", "date")

        if sub_type == "treaty":
            series = val("series")
            pin = val("pinpoint")
            eif = val("enteredIntoForce")
            sf = val("shortForm")
            cite = f"{name} ({date})"
            if series:
                cite += f", {series}"
            if pin:
                cite += f", {pin}"
            if eif:
                cite += f" (entered into force {eif})"
            if sf:
                cite += f' ("{sf}")'
            return _ensure_ends_with_period(cite)
        if sub_type == "icj":
            parties = val("parties")
            phase = val("phase")
            page = val("page") or placeholder("page")
            pin = val("pinpoint")
            year_match = re.search(r"\d{4}", date)
            year_str = year_match.group(0) if year_match else date
            cite = name
            if parties:
                cite += f" ({parties})"
            if phase:
                cite += f" ({phase})"
            cite += f" [{year_str}] ICJ {page}"
            if pin:
                cite += f" {pin}"
            return _ensure_ends_with_period(cite)
        if sub_type == "echr":
            court = val("court") or "Eur Ct HR"
            page = val("page")
            year_match = re.search(r"\d{4}", date)
            year_str = year_match.group(0) if year_match else date
            cite = f"{name} ({year_str})"
            if val("volume"):
                cite += f" {val('volume')}"
            cite += f" {court}"
            if val("series"):
                cite += f" ({val('series')})"
            if page:
                cite += f" {page}"
            return _ensure_ends_with_period(cite)
        if sub_type == "eu_case":
            case_no = val("caseNumber") or placeholder("case number")
            page = val("page") or placeholder("page")
            year_match = re.search(r"\d{4}", date)
            year_str = year_match.group(0) if year_match else date
            return _ensure_ends_with_period(f"Case {case_no} {name} [{year_str}] ECR {page}")
        if sub_type == "un":
            body = val("body") or placeholder("UN body")
            doc_ref = val("docRef") or placeholder("doc reference")
            return _ensure_ends_with_period(f"{body}, {name}, {doc_ref} ({date})")
        if sub_type == "wto":
            complainant = val("complainant")
            wto_doc = val("wtoDoc") or placeholder("WTO doc ref")
            cite = name
            if complainant:
                cite += f" ({complainant})"
            cite += f", WTO Doc {wto_doc} (adopted {date})"
            return _ensure_ends_with_period(cite)

        cite = f"{name} ({date})"
        if val("series"):
            cite += f", {val('series')}"
        if val("pinpoint"):
            cite += f", {val('pinpoint')}"
        return _ensure_ends_with_period(cite)

    # default fallback
    fallback = " ".join(str(v) for v in f.values() if v) or placeholder("citation details")
    return _ensure_ends_with_period(fallback)
