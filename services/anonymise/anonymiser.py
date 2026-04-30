"""
Anonymisation service using Microsoft Presidio for local PII detection.
No data leaves the machine -- all processing runs locally via spaCy NER + regex.
"""

import copy
import io
import re
import logging
from typing import List, Dict, Tuple, Optional

import spacy
import mammoth
from docx import Document
from docx.oxml.ns import qn
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern
from presidio_analyzer.nlp_engine import SpacyNlpEngine, NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine

logger = logging.getLogger(__name__)

REDACTION_PLACEHOLDER = "XXXXXX-XXXXX"

SPACY_MODEL = "en_core_web_lg"

# ---------------------------------------------------------------------------
# Presidio engine singletons
# ---------------------------------------------------------------------------
_analyzer = None
_anonymizer = None


def _create_nlp_engine():
    """
    Load the spaCy model explicitly and wrap it in a Presidio NLP engine.
    This avoids Presidio's default behaviour of calling spacy.cli.download()
    when the model isn't found, which spawns subprocesses and breaks on
    Windows multiprocessing / read-only Azure filesystems.
    """
    if not spacy.util.is_package(SPACY_MODEL):
        raise RuntimeError(
            f"spaCy model '{SPACY_MODEL}' is not installed. "
            f"Run: python -m spacy download {SPACY_MODEL}"
        )
    # Enable ORGANIZATION (default Presidio config ignores it due to false positives).
    # We explicitly set labels_to_ignore without ORGANIZATION so institution names
    # (e.g. "Yong Pung How School of Law") are redacted.
    configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
        "ner_model_configuration": {
            "model_to_presidio_entity_mapping": {
                "PER": "PERSON",
                "PERSON": "PERSON",
                "NORP": "NRP",
                "FAC": "LOCATION",
                "LOC": "LOCATION",
                "GPE": "LOCATION",
                "LOCATION": "LOCATION",
                "ORG": "ORGANIZATION",
                "ORGANIZATION": "ORGANIZATION",
                "DATE": "DATE_TIME",
                "TIME": "DATE_TIME",
                "MONEY": "MONEY",
            },
            "labels_to_ignore": [
                "CARDINAL", "EVENT", "LANGUAGE", "LAW",
                "ORDINAL", "PERCENT", "PRODUCT", "QUANTITY", "WORK_OF_ART",
            ],
        },
    }
    return NlpEngineProvider(nlp_configuration=configuration).create_engine()


def _get_analyzer():
    global _analyzer
    if _analyzer is not None:
        return _analyzer

    nlp_engine = _create_nlp_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine)

    # ---- Custom recognizers for jurisdiction-specific / extra PII types ----

    sg_nric_recognizer = PatternRecognizer(
        supported_entity="SG_NRIC_FIN",
        name="Singapore NRIC/FIN Recognizer",
        patterns=[Pattern("SG_NRIC_FIN", r"\b[STFGM]\d{7}[A-Z]\b", 0.85)],
        supported_language="en",
    )

    passport_recognizer = PatternRecognizer(
        supported_entity="PASSPORT",
        name="Passport Number Recognizer",
        patterns=[
            Pattern("PASSPORT_ALPHA_NUM", r"\b[A-Z]{1,2}\d{6,9}\b", 0.6),
        ],
        supported_language="en",
    )

    iban_recognizer = PatternRecognizer(
        supported_entity="IBAN_CODE",
        name="IBAN Recognizer",
        patterns=[
            Pattern("IBAN", r"\b[A-Z]{2}\d{2}[\s]?[\dA-Z]{4}[\s]?(?:[\dA-Z]{4}[\s]?){1,7}[\dA-Z]{1,4}\b", 0.7),
        ],
        supported_language="en",
    )

    tin_recognizer = PatternRecognizer(
        supported_entity="TAX_ID",
        name="Tax Identification Number Recognizer",
        patterns=[
            Pattern("TIN_US", r"\b\d{3}-\d{2}-\d{4}\b", 0.75),
            Pattern("TIN_GENERIC", r"\b\d{2}-\d{7}\b", 0.6),
        ],
        supported_language="en",
    )

    api_key_recognizer = PatternRecognizer(
        supported_entity="API_KEY",
        name="API Key / Token Recognizer",
        patterns=[
            Pattern("SK_KEY", r"\bsk-[A-Za-z0-9]{20,}\b", 0.9),
            Pattern("BEARER", r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b", 0.8),
            Pattern("GENERIC_KEY", r"\b[A-Za-z0-9]{32,}\b", 0.3),
        ],
        supported_language="en",
    )

    gps_recognizer = PatternRecognizer(
        supported_entity="GPS_COORDINATE",
        name="GPS Coordinate Recognizer",
        patterns=[
            Pattern("GPS_DEC", r"-?\d{1,3}\.\d{4,},\s*-?\d{1,3}\.\d{4,}", 0.85),
            Pattern("GPS_DMS", r"\d{1,3}°\s?\d{1,2}['′]\s?\d{1,2}(?:\.\d+)?[\"″]?\s?[NSEW]", 0.8),
        ],
        supported_language="en",
    )

    dob_recognizer = PatternRecognizer(
        supported_entity="DATE_OF_BIRTH",
        name="Date of Birth Recognizer",
        patterns=[
            Pattern("DOB_DMY", r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b", 0.5),
            Pattern("DOB_WRITTEN", r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b", 0.6),
            Pattern("DOB_WRITTEN2", r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b", 0.6),
        ],
        supported_language="en",
    )

    sg_postal_recognizer = PatternRecognizer(
        supported_entity="SG_POSTAL_CODE",
        name="Singapore Postal Code Recognizer",
        patterns=[
            Pattern("SG_POSTAL", r"(?i)(?:singapore|S|postal\s*code)\s*\(?\d{6}\)?", 0.75),
            Pattern("SG_POSTAL_STANDALONE", r"\b\d{6}\b", 0.25),
        ],
        supported_language="en",
    )

    social_media_recognizer = PatternRecognizer(
        supported_entity="SOCIAL_MEDIA_HANDLE",
        name="Social Media Handle Recognizer",
        patterns=[
            Pattern("AT_HANDLE", r"(?<!\w)@[A-Za-z_]\w{1,30}\b", 0.6),
        ],
        supported_language="en",
    )

    driver_license_recognizer = PatternRecognizer(
        supported_entity="DRIVER_LICENSE",
        name="Driver License Recognizer",
        patterns=[
            Pattern("DL_GENERIC", r"\b[A-Z]{1,2}\d{5,8}\b", 0.3),
        ],
        supported_language="en",
    )

    bank_account_recognizer = PatternRecognizer(
        supported_entity="BANK_ACCOUNT",
        name="Bank Account Number Recognizer",
        context=["bank", "account", "a/c", "acct"],
        patterns=[
            Pattern("BANK_DASHED", r"\b\d{3,6}[-]\d{3,8}[-]\d{1,6}\b", 0.7),
            Pattern("BANK_LONG_DIGITS", r"\b\d{8,18}\b", 0.3),
            Pattern("BANK_SPACED", r"\b\d{3,4}\s\d{3,4}\s\d{3,6}\b", 0.5),
        ],
        supported_language="en",
    )

    biz_reg_recognizer = PatternRecognizer(
        supported_entity="BUSINESS_REG_NUMBER",
        name="Business / Company Registration Number Recognizer",
        context=["registration", "registered", "reg", "UEN", "company", "business", "incorporation"],
        patterns=[
            Pattern("SG_UEN_DATE", r"\b\d{8,9}[A-Z]\b", 0.6),
            Pattern("SG_UEN_LOCAL", r"\bT\d{2}[A-Z]{2}\d{4}[A-Z]\b", 0.8),
            Pattern("BIZ_REG_LONG", r"\b\d{9,12}\b", 0.4),
        ],
        supported_language="en",
    )

    # Academic year format (e.g. "2025/26", "Year 2025/26 Term 2") — often missed by default DATE_TIME.
    academic_year_recognizer = PatternRecognizer(
        supported_entity="DATE_TIME",
        name="Academic Year Recognizer",
        patterns=[
            Pattern("ACADEMIC_YEAR", r"\b(?:Year\s+)?\d{4}/\d{2}\b", 0.85),
        ],
        supported_language="en",
    )

    # Monetary amounts (S$, $, USD, etc.) so they get their own category instead of being mis-tagged as PERSON/ORG.
    money_recognizer = PatternRecognizer(
        supported_entity="MONEY",
        name="Monetary Amount Recognizer",
        patterns=[
            Pattern("SGD", r"\bS\$\s*[\d,]+(?:\.\d+)?\s*(?:m|million|k|thousand)?\b", 0.9),
            Pattern("USD_SYMBOL", r"\b(?:US\s*)?\$\s*[\d,]+(?:\.\d+)?\s*(?:m|million|k|thousand)?\b", 0.85),
            Pattern("CURRENCY_CODE", r"\b(?:USD|SGD|GBP|EUR|AUD)\s*[\d,]+(?:\.\d+)?\s*(?:m|million|k|thousand)?\b", 0.85),
            Pattern("GBP_EUR", r"\b[£€]\s*[\d,]+(?:\.\d+)?\s*(?:m|million|k|thousand)?\b", 0.85),
            Pattern("AMOUNT_WITH_COMMA", r"\b[\d,]+(?:\.\d+)?\s*(?:m|million|k|thousand)\s*(?:dollars?|SGD|USD)?\b", 0.5),
        ],
        supported_language="en",
    )

    for recognizer in [
        sg_nric_recognizer, passport_recognizer, iban_recognizer,
        tin_recognizer, api_key_recognizer, gps_recognizer,
        dob_recognizer, sg_postal_recognizer, social_media_recognizer,
        driver_license_recognizer, bank_account_recognizer,
        biz_reg_recognizer, academic_year_recognizer,
        money_recognizer,
    ]:
        analyzer.registry.add_recognizer(recognizer)

    _analyzer = analyzer
    return _analyzer


def _get_anonymizer():
    global _anonymizer
    if _anonymizer is not None:
        return _anonymizer
    _anonymizer = AnonymizerEngine()
    return _anonymizer


def warm_up():
    """
    Eagerly initialise the Presidio engines and load the spaCy model.
    Call this at application startup so the first request doesn't pay the
    ~5-10s model-loading cost, and so Azure/Docker builds fail fast if
    the model is missing.
    """
    logger.info("Anonymiser warm-up: loading spaCy model and Presidio engines...")
    _get_analyzer()
    _get_anonymizer()
    logger.info("Anonymiser warm-up complete.")


# ---------------------------------------------------------------------------
# DOCX helpers
# ---------------------------------------------------------------------------

def _strip_comments(doc: Document) -> None:
    """Remove all comments, comment ranges, and comment references from the OOXML."""
    body = doc.element.body

    tags_to_remove = [
        qn("w:commentRangeStart"),
        qn("w:commentRangeEnd"),
        qn("w:commentReference"),
    ]

    for tag in tags_to_remove:
        for elem in body.iter(tag):
            elem.getparent().remove(elem)

    # Remove the comments part itself if present
    if hasattr(doc.part, "rels"):
        rels_to_drop = []
        for rel_id, rel in doc.part.rels.items():
            if "comments" in rel.reltype.lower():
                rels_to_drop.append(rel_id)
        for rel_id in rels_to_drop:
            del doc.part.rels[rel_id]

    # Remove <w:rPr><w:rStyle w:val="CommentReference"/></w:rPr> styled runs
    for run_elem in body.iter(qn("w:r")):
        rpr = run_elem.find(qn("w:rPr"))
        if rpr is not None:
            style = rpr.find(qn("w:rStyle"))
            if style is not None and style.get(qn("w:val")) == "CommentReference":
                run_elem.getparent().remove(run_elem)


def _extract_paragraph_texts(doc: Document) -> List[Dict]:
    """
    Walk all paragraphs (including those in tables, headers, footers)
    and return a list of dicts with paragraph reference, run info, and full text.
    """
    results = []

    def _process_paragraphs(paragraphs, source="body"):
        for para in paragraphs:
            runs_info = []
            full_text_parts = []
            for run in para.runs:
                text = run.text or ""
                runs_info.append({
                    "run": run,
                    "text": text,
                    "start": len("".join(full_text_parts)),
                    "length": len(text),
                })
                full_text_parts.append(text)
            full_text = "".join(full_text_parts)
            if full_text.strip():
                results.append({
                    "paragraph": para,
                    "runs": runs_info,
                    "text": full_text,
                    "source": source,
                })

    _process_paragraphs(doc.paragraphs, "body")

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                _process_paragraphs(cell.paragraphs, "table")

    for section in doc.sections:
        for attr in ("header", "footer", "first_page_header", "first_page_footer",
                      "even_page_header", "even_page_footer"):
            hf = getattr(section, attr, None)
            if hf is not None:
                _process_paragraphs(hf.paragraphs, attr)

    return results


def _apply_replacements_to_runs(runs_info: List[Dict], replacements: List[Dict]) -> None:
    """
    Apply PII replacements to the actual Run objects.
    `replacements` is sorted descending by start so we can replace right-to-left
    without invalidating earlier offsets.
    """
    for repl in sorted(replacements, key=lambda r: r["start"], reverse=True):
        repl_start = repl["start"]
        repl_end = repl["end"]
        placeholder = repl["placeholder"]

        for ri in runs_info:
            run_start = ri["start"]
            run_end = run_start + ri["length"]
            run_obj = ri["run"]

            if run_end <= repl_start or run_start >= repl_end:
                continue

            local_start = max(0, repl_start - run_start)
            local_end = min(ri["length"], repl_end - run_start)

            original_text = run_obj.text
            if run_start <= repl_start and run_end >= repl_end:
                run_obj.text = original_text[:local_start] + placeholder + original_text[local_end:]
                placeholder = ""
            elif run_start >= repl_start and run_end <= repl_end:
                run_obj.text = placeholder
                placeholder = ""
            elif run_start < repl_start:
                run_obj.text = original_text[:local_start] + placeholder
                placeholder = ""
            else:
                run_obj.text = original_text[local_end:]


# ---------------------------------------------------------------------------
# Main anonymisation function
# ---------------------------------------------------------------------------

def anonymise_docx(
    docx_bytes: bytes,
    score_threshold: float = 0.4,
    entities_to_redact: Optional[List[str]] = None,
) -> Dict:
    """
    Anonymise a DOCX document in-memory.

    entities_to_redact: if provided, only these Presidio entity types are redacted;
        others are left as-is. If None, all detected types are redacted.

    Returns dict with:
        - anonymised_docx_bytes: bytes of the anonymised DOCX
        - entities: list of detected PII entities that were redacted
        - original_html: HTML rendering of the original document
        - anonymised_html: HTML rendering of the anonymised document
    """
    original_doc = Document(io.BytesIO(docx_bytes))

    original_stream = io.BytesIO(docx_bytes)
    style_map = "u => u\nstrike => s\nhighlight => mark\n"
    orig_html_result = mammoth.convert_to_html(original_stream, style_map=style_map)
    original_html = orig_html_result.value

    anon_doc = Document(io.BytesIO(docx_bytes))

    _strip_comments(anon_doc)

    paragraphs_info = _extract_paragraph_texts(anon_doc)

    analyzer = _get_analyzer()

    all_entities = []
    entity_id = 0

    for para_info in paragraphs_info:
        text = para_info["text"]
        if not text.strip():
            continue

        results = analyzer.analyze(
            text=text,
            language="en",
            score_threshold=score_threshold,
        )

        if not results:
            continue

        # Spans detected as MONEY: don't also report as PERSON/ORGANIZATION (avoids amounts in Names/Org tabs).
        money_spans = {(r.start, r.end) for r in results if r.entity_type == "MONEY"}
        def _is_money_span(r):
            return (r.start, r.end) in money_spans
        def _drop_if_money_dupe(r):
            if r.entity_type not in ("PERSON", "ORGANIZATION"):
                return True
            return not _is_money_span(r)

        allowed_types = None if entities_to_redact is None else set(entities_to_redact)
        replacements = []
        for result in sorted(results, key=lambda r: r.start, reverse=True):
            if not _drop_if_money_dupe(result):
                continue
            if allowed_types is not None and result.entity_type not in allowed_types:
                continue
            original_text = text[result.start:result.end]
            replacements.append({
                "start": result.start,
                "end": result.end,
                "placeholder": REDACTION_PLACEHOLDER,
            })
            all_entities.append({
                "id": entity_id,
                "entity_type": result.entity_type,
                "original_text": original_text,
                "start": result.start,
                "end": result.end,
                "score": round(result.score, 3),
                "source": para_info["source"],
            })
            entity_id += 1

        merged = _merge_overlapping(replacements)
        _apply_replacements_to_runs(para_info["runs"], merged)

    anon_stream = io.BytesIO()
    anon_doc.save(anon_stream)
    anon_bytes = anon_stream.getvalue()

    anon_html_result = mammoth.convert_to_html(io.BytesIO(anon_bytes), style_map=style_map)
    anonymised_html = anon_html_result.value

    return {
        "anonymised_docx_bytes": anon_bytes,
        "entities": all_entities,
        "original_html": original_html,
        "anonymised_html": anonymised_html,
    }


def _merge_overlapping(replacements: List[Dict]) -> List[Dict]:
    """Merge overlapping replacement spans to avoid double-replacing."""
    if not replacements:
        return []
    sorted_repls = sorted(replacements, key=lambda r: r["start"])
    merged = [sorted_repls[0].copy()]
    for r in sorted_repls[1:]:
        prev = merged[-1]
        if r["start"] <= prev["end"]:
            prev["end"] = max(prev["end"], r["end"])
        else:
            merged.append(r.copy())
    return merged
