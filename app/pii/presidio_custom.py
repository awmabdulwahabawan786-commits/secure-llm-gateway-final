"""
presidio_custom.py
Microsoft Presidio PII analysis and anonymization with custom recognizers.
Custom entities: CNIC, STUDENT_ID, API_KEY, LOCAL_PHONE, INTERNAL_ID.
Includes context-aware scoring and composite entity detection.
"""

from __future__ import annotations
import re
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try to import Presidio; degrade gracefully if not installed
# ---------------------------------------------------------------------------
try:
    from presidio_analyzer import (
        AnalyzerEngine,
        RecognizerRegistry,
        PatternRecognizer,
        Pattern,
        RecognizerResult,
    )
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not installed; PII detection will use regex fallback.")

# ---------------------------------------------------------------------------
# Custom entity patterns
# ---------------------------------------------------------------------------

# Pakistani CNIC: 13 digits with dashes (XXXXX-XXXXXXX-X)
CNIC_PATTERN = r"\b\d{5}-\d{7}-\d{1}\b"

# FAST-NU / generic student IDs: e.g. FA21-BCS-123, SP23-SE-045
STUDENT_ID_PATTERN = r"\b(FA|SP|SU|FA|FL)\d{2}-[A-Z]{2,4}-\d{2,4}\b"

# API key patterns: starts with sk-, pk-, api-, Bearer, or long hex/base64
API_KEY_PATTERN = (
    r"\b(sk-[A-Za-z0-9]{20,}|pk-[A-Za-z0-9]{20,}|api[_-]?key[=:\s]+[A-Za-z0-9_\-]{16,}"
    r"|Bearer\s+[A-Za-z0-9_\-\.]{20,}|[A-Za-z0-9]{32,}(?=\s|$))"
)

# Pakistani local phone: 03XX-XXXXXXX or +92-3XX-XXXXXXX
LOCAL_PHONE_PATTERN = r"(\+92|0)?3[0-9]{2}[-\s]?[0-9]{7}\b"

# Internal ID: e.g. EMP-00123, STU-2024-001
INTERNAL_ID_PATTERN = r"\b(EMP|STU|USR|ADM|SRV)-\d{3,7}\b"


# ---------------------------------------------------------------------------
# Context words that boost confidence
# ---------------------------------------------------------------------------
CONTEXT_MAP = {
    "CNIC":        ["cnic", "national id", "id card", "شناختی کارڈ", "identity"],
    "STUDENT_ID":  ["student id", "registration", "roll number", "reg no", "fa21", "sp23"],
    "API_KEY":     ["api key", "api_key", "token", "secret", "bearer", "authorization", "auth"],
    "LOCAL_PHONE": ["phone", "mobile", "contact", "cell", "whatsapp", "call"],
    "INTERNAL_ID": ["employee id", "emp id", "staff id", "internal id", "user id"],
    "EMAIL_ADDRESS": ["email", "e-mail", "mail to", "send to", "contact"],
    "PERSON":      ["name", "my name is", "i am", "this is"],
}

CONTEXT_BOOST = 0.15   # how much to add when context word found nearby


def _boost_score(text: str, entity_type: str, base_score: float) -> float:
    """Increase confidence if context words appear near entity."""
    lower = text.lower()
    for kw in CONTEXT_MAP.get(entity_type, []):
        if kw in lower:
            return min(1.0, base_score + CONTEXT_BOOST)
    return base_score


# ---------------------------------------------------------------------------
# Regex-only fallback (when Presidio is not installed)
# ---------------------------------------------------------------------------
FALLBACK_PATTERNS = {
    "CNIC":        re.compile(CNIC_PATTERN),
    "STUDENT_ID":  re.compile(STUDENT_ID_PATTERN, re.IGNORECASE),
    "API_KEY":     re.compile(API_KEY_PATTERN, re.IGNORECASE),
    "LOCAL_PHONE": re.compile(LOCAL_PHONE_PATTERN),
    "INTERNAL_ID": re.compile(INTERNAL_ID_PATTERN, re.IGNORECASE),
    "EMAIL_ADDRESS": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
}

PLACEHOLDER_MAP = {
    "PERSON": "<PERSON>",
    "EMAIL_ADDRESS": "<EMAIL>",
    "PHONE_NUMBER": "<PHONE>",
    "LOCAL_PHONE": "<PHONE>",
    "CNIC": "<CNIC>",
    "STUDENT_ID": "<STUDENT_ID>",
    "API_KEY": "<API_KEY>",
    "INTERNAL_ID": "<INTERNAL_ID>",
    "CREDIT_CARD": "<CREDIT_CARD>",
    "IBAN_CODE": "<IBAN>",
    "IP_ADDRESS": "<IP_ADDRESS>",
    "URL": "<URL>",
    "LOCATION": "<LOCATION>",
}


def _fallback_analyze(text: str, threshold: float = 0.60) -> List[Dict[str, Any]]:
    """Pure-regex PII detection used when Presidio is not available."""
    results = []
    for entity_type, pattern in FALLBACK_PATTERNS.items():
        for m in pattern.finditer(text):
            raw_score = 0.75
            score = _boost_score(text, entity_type, raw_score)
            if score >= threshold:
                results.append({
                    "type": entity_type,
                    "text": m.group(),
                    "start": m.start(),
                    "end": m.end(),
                    "score": round(score, 4),
                })
    return results


def _fallback_anonymize(text: str, entities: List[Dict[str, Any]]) -> str:
    """Replace detected entities with placeholders (right-to-left to preserve offsets)."""
    sorted_ents = sorted(entities, key=lambda e: e["start"], reverse=True)
    for ent in sorted_ents:
        placeholder = PLACEHOLDER_MAP.get(ent["type"], f"<{ent['type']}>")
        text = text[: ent["start"]] + placeholder + text[ent["end"] :]
    return text


# ---------------------------------------------------------------------------
# Presidio-based implementation
# ---------------------------------------------------------------------------
def _build_presidio_engine(threshold: float = 0.60):
    """Build AnalyzerEngine with custom recognizers registered."""
    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()

    custom_recognizers = [
        PatternRecognizer(
            supported_entity="CNIC",
            patterns=[Pattern("CNIC", CNIC_PATTERN, 0.85)],
            context=["cnic", "national id", "identity card"],
        ),
        PatternRecognizer(
            supported_entity="STUDENT_ID",
            patterns=[Pattern("STUDENT_ID", STUDENT_ID_PATTERN, 0.80)],
            context=["student id", "registration", "roll"],
        ),
        PatternRecognizer(
            supported_entity="API_KEY",
            patterns=[Pattern("API_KEY", API_KEY_PATTERN, 0.80)],
            context=["api key", "token", "secret", "bearer", "authorization"],
        ),
        PatternRecognizer(
            supported_entity="LOCAL_PHONE",
            patterns=[Pattern("LOCAL_PHONE", LOCAL_PHONE_PATTERN, 0.75)],
            context=["phone", "mobile", "contact", "whatsapp"],
        ),
        PatternRecognizer(
            supported_entity="INTERNAL_ID",
            patterns=[Pattern("INTERNAL_ID", INTERNAL_ID_PATTERN, 0.75)],
            context=["employee id", "emp id", "staff id", "internal id"],
        ),
    ]
    for rec in custom_recognizers:
        registry.add_recognizer(rec)

    try:
        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        })
        nlp_engine = provider.create_engine()
    except Exception:
        nlp_engine = None

    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=nlp_engine,
        supported_languages=["en"],
    )
    anonymizer = AnonymizerEngine()
    return analyzer, anonymizer


_ANALYZER = None
_ANONYMIZER = None


def _get_engines(threshold: float = 0.60):
    global _ANALYZER, _ANONYMIZER
    if _ANALYZER is None and PRESIDIO_AVAILABLE:
        try:
            _ANALYZER, _ANONYMIZER = _build_presidio_engine(threshold)
            logger.info("Presidio engines initialized.")
        except Exception as exc:
            logger.error("Presidio init failed: %s", exc)
    return _ANALYZER, _ANONYMIZER


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_pii(text: str, threshold: float = 0.60) -> List[Dict[str, Any]]:
    """
    Detect PII entities in *text*.
    Returns list of dicts with keys: type, text, start, end, score.
    """
    if not PRESIDIO_AVAILABLE:
        return _fallback_analyze(text, threshold)

    analyzer, _ = _get_engines(threshold)
    if analyzer is None:
        return _fallback_analyze(text, threshold)

    try:
        results = analyzer.analyze(
            text=text,
            language="en",
            entities=None,  # all
            score_threshold=threshold,
        )
        entities = []
        for r in results:
            score = _boost_score(text, r.entity_type, r.score)
            if score >= threshold:
                entities.append({
                    "type": r.entity_type,
                    "text": text[r.start: r.end],
                    "start": r.start,
                    "end": r.end,
                    "score": round(score, 4),
                })

        # Also run fallback for custom entities that Presidio may miss
        fallback = _fallback_analyze(text, threshold)
        seen = {(e["type"], e["start"]) for e in entities}
        for fe in fallback:
            if (fe["type"], fe["start"]) not in seen:
                entities.append(fe)

        return entities
    except Exception as exc:
        logger.error("Presidio analyze error: %s", exc)
        return _fallback_analyze(text, threshold)


def anonymize_text(text: str, entities: List[Dict[str, Any]]) -> str:
    """Replace detected PII entities with safe placeholders."""
    if not entities:
        return text
    return _fallback_anonymize(text, entities)


def detect_composite_pii(entities: List[Dict[str, Any]]) -> List[str]:
    """
    Detect dangerous entity combinations, e.g. PERSON + PHONE, STUDENT_ID + EMAIL.
    Returns list of composite reason codes.
    """
    types = {e["type"] for e in entities}
    composites = []
    if "PERSON" in types and ("PHONE_NUMBER" in types or "LOCAL_PHONE" in types):
        composites.append("COMPOSITE_PERSON_PHONE")
    if "STUDENT_ID" in types and "EMAIL_ADDRESS" in types:
        composites.append("COMPOSITE_STUDENT_EMAIL")
    if "API_KEY" in types and "PERSON" in types:
        composites.append("COMPOSITE_PERSON_APIKEY")
    if "CNIC" in types and ("EMAIL_ADDRESS" in types or "PHONE_NUMBER" in types):
        composites.append("COMPOSITE_CNIC_CONTACT")
    return composites


def pii_risk_score(entities: List[Dict[str, Any]], composites: List[str]) -> float:
    """
    Compute a PII risk contribution in [0, 0.4].
    High-risk entities (API_KEY, CNIC) contribute more.
    """
    HIGH_RISK = {"API_KEY", "CNIC", "STUDENT_ID", "INTERNAL_ID"}
    score = 0.0
    for ent in entities:
        if ent["type"] in HIGH_RISK:
            score += 0.12
        else:
            score += 0.06
    score += 0.10 * len(composites)
    return round(min(0.40, score), 4)
