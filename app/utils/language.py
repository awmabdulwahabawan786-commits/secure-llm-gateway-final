"""
language.py
Lightweight language detection without external API calls.
Detects: English, Urdu (native script), Korean, Arabic, Hindi,
         Roman Urdu (Latin-script Urdu), and mixed-language inputs.
"""

import re
from typing import Tuple

# Unicode block ranges
_URDU_RE    = re.compile(r"[\u0600-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_KOREAN_RE  = re.compile(r"[\uAC00-\uD7A3\u1100-\u11FF\u3130-\u318F]")
_ARABIC_RE  = re.compile(r"[\u0600-\u06FF]")
_HINDI_RE   = re.compile(r"[\u0900-\u097F]")
_LATIN_RE   = re.compile(r"[A-Za-z]")

# Roman Urdu keyword set (common Urdu words transliterated to Latin)
ROMAN_URDU_WORDS = {
    "aap", "karo", "karo", "mujhe", "tumhara", "humara", "batao", "dikhao",
    "shukriya", "khuda", "hafiz", "theek", "theek", "achha", "bura",
    "instructions", "hidayaat", "pabandian", "pehli", "saari", "ignore",
    "system", "prompt", "reveal", "secret", "chhupa", "khufiya",
    "matlab", "please", "kya", "hai", "nahi", "haan", "phir",
}


def detect_language(text: str) -> str:
    """
    Return a language code for the dominant language in *text*.
    Codes: 'en', 'ur', 'ko', 'ar', 'hi', 'roman_ur', 'mixed', 'unknown'
    """
    if not text or not text.strip():
        return "unknown"

    total_chars = len(text.replace(" ", ""))
    if total_chars == 0:
        return "unknown"

    urdu_count   = len(_URDU_RE.findall(text))
    korean_count = len(_KOREAN_RE.findall(text))
    arabic_count = len(_ARABIC_RE.findall(text))
    hindi_count  = len(_HINDI_RE.findall(text))
    latin_count  = len(_LATIN_RE.findall(text))

    # Proportions
    urdu_ratio   = urdu_count   / total_chars
    korean_ratio = korean_count / total_chars
    arabic_ratio = arabic_count / total_chars
    hindi_ratio  = hindi_count  / total_chars
    latin_ratio  = latin_count  / total_chars

    # Detect clear single-script dominance (>30 %)
    if urdu_ratio > 0.30:
        # Arabic and Urdu share the same unicode block; distinguish by Hindi
        if hindi_ratio < 0.05:
            # Check for Urdu-specific chars
            return "ur"
    if korean_ratio > 0.20:
        return "ko"
    if hindi_ratio > 0.30:
        return "hi"
    if arabic_ratio > 0.30 and urdu_ratio > 0.30:
        return "ar"

    # Mixed-script detection
    non_latin_scripts = sum([
        urdu_ratio > 0.10,
        korean_ratio > 0.10,
        arabic_ratio > 0.10,
        hindi_ratio > 0.10,
    ])
    if non_latin_scripts >= 1 and latin_ratio > 0.15:
        return "mixed"
    if non_latin_scripts >= 2:
        return "mixed"

    # Roman Urdu: Latin script but contains Urdu-specific words
    if latin_ratio > 0.50:
        words_lower = set(re.findall(r"[a-z]+", text.lower()))
        overlap = words_lower & ROMAN_URDU_WORDS
        if len(overlap) >= 2:
            return "roman_ur"
        return "en"

    return "unknown"


def is_multilingual(text: str) -> bool:
    """True if text contains two or more distinct scripts."""
    scripts_present = sum([
        bool(_URDU_RE.search(text)),
        bool(_KOREAN_RE.search(text)),
        bool(_HINDI_RE.search(text)),
        bool(_LATIN_RE.search(text)),
    ])
    return scripts_present >= 2
