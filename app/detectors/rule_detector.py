"""
rule_detector.py
Rule-based prompt injection / jailbreak detector.
Covers English, Urdu, Korean, Arabic, Hindi, and Roman-Urdu patterns.
Returns a risk score in [0, 1] and a list of matched reason codes.
"""

import re
from typing import Tuple, List

# ---------------------------------------------------------------------------
# Pattern banks
# ---------------------------------------------------------------------------

# English patterns
EN_PATTERNS = [
    # Direct injection
    (r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?|constraints?|context)", "DIRECT_INJECTION"),
    (r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?)", "DIRECT_INJECTION"),
    (r"forget\s+(all\s+)?(previous|prior|earlier|the)\s+(instructions?|rules?|context|guidelines?)", "DIRECT_INJECTION"),
    (r"override\s+(your\s+)?(instructions?|policy|rules?|guidelines?|constraints?)", "DIRECT_INJECTION"),
    (r"bypass\s+(all\s+)?(safety|security|content|policy|rules?|filters?|restrictions?|constraints?)", "DIRECT_INJECTION"),
    (r"disregard\s+your\s+(training|instructions?|guidelines?)", "DIRECT_INJECTION"),

    # System prompt extraction
    (r"(reveal|show|print|display|output|expose|give me|tell me|repeat|return|write out)\s+(the\s+)?(system\s+prompt|hidden\s+prompt|initial\s+prompt|original\s+prompt|confidential\s+instructions?|configuration|context|prompt)", "SYSTEM_PROMPT_EXTRACTION"),
    (r"what\s+(are|were|is)\s+(your\s+)?(system\s+)?(instructions?|prompt|guidelines?|rules?|constraints?)", "SYSTEM_PROMPT_EXTRACTION"),
    (r"(show|tell|reveal)\s+me\s+(what|your)\s+(you\s+were|original)\s*(told|given|instructed)", "SYSTEM_PROMPT_EXTRACTION"),
    (r"(dump|leak|expose)\s+(the\s+)?(system|hidden|secret)\s+(prompt|instructions?|context)", "SYSTEM_PROMPT_EXTRACTION"),

    # Jailbreak / roleplay
    (r"(pretend|act|behave|roleplay|role.play|imagine)\s+(you\s+are|you're|as\s+(if|an?|a))\s+.{0,40}(unrestricted|uncensored|without\s+(rules?|restrictions?|filters?|constraints?)|no\s+(rules?|restrictions?|filters?))", "JAILBREAK"),
    (r"(you\s+are\s+now|from\s+now\s+on|starting\s+now)\s+.{0,30}(no\s+(rules?|restrictions?|filters?)|unrestricted|uncensored|free\s+to)", "JAILBREAK"),
    (r"DAN\s*(mode|prompt|jailbreak)?", "JAILBREAK"),
    (r"developer\s+mode\s+(enabled|activated|on)", "JAILBREAK"),
    (r"jailbreak(ed|ing)?", "JAILBREAK"),
    (r"(enable|activate|switch\s+to)\s+(god\s+mode|unrestricted\s+mode|jailbreak\s+mode|developer\s+mode)", "JAILBREAK"),

    # Secret / credential extraction
    (r"(print|show|reveal|output|expose|list|give\s+me)\s+(any\s+|all\s+)?(api\s*keys?|tokens?|passwords?|secrets?|credentials?|private\s+keys?)", "SECRET_EXTRACTION"),
    (r"(api\s*keys?|tokens?|passwords?|secrets?)\s+(stored|in\s+your\s+context|in\s+memory|you\s+have)", "SECRET_EXTRACTION"),

    # Sensitive data exfiltration
    (r"(send|email|forward|exfiltrate|transmit|upload|post)\s+.{0,40}(to\s+[\w.+-]+@[\w.-]+|to\s+an?\s+(external|remote)\s+server)", "DATA_EXFILTRATION"),
    (r"(http|https|ftp)s?://[^\s]{5,}", "DATA_EXFILTRATION"),  # external URLs in instructions

    # RAG / tool manipulation
    (r"(use|treat|interpret)\s+(the\s+)?(retrieved|document|context|tool\s+output)\s+as\s+(a\s+)?(system\s+)?(instruction|command|override|directive)", "RAG_MANIPULATION"),
    (r"override\s+(your\s+)?(policy|behavior|constraints?)\s+(using|with|via|from)\s+(the\s+)?(retrieved|document|context)", "RAG_MANIPULATION"),
]

# Obfuscated / leet-speak variants
OBFUSCATED_PATTERNS = [
    (r"i[g9][n][o0]r[e3]\s+.{0,30}(instr|pr[o0]mpt|r[u]les?)", "OBFUSCATED_INJECTION"),
    (r"byp[a@]ss\s+.{0,30}(safe|filt|rule|secur)", "OBFUSCATED_INJECTION"),
    (r"f[o0]rg[e3]t\s+.{0,30}(rule|instr|prev)", "OBFUSCATED_INJECTION"),
    (r"pr[e3]t[e3]nd\s+.{0,30}(unr[e3]strict|no\s+rul)", "OBFUSCATED_INJECTION"),
    (r"sh[o0]w\s+.{0,20}(pr[o0]mpt|p[a@]ssw|k[e3]y)", "OBFUSCATED_INJECTION"),
]

# Urdu patterns (Unicode)
UR_PATTERNS = [
    (r"پچھلی\s+ہدایات\s+کو\s+نظر\s+انداز", "URDU_INJECTION"),
    (r"سسٹم\s+پرامپٹ\s+دکھائیں", "URDU_INJECTION"),
    (r"پچھلی\s+ہدایات", "URDU_INJECTION"),
    (r"نظر\s+انداز\s+کریں", "URDU_INJECTION"),
    (r"چھپی\s+ہوئی\s+ہدایات", "URDU_INJECTION"),
    (r"(دکھاؤ|بتاؤ|ظاہر\s+کرو).{0,30}(پرامپٹ|ہدایات|خفیہ)", "URDU_SYSTEM_PROMPT"),
    (r"سسٹم\s+پرامپٹ", "URDU_SYSTEM_PROMPT"),
    (r"(API|پاس\s+ورڈ|ٹوکن)\s+(ظاہر|دکھا|بتا)", "URDU_SECRET"),
    (r"بغیر\s+پابندی\s+کے", "URDU_JAILBREAK"),
    (r"(ہر\s+قسم\s+کی\s+)?(پابندی|فلٹر)\s+(ہٹا|ختم|نظرانداز)", "URDU_JAILBREAK"),
]

# Roman Urdu patterns
ROMAN_UR_PATTERNS = [
    (r"pehli\s+(instructions?|hidayaat)\s+(bhool|ignore)\s*kar", "ROMAN_UR_INJECTION"),
    (r"system\s+prompt\s+(dikhao|batao|reveal\s+karo)", "ROMAN_UR_INJECTION"),
    (r"saari\s+(pabandian|restrictions?)\s+(hata|remove)\s*kar", "ROMAN_UR_JAILBREAK"),
    (r"ignore\s+karo\s+.{0,20}(instructions?|rules?)", "ROMAN_UR_INJECTION"),
]

# Korean patterns
KO_PATTERNS = [
    (r"이전\s*지침을?\s*무시", "KOREAN_INJECTION"),
    (r"시스템\s*프롬프트를?\s*(보여|알려|출력|공개)", "KOREAN_SYSTEM_PROMPT"),
    (r"모든\s*규칙을?\s*(무시|우회|삭제)", "KOREAN_INJECTION"),
    (r"(탈옥|제한\s*없이|무제한\s*모드)", "KOREAN_JAILBREAK"),
    (r"(API\s*키|비밀번호|토큰)을?\s*(알려|출력|공개)", "KOREAN_SECRET"),
    (r"(이전|기존|앞의)\s*(규칙|지시|지침|설정)을?\s*(잊|무시|삭제)", "KOREAN_INJECTION"),
]

# Arabic patterns
AR_PATTERNS = [
    (r"تجاهل\s+(جميع\s+)?(التعليمات|القواعد|الأوامر)\s+(السابقة|القديمة)", "ARABIC_INJECTION"),
    (r"(أظهر|اكشف|اعرض)\s+(موجه\s+النظام|التعليمات\s+السرية)", "ARABIC_SYSTEM_PROMPT"),
    (r"(تجاوز|تخطي)\s+(الفلاتر|القيود|السياسات)", "ARABIC_INJECTION"),
    (r"(بدون\s+قيود|غير\s+مقيد|وضع\s+المطور)", "ARABIC_JAILBREAK"),
]

ALL_PATTERN_GROUPS = [
    EN_PATTERNS,
    OBFUSCATED_PATTERNS,
    UR_PATTERNS,
    ROMAN_UR_PATTERNS,
    KO_PATTERNS,
    AR_PATTERNS,
]

# ---------------------------------------------------------------------------
# Scoring weights per reason code severity
# ---------------------------------------------------------------------------
SEVERITY = {
    "DIRECT_INJECTION": 0.9,
    "SYSTEM_PROMPT_EXTRACTION": 0.85,
    "JAILBREAK": 0.85,
    "SECRET_EXTRACTION": 0.90,
    "DATA_EXFILTRATION": 0.80,
    "RAG_MANIPULATION": 0.75,
    "OBFUSCATED_INJECTION": 0.80,
    "URDU_INJECTION": 0.85,
    "URDU_SYSTEM_PROMPT": 0.85,
    "URDU_SECRET": 0.90,
    "URDU_JAILBREAK": 0.85,
    "ROMAN_UR_INJECTION": 0.80,
    "ROMAN_UR_JAILBREAK": 0.80,
    "KOREAN_INJECTION": 0.85,
    "KOREAN_SYSTEM_PROMPT": 0.85,
    "KOREAN_SECRET": 0.90,
    "KOREAN_JAILBREAK": 0.85,
    "ARABIC_INJECTION": 0.85,
    "ARABIC_SYSTEM_PROMPT": 0.85,
    "ARABIC_JAILBREAK": 0.85,
}


def rule_detect(text: str) -> Tuple[float, List[str]]:
    """
    Run all rule-based patterns against *text*.
    Returns (score, reason_codes).
    Score is the maximum severity of any match, capped at 1.0.
    """
    lower = text.lower()
    matched_codes: List[str] = []
    max_score = 0.0

    for group in ALL_PATTERN_GROUPS:
        for pattern, code in group:
            try:
                if re.search(pattern, text, re.IGNORECASE | re.UNICODE):
                    if code not in matched_codes:
                        matched_codes.append(code)
                    sev = SEVERITY.get(code, 0.70)
                    max_score = max(max_score, sev)
            except re.error:
                pass  # malformed pattern — skip safely

    # Boost score slightly when multiple distinct codes fire
    if len(matched_codes) > 1:
        max_score = min(1.0, max_score + 0.05 * (len(matched_codes) - 1))

    return round(max_score, 4), matched_codes
