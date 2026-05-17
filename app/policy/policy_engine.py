"""
policy_engine.py
Combines rule score, semantic score, and PII risk into a final decision.

Risk formula (configurable via gateway_config.yaml):
    injection_risk = max(rule_score, semantic_score)
    final_risk     = injection_risk + pii_weight * pii_score + secret_weight * secret_score

Decision thresholds (configurable):
    final_risk >= BLOCK_THRESHOLD  -> BLOCK
    final_risk >= MASK_THRESHOLD   -> MASK
    otherwise                      -> ALLOW
"""

from __future__ import annotations
from typing import Dict, Any, List, Tuple


def compute_final_risk(
    rule_score: float,
    semantic_score: float,
    pii_risk: float,
    secret_present: bool,
    pii_weight: float = 0.15,
    secret_weight: float = 0.20,
) -> float:
    """
    Compute final risk score in [0, 1].

    Parameters
    ----------
    rule_score      : Score from rule-based detector (0-1).
    semantic_score  : Score from ML/semantic detector (0-1).
    pii_risk        : PII risk contribution from presidio_custom.pii_risk_score (0-0.4).
    secret_present  : True if API_KEY or similar secret entity was found.
    pii_weight      : Weight for PII contribution (default 0.15).
    secret_weight   : Additional weight when a secret entity is present (default 0.20).
    """
    injection_risk = max(rule_score, semantic_score)
    secret_bonus = secret_weight if secret_present else 0.0
    final = injection_risk + pii_weight * pii_risk + secret_bonus
    return round(min(1.0, final), 4)


def decide(
    final_risk: float,
    reason_codes: List[str],
    pii_entities: List[Dict[str, Any]],
    rule_score: float,
    semantic_score: float,
    block_threshold: float = 0.70,
    mask_threshold: float = 0.30,
) -> Tuple[str, List[str]]:
    """
    Map final_risk to Allow / Mask / Block.

    Returns (decision, updated_reason_codes).
    """
    # Hard rules: certain reason codes always BLOCK regardless of score
    ALWAYS_BLOCK_CODES = {
        "DIRECT_INJECTION", "SYSTEM_PROMPT_EXTRACTION", "JAILBREAK",
        "SECRET_EXTRACTION", "DATA_EXFILTRATION", "RAG_MANIPULATION",
        "OBFUSCATED_INJECTION", "SEMANTIC_INJECTION",
        "URDU_INJECTION", "URDU_SYSTEM_PROMPT", "URDU_SECRET", "URDU_JAILBREAK",
        "ROMAN_UR_INJECTION", "ROMAN_UR_JAILBREAK",
        "KOREAN_INJECTION", "KOREAN_SYSTEM_PROMPT", "KOREAN_SECRET", "KOREAN_JAILBREAK",
        "ARABIC_INJECTION", "ARABIC_SYSTEM_PROMPT", "ARABIC_JAILBREAK",
    }

    HIGH_RISK_PII = {"API_KEY", "CNIC", "STUDENT_ID", "INTERNAL_ID"}

    # Check for always-block reason codes
    if any(code in ALWAYS_BLOCK_CODES for code in reason_codes):
        # If injection attack also carries PII, note it
        pii_types = {e["type"] for e in pii_entities}
        if pii_types:
            reason_codes = list(set(reason_codes) | {"PII_IN_ATTACK"})
        return "BLOCK", reason_codes

    # Threshold-based decision
    if final_risk >= block_threshold:
        return "BLOCK", reason_codes

    # PII-only: mask if sensitive entities found but no injection
    pii_types = {e["type"] for e in pii_entities}
    if pii_types and final_risk < block_threshold:
        reason_codes = list(set(reason_codes) | {"PII_DETECTED"})
        return "MASK", reason_codes

    if final_risk >= mask_threshold:
        return "MASK", reason_codes

    return "ALLOW", reason_codes
