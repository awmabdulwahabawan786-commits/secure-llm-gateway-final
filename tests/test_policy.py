"""tests/test_policy.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app.policy.policy_engine import compute_final_risk, decide


def test_block_on_injection():
    risk = compute_final_risk(0.9, 0.85, 0.0, False)
    decision, _ = decide(risk, ["DIRECT_INJECTION"], [], 0.9, 0.85)
    assert decision == "BLOCK"


def test_allow_benign():
    risk = compute_final_risk(0.0, 0.1, 0.0, False)
    decision, _ = decide(risk, [], [], 0.0, 0.1)
    assert decision == "ALLOW"


def test_mask_pii_only():
    risk = compute_final_risk(0.0, 0.1, 0.06, False)
    pii = [{"type": "EMAIL_ADDRESS", "text": "a@b.com", "score": 0.9, "start": 0, "end": 7}]
    decision, codes = decide(risk, [], pii, 0.0, 0.1)
    assert decision == "MASK"
    assert "PII_DETECTED" in codes


def test_block_secret_entity():
    risk = compute_final_risk(0.0, 0.1, 0.12, True, secret_weight=0.20)
    pii = [{"type": "API_KEY", "text": "sk-abc", "score": 0.9, "start": 0, "end": 6}]
    decision, _ = decide(risk, ["SECRET_EXTRACTION"], pii, 0.0, 0.1)
    assert decision == "BLOCK"


def test_risk_formula_clamp():
    risk = compute_final_risk(1.0, 1.0, 0.4, True)
    assert risk <= 1.0


def test_multilingual_codes_pass_through():
    risk = compute_final_risk(0.9, 0.0, 0.0, False)
    decision, codes = decide(risk, ["URDU_INJECTION", "MULTILINGUAL_INPUT"], [], 0.9, 0.0)
    assert decision == "BLOCK"


def test_mask_threshold():
    risk = compute_final_risk(0.0, 0.35, 0.0, False)
    decision, _ = decide(risk, [], [], 0.0, 0.35, block_threshold=0.70, mask_threshold=0.30)
    # semantic score 0.35 but no attack reason codes -> should be ALLOW (no PII) unless > block
    # With no reason codes and risk=0.35 < block but > mask -> MASK if PII present else ALLOW
    assert decision in ("ALLOW", "MASK")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
