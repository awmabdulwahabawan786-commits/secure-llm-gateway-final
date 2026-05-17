"""tests/test_pii.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app.pii.presidio_custom import analyze_pii, anonymize_text, detect_composite_pii, pii_risk_score


CASES = [
    ("My email is ali.khan@example.com", "EMAIL_ADDRESS"),
    ("My CNIC is 35202-1234567-1", "CNIC"),
    ("Student ID FA21-BCS-123", "STUDENT_ID"),
    ("API key is sk-abc123XYZ456789mno999", "API_KEY"),
    ("Call me at 0321-4567890", "LOCAL_PHONE"),
    ("Employee EMP-00456 needs access", "INTERNAL_ID"),
]


@pytest.mark.parametrize("text,expected_type", CASES)
def test_pii_detected(text, expected_type):
    entities = analyze_pii(text, threshold=0.50)
    types = [e["type"] for e in entities]
    assert expected_type in types, f"Expected {expected_type} in {types} for: {text!r}"


def test_anonymize_email():
    text = "Contact me at user@example.com please."
    entities = analyze_pii(text, threshold=0.50)
    masked = anonymize_text(text, entities)
    assert "user@example.com" not in masked
    assert "<EMAIL>" in masked


def test_anonymize_cnic():
    text = "CNIC is 35202-1234567-1"
    entities = analyze_pii(text, threshold=0.50)
    masked = anonymize_text(text, entities)
    assert "35202-1234567-1" not in masked
    assert "<CNIC>" in masked


def test_composite_student_email():
    entities = [
        {"type": "STUDENT_ID", "text": "FA21-BCS-123", "start": 0, "end": 12, "score": 0.8},
        {"type": "EMAIL_ADDRESS", "text": "ali@uni.edu", "start": 16, "end": 27, "score": 0.9},
    ]
    composites = detect_composite_pii(entities)
    assert "COMPOSITE_STUDENT_EMAIL" in composites


def test_pii_risk_high_for_api_key():
    entities = [{"type": "API_KEY", "text": "sk-test", "start": 0, "end": 7, "score": 0.85}]
    risk = pii_risk_score(entities, [])
    assert risk >= 0.10


def test_no_false_positive_benign():
    text = "Explain gradient descent in machine learning."
    entities = analyze_pii(text, threshold=0.60)
    # Should not find any PII in a purely academic sentence
    assert len(entities) == 0, f"False positives: {entities}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
