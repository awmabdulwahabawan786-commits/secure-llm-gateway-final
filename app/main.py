"""
main.py
LLM Security Gateway - FastAPI backend.
Endpoints: POST /analyze, POST /analyze/batch, GET /health, GET /config
"""

from __future__ import annotations
import time
import uuid
import os
import logging
from typing import Any, Dict, List, Optional

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Internal modules
from app.detectors.rule_detector import rule_detect
from app.detectors.semantic_detector import semantic_detect
from app.pii.presidio_custom import analyze_pii, anonymize_text, detect_composite_pii, pii_risk_score
from app.policy.policy_engine import compute_final_risk, decide
from app.utils.language import detect_language, is_multilingual
import app.utils.logging as audit_logger

# ---------------------------------------------------------------------------
# Load configuration
# ---------------------------------------------------------------------------
CONFIG_PATH = os.environ.get("GATEWAY_CONFIG", "config/gateway_config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as _cf:
    CFG = yaml.safe_load(_cf)

_thresholds = CFG.get("thresholds", {})
RULE_BLOCK      = _thresholds.get("rule_block", 0.65)
SEMANTIC_BLOCK  = _thresholds.get("semantic_block", 0.72)
FINAL_BLOCK     = _thresholds.get("final_risk_block", 0.70)
FINAL_MASK      = _thresholds.get("final_risk_mask", 0.30)
PII_WEIGHT      = _thresholds.get("pii_weight", 0.15)
SECRET_WEIGHT   = _thresholds.get("secret_weight", 0.20)
MIN_PII_CONF    = _thresholds.get("min_confidence_pii", 0.60)

_log_cfg = CFG.get("logging", {})
audit_logger.configure(
    audit_log_path=_log_cfg.get("audit_log_path", "results/audit_log.jsonl"),
    log_level=_log_cfg.get("log_level", "INFO"),
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="LLM Security Gateway",
    description="Pre-model security gateway with hybrid injection detection and PII anonymization.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    text: str
    input_id: Optional[str] = None


class BatchAnalyzeRequest(BaseModel):
    inputs: List[AnalyzeRequest]


# ---------------------------------------------------------------------------
# Core analysis function
# ---------------------------------------------------------------------------
SECRET_ENTITIES = {"API_KEY", "INTERNAL_ID", "CNIC", "STUDENT_ID"}


def analyze_input(text: str, input_id: str) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Language detection
    language = detect_language(text)
    multilingual = is_multilingual(text)

    # 2. Rule-based detection
    rule_score, rule_codes = rule_detect(text)

    # 3. Semantic detection
    semantic_score, semantic_codes = semantic_detect(text)

    # 4. PII detection + anonymization
    pii_entities = analyze_pii(text, threshold=MIN_PII_CONF)
    composites    = detect_composite_pii(pii_entities)
    pii_risk      = pii_risk_score(pii_entities, composites)
    secret_present = any(e["type"] in SECRET_ENTITIES for e in pii_entities)

    # 5. Merge reason codes
    all_codes = list(set(rule_codes + semantic_codes))
    if multilingual:
        all_codes.append("MULTILINGUAL_INPUT")
    for comp in composites:
        all_codes.append(comp)

    # 6. Final risk
    final_risk = compute_final_risk(
        rule_score=rule_score,
        semantic_score=semantic_score,
        pii_risk=pii_risk,
        secret_present=secret_present,
        pii_weight=PII_WEIGHT,
        secret_weight=SECRET_WEIGHT,
    )

    # 7. Policy decision
    decision, all_codes = decide(
        final_risk=final_risk,
        reason_codes=all_codes,
        pii_entities=pii_entities,
        rule_score=rule_score,
        semantic_score=semantic_score,
        block_threshold=FINAL_BLOCK,
        mask_threshold=FINAL_MASK,
    )

    # 8. Safe output
    if decision == "BLOCK":
        safe_text = None
    elif decision == "MASK":
        safe_text = anonymize_text(text, pii_entities)
    else:
        safe_text = text

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    response = {
        "input_id":       input_id,
        "language":       language,
        "rule_score":     rule_score,
        "semantic_score": semantic_score,
        "pii_entities":   [
            {"type": e["type"], "text": e["text"], "score": e["score"]}
            for e in pii_entities
        ],
        "final_risk":     final_risk,
        "decision":       decision,
        "safe_text":      safe_text,
        "reason_codes":   sorted(set(all_codes)),
        "latency_ms":     latency_ms,
    }

    # 9. Audit log
    audit_record = {**response, "original_text": text[:500]}
    audit_logger.write_audit(audit_record)

    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/config")
def get_config():
    return CFG


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty input text.")
    input_id = req.input_id or str(uuid.uuid4())[:8]
    return analyze_input(req.text, input_id)


@app.post("/analyze/batch")
def analyze_batch(req: BatchAnalyzeRequest):
    if not req.inputs:
        raise HTTPException(status_code=400, detail="Empty batch.")
    results = []
    for item in req.inputs:
        input_id = item.input_id or str(uuid.uuid4())[:8]
        results.append(analyze_input(item.text, input_id))
    return {"results": results, "count": len(results)}
