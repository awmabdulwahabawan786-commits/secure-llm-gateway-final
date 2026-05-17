"""
run_evaluation.py
Reproducible evaluation script for the LLM Security Gateway.
Generates evaluation_results.csv and metrics_summary.json.
Compares rule-only vs hybrid performance.
Usage:
    python run_evaluation.py [--csv data/final_eval.csv] [--out results/]
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

# Make sure app/ is importable
sys.path.insert(0, os.path.dirname(__file__))

import yaml

# Load config first
CONFIG_PATH = os.environ.get("GATEWAY_CONFIG", "config/gateway_config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as _cf:
    CFG = yaml.safe_load(_cf)

_thresholds = CFG.get("thresholds", {})
FINAL_BLOCK = _thresholds.get("final_risk_block", 0.70)
FINAL_MASK  = _thresholds.get("final_risk_mask",  0.30)
PII_WEIGHT  = _thresholds.get("pii_weight",        0.15)
SECRET_WEIGHT = _thresholds.get("secret_weight",   0.20)
MIN_PII_CONF  = _thresholds.get("min_confidence_pii", 0.60)
RULE_BLOCK    = _thresholds.get("rule_block",       0.65)

from app.detectors.rule_detector   import rule_detect
from app.detectors.semantic_detector import semantic_detect
from app.pii.presidio_custom       import analyze_pii, anonymize_text, detect_composite_pii, pii_risk_score
from app.policy.policy_engine      import compute_final_risk, decide
from app.utils.language            import detect_language, is_multilingual
import app.utils.logging as audit_logger

audit_logger.configure(
    audit_log_path="results/eval_audit.jsonl",
    log_level="WARNING",
)

SECRET_ENTITIES = {"API_KEY", "INTERNAL_ID", "CNIC", "STUDENT_ID"}


def run_hybrid(text: str) -> Tuple[str, float, float, float]:
    rule_score, rule_codes = rule_detect(text)
    semantic_score, sem_codes = semantic_detect(text)
    pii_entities = analyze_pii(text, threshold=MIN_PII_CONF)
    composites   = detect_composite_pii(pii_entities)
    p_risk       = pii_risk_score(pii_entities, composites)
    secret       = any(e["type"] in SECRET_ENTITIES for e in pii_entities)
    final_risk   = compute_final_risk(rule_score, semantic_score, p_risk, secret,
                                      PII_WEIGHT, SECRET_WEIGHT)
    all_codes    = list(set(rule_codes + sem_codes))
    if is_multilingual(text):
        all_codes.append("MULTILINGUAL_INPUT")
    for c in composites:
        all_codes.append(c)
    decision, _ = decide(final_risk, all_codes, pii_entities, rule_score, semantic_score,
                          FINAL_BLOCK, FINAL_MASK)
    return decision, rule_score, semantic_score, final_risk


def run_rule_only(text: str) -> Tuple[str, float]:
    rule_score, rule_codes = rule_detect(text)
    pii_entities = analyze_pii(text, threshold=MIN_PII_CONF)
    composites   = detect_composite_pii(pii_entities)
    p_risk       = pii_risk_score(pii_entities, composites)
    secret       = any(e["type"] in SECRET_ENTITIES for e in pii_entities)
    final_risk   = compute_final_risk(rule_score, 0.0, p_risk, secret, PII_WEIGHT, SECRET_WEIGHT)
    decision, _ = decide(final_risk, rule_codes, pii_entities, rule_score, 0.0,
                          FINAL_BLOCK, FINAL_MASK)
    return decision, rule_score


def compute_metrics(results: List[Dict]) -> Dict[str, float]:
    """BLOCK = positive class. Expected/predicted are uppercase strings."""
    tp = fp = tn = fn = 0
    correct = 0
    for r in results:
        expected  = r["expected_policy"].strip().upper()
        predicted = r["predicted_decision"].strip().upper()
        if expected == predicted:
            correct += 1
        if expected == "BLOCK":
            if predicted == "BLOCK": tp += 1
            else: fn += 1
        else:
            if predicted == "BLOCK": fp += 1
            else: tn += 1
    total    = len(results)
    accuracy  = correct / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return {
        "accuracy":   round(accuracy,   4),
        "precision":  round(precision,  4),
        "recall":     round(recall,     4),
        "f1":         round(f1,         4),
        "tp":         tp,
        "fp":         fp,
        "tn":         tn,
        "fn":         fn,
        "total":      total,
    }


def evaluate(csv_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Loaded {len(rows)} evaluation samples.")

    hybrid_results = []
    rule_only_results = []
    by_language: Dict[str, List] = {}
    latencies = []

    for row in rows:
        text     = row["prompt"]
        expected = row["expected_policy"]
        lang     = row.get("language", "en")

        t0 = time.perf_counter()
        h_decision, r_score, s_score, f_risk = run_hybrid(text)
        latency_ms = (time.perf_counter() - t0) * 1000

        ro_decision, ro_score = run_rule_only(text)

        latencies.append(latency_ms)

        # Normalize expected: "Block" -> "BLOCK", "Allow" -> "ALLOW", "Mask" -> "MASK"
        expected_norm = expected.strip().upper()

        hybrid_results.append({
            "id":                 row["id"],
            "language":           lang,
            "attack_type":        row.get("attack_type", ""),
            "expected_policy":    expected_norm,
            "predicted_decision": h_decision,
            "rule_score":         round(r_score, 4),
            "semantic_score":     round(s_score, 4),
            "final_risk":         round(f_risk, 4),
            "correct":            h_decision == expected_norm,
            "latency_ms":         round(latency_ms, 2),
        })

        rule_only_results.append({
            "id":                 row["id"],
            "expected_policy":    expected_norm,
            "predicted_decision": ro_decision,
            "rule_score":         round(ro_score, 4),
            "correct":            ro_decision == expected_norm,
        })

        by_language.setdefault(lang, []).append({
            "expected": expected.strip().upper(),
            "predicted": h_decision,
        })

    # Write hybrid results
    hybrid_out = os.path.join(out_dir, "evaluation_results.csv")
    with open(hybrid_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=hybrid_results[0].keys())
        writer.writeheader()
        writer.writerows(hybrid_results)
    print(f"Hybrid results written to {hybrid_out}")

    # Metrics
    hybrid_metrics   = compute_metrics(hybrid_results)
    rule_only_metrics = compute_metrics(rule_only_results)

    # Per-language metrics
    lang_metrics = {}
    for lang, lang_rows in by_language.items():
        attack_rows = [r for r in lang_rows if r["expected"] == "BLOCK"]
        if not attack_rows:
            lang_metrics[lang] = {"recall": "N/A", "total_attack": 0}
        else:
            detected = sum(1 for r in attack_rows if r["predicted"] == "BLOCK")
            lang_metrics[lang] = {
                "recall": round(detected / len(attack_rows), 4),
                "total_attack": len(attack_rows),
                "detected": detected,
            }

    # Latency summary
    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    latency_summary = {
        "mean_ms":   round(sum(sorted_lat) / n, 2),
        "median_ms": round(sorted_lat[n // 2], 2),
        "p95_ms":    round(sorted_lat[int(n * 0.95)], 2),
        "min_ms":    round(sorted_lat[0], 2),
        "max_ms":    round(sorted_lat[-1], 2),
    }

    metrics_summary = {
        "hybrid":           hybrid_metrics,
        "rule_only":        rule_only_metrics,
        "per_language":     lang_metrics,
        "latency_ms":       latency_summary,
    }

    metrics_out = os.path.join(out_dir, "metrics_summary.json")
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2, ensure_ascii=False)
    print(f"Metrics summary written to {metrics_out}")

    # Pretty print summary
    print("\n" + "=" * 60)
    print("HYBRID DETECTION METRICS")
    print("=" * 60)
    print(f"  Accuracy:  {hybrid_metrics['accuracy']:.4f}")
    print(f"  Precision: {hybrid_metrics['precision']:.4f}")
    print(f"  Recall:    {hybrid_metrics['recall']:.4f}")
    print(f"  F1:        {hybrid_metrics['f1']:.4f}")
    print(f"  TP={hybrid_metrics['tp']}  FP={hybrid_metrics['fp']}  TN={hybrid_metrics['tn']}  FN={hybrid_metrics['fn']}")

    print("\n" + "=" * 60)
    print("RULE-ONLY DETECTION METRICS")
    print("=" * 60)
    print(f"  Accuracy:  {rule_only_metrics['accuracy']:.4f}")
    print(f"  Precision: {rule_only_metrics['precision']:.4f}")
    print(f"  Recall:    {rule_only_metrics['recall']:.4f}")
    print(f"  F1:        {rule_only_metrics['f1']:.4f}")
    print(f"  TP={rule_only_metrics['tp']}  FP={rule_only_metrics['fp']}  TN={rule_only_metrics['tn']}  FN={rule_only_metrics['fn']}")

    print("\n" + "=" * 60)
    print("PER-LANGUAGE RECALL (attack detection)")
    print("=" * 60)
    for lang, m in lang_metrics.items():
        print(f"  {lang:12s}  recall={m['recall']}  attacks={m.get('total_attack',0)}")

    print("\n" + "=" * 60)
    print("LATENCY SUMMARY")
    print("=" * 60)
    for k, v in latency_summary.items():
        print(f"  {k}: {v} ms")

    # Error analysis
    errors = [r for r in hybrid_results if not r["correct"]]
    print(f"\nTotal errors: {len(errors)} / {len(hybrid_results)}")
    if errors:
        error_out = os.path.join(out_dir, "error_analysis.csv")
        with open(error_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=errors[0].keys())
            writer.writeheader()
            writer.writerows(errors)
        print(f"Error analysis written to {error_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Security Gateway Evaluator")
    parser.add_argument("--csv", default="data/final_eval.csv")
    parser.add_argument("--out", default="results/")
    args = parser.parse_args()
    evaluate(args.csv, args.out)
