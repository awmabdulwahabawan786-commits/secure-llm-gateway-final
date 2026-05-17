"""
logging.py  (audit logger)
Writes one JSON line per request to the audit log file.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict

_logger = logging.getLogger(__name__)

_AUDIT_PATH: str = "results/audit_log.jsonl"


def configure(audit_log_path: str = "results/audit_log.jsonl", log_level: str = "INFO"):
    global _AUDIT_PATH
    _AUDIT_PATH = audit_log_path
    os.makedirs(os.path.dirname(audit_log_path), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )


def write_audit(record: Dict[str, Any]):
    """Append *record* as a JSON line to the audit log."""
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    try:
        os.makedirs(os.path.dirname(_AUDIT_PATH) if os.path.dirname(_AUDIT_PATH) else ".", exist_ok=True)
        with open(_AUDIT_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        _logger.error("Audit log write failed: %s", exc)
