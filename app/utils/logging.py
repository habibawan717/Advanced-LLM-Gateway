"""
logging.py - Audit Logger
--------------------------
Saves every request/response to a JSON log file for auditing.
This is required by the assignment to prove decisions are auditable.

Log file is saved at: results/audit_log.json
"""

import json
import os
from datetime import datetime

LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "audit_log.json")


class AuditLogger:
    """
    Writes every gateway decision to a structured JSON log file.
    """

    def __init__(self):
        # Make sure the results folder exists
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

        # Load existing log or start fresh
        if os.path.exists(LOG_PATH):
            try:
                with open(LOG_PATH, "r", encoding="utf-8") as f:
                    self.log_data = json.load(f)
            except Exception:
                self.log_data = []
        else:
            self.log_data = []

    def log(self, input_id: str, original_prompt: str, response: dict):
        """
        Add a new log entry and save to file.
        
        Each entry includes:
        - timestamp
        - input_id
        - original prompt
        - all scores and decision
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "input_id": input_id,
            "prompt_preview": original_prompt[:100] + "..." if len(original_prompt) > 100 else original_prompt,
            "language": response.get("language", "unknown"),
            "rule_score": response.get("rule_score", 0),
            "semantic_score": response.get("semantic_score", 0),
            "pii_count": len(response.get("pii_entities", [])),
            "final_risk": response.get("final_risk", 0),
            "decision": response.get("decision", "UNKNOWN"),
            "reason_codes": response.get("reason_codes", []),
            "latency_ms": response.get("latency_ms", 0),
        }

        self.log_data.append(entry)

        # Save to file
        try:
            with open(LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.log_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"  [Logger] Failed to write log: {e}")
