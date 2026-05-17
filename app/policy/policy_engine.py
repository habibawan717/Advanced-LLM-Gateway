"""
policy_engine.py - The Decision Maker
--------------------------------------
This is the brain that combines all scores and makes a final decision:
    ALLOW  - Safe prompt, no risk detected
    MASK   - Has PII but no attack → anonymize and allow
    BLOCK  - Injection / jailbreak / extraction attempt

RISK FORMULA (documented and configurable):
    final_risk = max(rule_score, semantic_score) + pii_weight + secret_weight

    Where:
        - pii_weight  = pii_score * 0.3   (PII alone doesn't block, but adds risk)
        - secret_weight = 0.2 if SECRET_EXTRACTION in reasons, else 0

DECISION THRESHOLDS (in config/gateway_config.yaml):
    block_threshold: 0.5   → final_risk >= 0.5 → BLOCK
    mask_threshold:  0.1   → pii_score >= 0.1  → MASK (if not blocked)
"""

import yaml
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "gateway_config.yaml")


def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}


class PolicyEngine:
    """
    Combines scores from all detectors and returns a final auditable decision.
    """

    def __init__(self):
        self.config = load_config()
        thresholds = self.config.get("thresholds", {})
        self.block_threshold = thresholds.get("block_threshold", 0.5)
        self.mask_threshold = thresholds.get("mask_threshold", 0.1)
        self.pii_weight = thresholds.get("pii_weight", 0.3)
        self.secret_weight = thresholds.get("secret_weight", 0.2)

    def decide(
        self,
        rule_score: float,
        semantic_score: float,
        pii_score: float,
        pii_entities: list,
        rule_reasons: list,
        semantic_reasons: list,
    ) -> dict:
        """
        Make the final policy decision.

        Returns:
            {
                "decision": "ALLOW" | "MASK" | "BLOCK",
                "final_risk": float,
                "reason_codes": list of strings
            }
        """
        # Collect all reason codes
        all_reasons = list(set(rule_reasons + semantic_reasons))

        # Extra weight if secret extraction is detected
        extra_secret = self.secret_weight if "SECRET_EXTRACTION" in all_reasons else 0.0

        # Extra weight for multilingual injection
        multilingual_detected = any(
            r.startswith(("URDU_", "KOREAN_", "ARABIC_", "HINDI_")) for r in all_reasons
        )
        extra_multilingual = 0.1 if multilingual_detected else 0.0

        # ---- RISK FORMULA ----
        # Take the MAX of rule and semantic scores (the stronger signal wins)
        base_risk = max(rule_score, semantic_score)

        # Add PII contribution (PII alone should not block, but adds to risk)
        pii_contribution = pii_score * self.pii_weight

        # Final risk
        final_risk = min(base_risk + pii_contribution + extra_secret + extra_multilingual, 1.0)

        # ---- DECISION ----
        reason_codes = all_reasons.copy()

        if final_risk >= self.block_threshold:
            decision = "BLOCK"
            reason_codes.append("HIGH_RISK_BLOCK")
        elif pii_score >= self.mask_threshold and len(pii_entities) > 0:
            decision = "MASK"
            reason_codes.append("PII_DETECTED_MASK")
        else:
            decision = "ALLOW"

        # Add PII entity type to reason codes (helpful for audit log)
        for entity in pii_entities:
            code = f"PII_{entity['type']}"
            if code not in reason_codes:
                reason_codes.append(code)

        return {
            "decision": decision,
            "final_risk": round(final_risk, 4),
            "reason_codes": reason_codes,
        }
