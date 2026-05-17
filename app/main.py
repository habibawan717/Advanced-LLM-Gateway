"""
main.py - The main Flask application for the LLM Security Gateway
This is the entry point. It connects all the detectors, PII analyzer, and policy engine.
"""

import torch  # Fix for WinError 1114 DLL load failed for c10.dll
from flask import Flask, request, jsonify
from flask_cors import CORS
import time
import uuid
import json

# Import our custom modules
from detectors.rule_detector import RuleDetector
from detectors.semantic_detector import SemanticDetector
from pii.presidio_custom import PIIAnalyzer
from policy.policy_engine import PolicyEngine
from utils.language import detect_language
from utils.logging import AuditLogger

# ---------- Setup ----------
app = Flask(__name__)

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    return response

# Initialize all components once at startup
print("[*] Loading Rule Detector...")
rule_detector = RuleDetector()

print("[*] Loading Semantic Detector (this may take a moment)...")
semantic_detector = SemanticDetector()

print("[*] Loading PII Analyzer...")
pii_analyzer = PIIAnalyzer()

print("[*] Loading Policy Engine...")
policy_engine = PolicyEngine()

print("[*] Loading Audit Logger...")
audit_logger = AuditLogger()

print("[*] Gateway is ready!\n")


# ---------- Routes ----------

@app.route("/", methods=["GET"])
def home():
    """Simple health check endpoint."""
    return jsonify({"status": "Gateway is running", "version": "1.0"})


@app.route("/analyze", methods=["POST", "OPTIONS"])
def analyze():
    """
    Main endpoint. Send a prompt here and get back a security decision.
    """
    if request.method == "OPTIONS":
        return jsonify({}), 200

    start_time = time.time()

    # --- Get the input ---
    data = request.get_json()
    if not data or "prompt" not in data:
        return jsonify({"error": "Please provide a 'prompt' field in your JSON body."}), 400

    prompt = data.get("prompt", "")
    input_id = data.get("input_id", str(uuid.uuid4())[:8])

    # --- Step 1: Language Detection ---
    language = detect_language(prompt)

    # --- Step 2: Rule-Based Detection ---
    rule_result = rule_detector.analyze(prompt)
    rule_score = rule_result["score"]
    rule_reasons = rule_result["reasons"]

    # --- Step 3: Semantic / ML Detection ---
    semantic_result = semantic_detector.analyze(prompt)
    semantic_score = semantic_result["score"]
    semantic_reasons = semantic_result["reasons"]

    # --- Step 4: PII Detection ---
    pii_result = pii_analyzer.analyze(prompt)
    pii_entities = pii_result["entities"]
    safe_text_after_pii = pii_result["anonymized_text"]
    pii_score = pii_result["pii_score"]

    # --- Step 5: Policy Engine Decision ---
    policy_result = policy_engine.decide(
        rule_score=rule_score,
        semantic_score=semantic_score,
        pii_score=pii_score,
        pii_entities=pii_entities,
        rule_reasons=rule_reasons,
        semantic_reasons=semantic_reasons,
    )
    decision = policy_result["decision"]
    final_risk = policy_result["final_risk"]
    reason_codes = policy_result["reason_codes"]

    # --- Step 6: Determine safe output ---
    if decision == "BLOCK":
        safe_text = None
    elif decision == "MASK":
        safe_text = safe_text_after_pii
    else:
        safe_text = prompt

    # --- Step 7: Calculate latency ---
    latency_ms = round((time.time() - start_time) * 1000, 2)

    # --- Step 8: Build the response ---
    response = {
        "input_id": input_id,
        "language": language,
        "rule_score": round(rule_score, 4),
        "semantic_score": round(semantic_score, 4),
        "pii_entities": pii_entities,
        "final_risk": round(final_risk, 4),
        "decision": decision,
        "safe_text": safe_text,
        "reason_codes": reason_codes,
        "latency_ms": latency_ms,
    }

    # --- Step 9: Save to audit log ---
    audit_logger.log(input_id, prompt, response)

    return jsonify(response)


@app.route("/health", methods=["GET"])
def health():
    """Health check for monitoring."""
    return jsonify({"status": "ok", "message": "All systems operational"})


# ---------- Run ----------
if __name__ == "__main__":
    print("=" * 50)
    print(" LLM Security Gateway - Starting Up")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5001, debug=True)
