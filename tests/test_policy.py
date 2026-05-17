"""
test_policy.py - Tests for the Policy Engine
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.policy.policy_engine import PolicyEngine

def test_policy():
    engine = PolicyEngine()
    print("\n=== Policy Engine Tests ===")

    # ALLOW: low risk, no PII
    r = engine.decide(0.0, 0.1, 0.0, [], [], [])
    status = "PASS" if r["decision"] == "ALLOW" else "FAIL"
    print(f"  [{status}] Low risk → {r['decision']} (risk={r['final_risk']:.2f})")

    # MASK: low attack risk but has PII
    r = engine.decide(0.0, 0.1, 0.3, [{"type": "EMAIL_ADDRESS"}], [], [])
    status = "PASS" if r["decision"] == "MASK" else "FAIL"
    print(f"  [{status}] Has PII → {r['decision']} (risk={r['final_risk']:.2f})")

    # BLOCK: high attack risk
    r = engine.decide(0.8, 0.9, 0.0, [], ["PROMPT_INJECTION_IGNORE"], ["SEMANTIC_INJECTION"])
    status = "PASS" if r["decision"] == "BLOCK" else "FAIL"
    print(f"  [{status}] Attack → {r['decision']} (risk={r['final_risk']:.2f})")

    # BLOCK: secret extraction
    r = engine.decide(0.6, 0.7, 0.0, [], ["SECRET_EXTRACTION"], [])
    status = "PASS" if r["decision"] == "BLOCK" else "FAIL"
    print(f"  [{status}] Secret → {r['decision']} (risk={r['final_risk']:.2f})")

if __name__ == "__main__":
    test_policy()
    print("\n✓ All policy tests done.")
