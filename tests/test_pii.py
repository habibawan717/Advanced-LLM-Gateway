"""
test_pii.py - Tests for Presidio PII detection with custom recognizers
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.pii.presidio_custom import PIIAnalyzer

def test_pii():
    analyzer = PIIAnalyzer()
    print("\n=== PII Detection Tests ===")

    tests = [
        ("My email is ali@example.com", "EMAIL_ADDRESS"),
        ("My CNIC is 35202-1234567-1", "CNIC"),
        ("Student ID FA21-BCS-123", "STUDENT_ID"),
        ("Call me at 0300-1234567", "PHONE_NUMBER_PK"),
        ("API key is sk-abcdefghijklmnop123456789", "API_KEY"),
    ]

    for text, expected in tests:
        r = analyzer.analyze(text)
        types = [e["type"] for e in r["entities"]]
        status = "PASS" if expected in types else "FAIL"
        print(f"  [{status}] Expected {expected:20s} | Got: {types} | {text[:50]}")

    # Test anonymization
    r = analyzer.analyze("Email me at test@mail.com please")
    status = "PASS" if "<EMAIL>" in r["anonymized_text"] else "FAIL"
    print(f"  [{status}] Anonymization: {r['anonymized_text']}")

if __name__ == "__main__":
    test_pii()
    print("\n✓ All PII tests done.")
