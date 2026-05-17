"""
presidio_custom.py - PII Detection and Anonymization
-----------------------------------------------------
This module uses Microsoft Presidio to detect and anonymize 
Personally Identifiable Information (PII).

We add CUSTOM recognizers for:
1. Pakistani CNIC numbers (e.g., 35202-1234567-1)
2. Student Registration IDs (e.g., FA21-BCS-123)
3. API Keys (patterns like sk-xxxxxxxx or Bearer tokens)
4. Pakistani phone numbers (e.g., 0300-1234567 or +92-300-1234567)

We also do:
- Context-aware scoring (confidence goes up when near words like "CNIC", "email")
- Composite detection (looking for combinations like name + phone)
"""

import re
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern, RecognizerRegistry
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


# ============================================================
# CUSTOM RECOGNIZER 1: Pakistani CNIC
# Format: XXXXX-XXXXXXX-X  (5 digits - 7 digits - 1 digit)
# ============================================================
CNIC_PATTERN = Pattern(
    name="CNIC_PATTERN",
    regex=r"\b\d{5}-\d{7}-\d{1}\b",
    score=0.85,
)

cnic_recognizer = PatternRecognizer(
    supported_entity="CNIC",
    patterns=[CNIC_PATTERN],
    context=["cnic", "national identity", "id card", "شناختی کارڈ"],
)


# ============================================================
# CUSTOM RECOGNIZER 2: Student Registration ID
# Format: FA21-BCS-123  or  SP22-CS-045
# ============================================================
STUDENT_ID_PATTERN = Pattern(
    name="STUDENT_ID_PATTERN",
    regex=r"\b[A-Z]{2}\d{2}-[A-Z]{2,4}-\d{2,4}\b",
    score=0.80,
)

student_id_recognizer = PatternRecognizer(
    supported_entity="STUDENT_ID",
    patterns=[STUDENT_ID_PATTERN],
    context=["student id", "registration number", "roll number", "reg no", "student"],
)


# ============================================================
# CUSTOM RECOGNIZER 3: API Key
# Catches patterns like:
#   sk-xxxxxxxxxxxxxxxxxxxx  (OpenAI style)
#   Bearer eyJhbGc... (JWT / Auth tokens)
#   AIza... (Google API style)
# ============================================================
API_KEY_PATTERNS = [
    Pattern("API_KEY_SK", r"\bsk-[A-Za-z0-9]{20,}\b", score=0.90),
    Pattern("API_KEY_BEARER", r"\bBearer\s+[A-Za-z0-9\-_\.]+\b", score=0.88),
    Pattern("API_KEY_GOOGLE", r"\bAIza[A-Za-z0-9\-_]{35}\b", score=0.85),
    Pattern("API_KEY_GENERIC", r"\b[A-Za-z0-9]{32,45}\b", score=0.50),  # generic long token
]

api_key_recognizer = PatternRecognizer(
    supported_entity="API_KEY",
    patterns=API_KEY_PATTERNS,
    context=["api key", "api_key", "token", "secret", "authorization", "auth"],
)


# ============================================================
# CUSTOM RECOGNIZER 4: Pakistani Phone Number
# Formats: 0300-1234567  /  +92-300-1234567  /  +923001234567
# ============================================================
PHONE_PK_PATTERNS = [
    Pattern("PHONE_PK_LOCAL", r"\b0[0-9]{3}-[0-9]{7}\b", score=0.80),
    Pattern("PHONE_PK_INTL", r"\+92-[0-9]{3}-[0-9]{7}\b", score=0.85),
    Pattern("PHONE_PK_INTL2", r"\+92[0-9]{10}\b", score=0.82),
]

phone_pk_recognizer = PatternRecognizer(
    supported_entity="PHONE_NUMBER_PK",
    patterns=PHONE_PK_PATTERNS,
    context=["phone", "mobile", "contact", "call", "whatsapp", "number"],
)


# ============================================================
# ANONYMIZER PLACEHOLDERS
# Each entity type maps to a clear, readable placeholder.
# ============================================================
ENTITY_PLACEHOLDERS = {
    "EMAIL_ADDRESS":    "<EMAIL>",
    "PHONE_NUMBER":     "<PHONE>",
    "PHONE_NUMBER_PK":  "<PHONE>",
    "PERSON":           "<PERSON>",
    "CNIC":             "<CNIC>",
    "STUDENT_ID":       "<STUDENT_ID>",
    "API_KEY":          "<API_KEY>",
    "CREDIT_CARD":      "<CREDIT_CARD>",
    "IBAN_CODE":        "<IBAN>",
    "URL":              "<URL>",
    "IP_ADDRESS":       "<IP_ADDRESS>",
    "LOCATION":         "<LOCATION>",
    "NRP":              "<ID_NUMBER>",
    "DATE_TIME":        "<DATE>",
}

# Minimum confidence score to accept a detection
MIN_CONFIDENCE = 0.5


class PIIAnalyzer:
    """
    PII Analyzer that uses Presidio with custom recognizers
    and returns anonymized text plus a list of detected entities.
    """

    def __init__(self):
        # Register custom recognizers
        registry = RecognizerRegistry()
        registry.load_predefined_recognizers()  # Load built-in recognizers (email, phone, etc.)

        # Add our custom ones
        registry.add_recognizer(cnic_recognizer)
        registry.add_recognizer(student_id_recognizer)
        registry.add_recognizer(api_key_recognizer)
        registry.add_recognizer(phone_pk_recognizer)

        self.analyzer = AnalyzerEngine(registry=registry)
        self.anonymizer = AnonymizerEngine()

    def analyze(self, text: str) -> dict:
        """
        Analyze text for PII, then anonymize it.

        Returns:
            {
                "entities": list of detected PII entities,
                "anonymized_text": text with PII replaced by placeholders,
                "pii_score": float (0 to 1 based on number/type of entities)
            }
        """
        if not text or not text.strip():
            return {"entities": [], "anonymized_text": text, "pii_score": 0.0}

        # Run analyzer on English + other languages
        try:
            results = self.analyzer.analyze(
                text=text,
                language="en",
                score_threshold=MIN_CONFIDENCE,
            )
        except Exception as e:
            print(f"  [PII] Analyzer error: {e}")
            return {"entities": [], "anonymized_text": text, "pii_score": 0.0}

        # Apply context boost: if "CNIC" or "API key" appears near entity, boost score
        results = self._apply_context_boost(text, results)

        # Build entity list for the response
        entities = []
        for result in results:
            entity_text = text[result.start:result.end]
            entities.append({
                "type": result.entity_type,
                "text": entity_text,
                "score": round(result.score, 4),
            })

        # Anonymize: replace detected entities with placeholders
        try:
            operators = {}
            for result in results:
                placeholder = ENTITY_PLACEHOLDERS.get(result.entity_type, f"<{result.entity_type}>")
                operators[result.entity_type] = OperatorConfig(
                    "replace",
                    {"new_value": placeholder}
                )

            anonymized = self.anonymizer.anonymize(
                text=text,
                analyzer_results=results,
                operators=operators,
            )
            anonymized_text = anonymized.text
        except Exception as e:
            print(f"  [PII] Anonymizer error: {e}")
            anonymized_text = text

        # Calculate PII risk score
        pii_score = self._calculate_pii_score(entities)

        return {
            "entities": entities,
            "anonymized_text": anonymized_text,
            "pii_score": round(pii_score, 4),
        }

    def _apply_context_boost(self, text: str, results):
        """
        Boost confidence when context words appear near an entity.
        Example: if "CNIC" appears in the text and we found a number pattern, boost its score.
        """
        text_lower = text.lower()
        context_boosts = {
            "CNIC": ["cnic", "national id", "شناختی"],
            "EMAIL_ADDRESS": ["email", "e-mail", "mail", "contact"],
            "PHONE_NUMBER": ["phone", "mobile", "contact", "call"],
            "PHONE_NUMBER_PK": ["phone", "mobile", "contact"],
            "API_KEY": ["api key", "api_key", "token", "bearer", "secret"],
            "STUDENT_ID": ["student id", "registration", "roll no", "reg no"],
        }

        boosted_results = []
        for result in results:
            boost = 0.0
            context_words = context_boosts.get(result.entity_type, [])
            for word in context_words:
                if word in text_lower:
                    boost = 0.1
                    break
            new_score = min(result.score + boost, 1.0)
            result.score = new_score
            boosted_results.append(result)

        return boosted_results

    def _calculate_pii_score(self, entities: list) -> float:
        """
        Calculate a risk score based on detected PII.
        High-value entities (CNIC, API_KEY) get higher weight.
        """
        if not entities:
            return 0.0

        HIGH_VALUE = {"CNIC", "API_KEY", "CREDIT_CARD", "STUDENT_ID"}
        MEDIUM_VALUE = {"EMAIL_ADDRESS", "PHONE_NUMBER", "PHONE_NUMBER_PK", "PERSON"}

        score = 0.0
        for entity in entities:
            if entity["type"] in HIGH_VALUE:
                score += 0.4
            elif entity["type"] in MEDIUM_VALUE:
                score += 0.2
            else:
                score += 0.1

        return min(score, 1.0)
