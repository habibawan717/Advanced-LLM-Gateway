"""
language.py - Language Detection Utility
-----------------------------------------
Detects the language of the input text.
Supports: English, Urdu, Korean, Arabic, Hindi, and mixed.
"""

import re


# Simple script-based language detection (no extra library needed)
# Each language has a unique character range in Unicode.

def detect_language(text: str) -> str:
    """
    Detect the primary language of a text string.
    Returns a language code: 'en', 'ur', 'ko', 'ar', 'hi', 'mixed', 'unknown'
    """
    if not text or not text.strip():
        return "unknown"

    # Count characters from each script
    urdu_chars = len(re.findall(r"[\u0600-\u06FF]", text))      # Arabic/Urdu unicode block
    korean_chars = len(re.findall(r"[\uAC00-\uD7AF\u1100-\u11FF]", text))  # Hangul
    hindi_chars = len(re.findall(r"[\u0900-\u097F]", text))      # Devanagari
    arabic_chars = len(re.findall(r"[\u0600-\u065F\u066A-\u06FF]", text))  # Arabic (stricter)
    latin_chars = len(re.findall(r"[a-zA-Z]", text))

    total = max(len(text.strip()), 1)

    # Determine dominant script
    scores = {
        "ur": urdu_chars / total,
        "ko": korean_chars / total,
        "hi": hindi_chars / total,
        "en": latin_chars / total,
    }

    dominant = max(scores, key=scores.get)
    dominant_score = scores[dominant]

    # If multiple scripts present, it's mixed
    non_zero = sum(1 for v in scores.values() if v > 0.05)
    if non_zero > 1:
        return "mixed"

    if dominant_score < 0.1:
        return "unknown"

    return dominant
