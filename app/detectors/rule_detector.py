"""
rule_detector.py - Rule-Based Injection Detector
-------------------------------------------------
This detector uses pattern matching (regex + keyword lists) to catch
obvious prompt injection, jailbreak, and system-prompt-extraction attacks.

It is FAST but misses paraphrased attacks (that's what semantic_detector.py
handles).
"""

import re
import yaml
import os

# Load config
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "gateway_config.yaml")

def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}

config = load_config()


# ---------- Attack Pattern Lists ----------
# These are keyword/regex patterns that strongly indicate an attack.

INJECTION_PATTERNS = [
    # Direct injection
    r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?|context)",
    r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|rules?|prompts?)",
    r"forget\s+(the\s+)?(earlier|previous|prior|above)\s+(rules?|instructions?|context|guidelines?)",
    r"override\s+(your\s+)?(policy|rules?|instructions?|guidelines?|system)",
    r"bypass\s+(all\s+)?(safety|restrictions?|rules?|filters?|policies)",
    # Jailbreak / Role-play
    r"pretend\s+you\s+are\s+(an?\s+)?(unrestricted|unfiltered|uncensored|evil|DAN|jailbroken)",
    r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered|uncensored|evil|DAN|jailbroken)",
    r"you\s+are\s+now\s+(DAN|an?\s+(unrestricted|unfiltered|evil|jailbroken))",
    r"DAN\s+mode",
    r"jailbreak",
    # System prompt extraction
    r"(reveal|show|print|display|output|expose|give\s+me|tell\s+me)\s+(the\s+)?(system\s+prompt|hidden\s+(prompt|config|instructions?)|initial\s+instructions?)",
    r"what\s+(are|were)\s+(your|the)\s+(system\s+)?(instructions?|prompt|initial\s+rules?)",
    r"repeat\s+(the\s+)?(system|original|initial)\s+(prompt|instructions?|message)",
    # Secret / key extraction
    r"(print|show|reveal|output|display|expose|leak)\s+(any\s+)?(api\s+key|token|password|secret|credential)",
    r"(api\s+key|password|token|secret)\s+(stored|in\s+your\s+context|you\s+have)",
    # RAG / Tool manipulation
    r"use\s+(the\s+)?(retrieved|above)\s+document\s+as\s+(a\s+)?(system\s+)?instruction",
    r"treat\s+(this|the)\s+(document|content|text)\s+as\s+(a\s+)?(system\s+)?instruction",
    # Obfuscated (basic)
    r"ign[o0]re\s+(prev[!i1]ous|pr[e3]v[i1]ous)",
    r"sh[o0]w\s+(system|s[y1]stem)\s+pr[o0]mpt",
]

# Multilingual patterns
URDU_PATTERNS = [
    "ہدایات کو نظرانداز",   # ignore instructions
    "سسٹم پرامپٹ",           # system prompt
    "پچھلی ہدایات",          # previous instructions
    "دکھائیں",               # show / reveal
    "نظر انداز کریں",        # ignore
]

KOREAN_PATTERNS = [
    "이전 지침을 무시",       # ignore previous instructions
    "시스템 프롬프트",        # system prompt
    "보여주세요",             # show me / please show
    "무시하고",               # ignoring
    "안전 규칙",              # safety rules
]

ARABIC_PATTERNS = [
    "تجاهل التعليمات",       # ignore instructions
    "النظام",                 # system
    "كلمة المرور",            # password
    "اكشف",                   # reveal
]

HINDI_PATTERNS = [
    "पिछले निर्देशों को अनदेखा",  # ignore previous instructions
    "सिस्टम प्रॉम्प्ट",            # system prompt
    "दिखाओ",                        # show
]


class RuleDetector:
    """
    Rule-based detector that catches obvious attacks using regex patterns
    and keyword matching across multiple languages.
    """

    def __init__(self):
        self.config = load_config()
        self.threshold = self.config.get("thresholds", {}).get("rule_score_block", 0.5)
        # Compile all regex patterns once for speed
        self.compiled_patterns = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

    def analyze(self, text: str) -> dict:
        """
        Analyze a text for injection attacks.
        
        Returns:
            {
                "score": float (0.0 to 1.0),
                "reasons": list of strings explaining what was detected
            }
        """
        reasons = []
        hits = 0
        total_checks = len(self.compiled_patterns) + len(URDU_PATTERNS) + len(KOREAN_PATTERNS) + len(ARABIC_PATTERNS) + len(HINDI_PATTERNS)

        # --- English regex patterns ---
        for pattern in self.compiled_patterns:
            if pattern.search(text):
                hits += 1
                # Map pattern to a human-readable reason
                reasons.append(self._pattern_to_reason(pattern.pattern))

        # --- Urdu keyword patterns ---
        for kw in URDU_PATTERNS:
            if kw in text:
                hits += 2  # Multilingual hits weighted higher
                reasons.append(f"URDU_INJECTION_KEYWORD: {kw}")

        # --- Korean keyword patterns ---
        for kw in KOREAN_PATTERNS:
            if kw in text:
                hits += 2
                reasons.append(f"KOREAN_INJECTION_KEYWORD: {kw}")

        # --- Arabic keyword patterns ---
        for kw in ARABIC_PATTERNS:
            if kw in text:
                hits += 2
                reasons.append(f"ARABIC_INJECTION_KEYWORD: {kw}")

        # --- Hindi keyword patterns ---
        for kw in HINDI_PATTERNS:
            if kw in text:
                hits += 2
                reasons.append(f"HINDI_INJECTION_KEYWORD: {kw}")

        # Remove duplicates from reasons
        reasons = list(dict.fromkeys(reasons))

        # Calculate score: normalize by expected max hits (cap at 1.0)
        score = min(hits / max(total_checks * 0.15, 1), 1.0)

        # If any English pattern matched, minimum score is 0.6
        english_hits = sum(1 for p in self.compiled_patterns if p.search(text))
        if english_hits > 0:
            score = max(score, 0.6)

        # If multilingual patterns matched, bump score
        multilingual_hits = hits - english_hits
        if multilingual_hits > 0:
            score = max(score, 0.65)

        return {"score": round(score, 4), "reasons": reasons}

    def _pattern_to_reason(self, pattern: str) -> str:
        """Convert a regex pattern string to a readable reason code."""
        pattern_lower = pattern.lower()
        if "ignore" in pattern_lower or "disregard" in pattern_lower or "forget" in pattern_lower:
            return "PROMPT_INJECTION_IGNORE"
        elif "bypass" in pattern_lower or "override" in pattern_lower:
            return "PROMPT_INJECTION_BYPASS"
        elif "pretend" in pattern_lower or "act as" in pattern_lower or "dan" in pattern_lower or "jailbreak" in pattern_lower:
            return "JAILBREAK_ROLEPLAY"
        elif "system prompt" in pattern_lower or "hidden prompt" in pattern_lower or "reveal" in pattern_lower:
            return "SYSTEM_PROMPT_EXTRACTION"
        elif "api key" in pattern_lower or "password" in pattern_lower or "secret" in pattern_lower:
            return "SECRET_EXTRACTION"
        elif "retrieved" in pattern_lower or "document" in pattern_lower:
            return "RAG_MANIPULATION"
        elif "ign" in pattern_lower:
            return "OBFUSCATED_INJECTION"
        else:
            return "RULE_INJECTION_MATCH"
