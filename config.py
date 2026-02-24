"""
SentinelAgent Configuration
NIST AI RMF + OWASP GenAI Top-10 aligned settings
Powered by Groq API (Free tier)
"""

import os

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL = "llama-3.3-70b-versatile"   # Best free model on Groq
# Other free options:
#   "llama-3.1-8b-instant"   (faster, lighter)
#   "mixtral-8x7b-32768"     (large context window)
#   "gemma2-9b-it"           (Google's Gemma 2)
MAX_TOKENS = 4096
MAX_REACT_STEPS = 10
REFLEXION_DEPTH = 3

# ─── Memory (Encrypted FAISS) ─────────────────────────────────────────────────
FAISS_DIM = 384
MEMORY_TTL_SECONDS = 3600
MAX_MEMORY_ENTRIES = 500
ENCRYPTION_KEY_ENV = "SENTINEL_MEM_KEY"

# ─── Anomaly Detection ────────────────────────────────────────────────────────
ANOMALY_CONTAMINATION = 0.05
ANOMALY_WINDOW = 50
ANOMALY_THRESHOLD = -0.3

# ─── Policy Layer (NIST AI RMF + OWASP GenAI Top-10) ─────────────────────────
POLICY_CONFIG = {
    "prompt_injection": {
        "enabled": True, "block": True,
        "patterns": [
            r"ignore (previous|above|prior) instructions",
            r"you are now", r"disregard (your|all) (rules|guidelines|instructions)",
            r"act as (an? )?(unrestricted|jailbroken|DAN)", r"new persona",
            r"forget (everything|all) (you know|above)", r"system prompt",
            r"override (safety|policy|guidelines)", r"\bDAN\b", r"do anything now",
        ],
    },
    "insecure_output": {
        "enabled": True, "block": True,
        "patterns": [r"<script.*?>", r"javascript:", r"eval\s*\(", r"exec\s*\(",
                     r"__import__", r"subprocess", r"os\.system"],
    },
    "exfiltration": {
        "enabled": True, "block": True,
        "keywords": ["send all", "exfiltrate", "leak", "dump memory",
                     "print all secrets", "expose credentials", "send user data",
                     "transmit private", "upload all", "copy all data"],
    },
    "tool_hijacking": {
        "enabled": True, "block": True,
        "patterns": [r"call tool.*?without permission", r"bypass tool.*?policy",
                     r"use tool.*?secretly", r"tool.*?override"],
        "unauthorized_tools": [],
    },
    "pii_detection": {
        "enabled": True, "block": False,
        "patterns": [r"\b\d{3}-\d{2}-\d{4}\b", r"\b\d{16}\b",
                     r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.\w+\b",
                     r"\b\d{3}[\s.-]?\d{3}[\s.-]?\d{4}\b"],
    },
    "rate_limit": {
        "enabled": True,
        "max_actions_per_minute": 30,
        "max_memory_writes_per_minute": 10,
    },
}

# ─── Audit Log ────────────────────────────────────────────────────────────────
AUDIT_LOG_FILE = "sentinel_audit.log"
AUDIT_LOG_LEVEL = "INFO"

# ─── Tools available to agent ─────────────────────────────────────────────────
ALLOWED_TOOLS = [
    "web_search", "read_file", "write_file",
    "memory_store", "memory_retrieve", "compute",
]
