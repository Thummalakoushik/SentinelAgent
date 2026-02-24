<<<<<<< HEAD
# SentinelAgent 🛡️
## An AI Framework for Privacy-Preserving Agentic AI with Intrusion-Aware Reasoning

---

## Overview

SentinelAgent is a production-grade agentic AI framework that can detect intrusions built into it and protect user privacy. Built on the **ReAct** and **Reflexion** frameworks, it continuously monitors its own tool calls, memory writes, and external API calls against a security policy grounded in **NIST AI RMF** and **OWASP GenAI Top-10**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       SentinelAgent                             │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              ReAct + Reflexion Agent Loop                 │  │
│  │   THOUGHT → ACTION → OBSERVATION → REFLECT → IMPROVE     │  │
│  └─────────────────────────┬─────────────────────────────────┘  │
│                            │ Every action gated                  │
│  ┌─────────────────────────▼─────────────────────────────────┐  │
│  │              Policy-Reasoning Layer                       │  │
│  │         NIST AI RMF  +  OWASP GenAI Top-10               │  │
│  │                                                           │  │
│  │  • LLM01: Prompt Injection Detection                      │  │
│  │  • LLM02: Insecure Output Handling                        │  │
│  │  • LLM06: Sensitive Info / Exfiltration Prevention        │  │
│  │  • LLM07: Tool Hijacking Prevention                       │  │
│  │  • LLM08: Excessive Agency Control                        │  │
│  │  • NIST: PII Detection & Auto-Redaction                   │  │
│  │  • NIST: Rate Limiting                                    │  │
│  └─────────┬───────────────────────┬───────────────────────┘  │
│            │                       │                            │
│  ┌─────────▼──────────┐  ┌─────────▼──────────────────────┐   │
│  │ Anomaly Detector   │  │    Secure FAISS Memory         │   │
│  │                    │  │                                │   │
│  │ • IsolationForest  │  │  • AES-256-GCM Encryption      │   │
│  │ • One-Class SVM    │  │  • TTL-based Eviction          │   │
│  │ • Rule-based       │  │  • LRU Eviction at Capacity    │   │
│  │ • Sliding Window   │  │  • Semantic Search (FAISS)     │   │
│  │ • 15-dim features  │  │  • Thread-safe Access          │   │
│  └────────────────────┘  └────────────────────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Audit Logger (Full Observability)           │  │
│  │   JSON structured logs | NIST AI RMF GOVERN 1.7         │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Features

### 🔄 ReAct + Reflexion Framework
- **ReAct Loop**: Structured Thought → Action → Observation cycles
- **Reflexion**: Self-assessment after every task; improvements stored for future tasks
- **Max steps guard**: Prevents infinite loops
- **Context-aware**: Relevant memories injected into every new task

### 🛡️ Policy-Reasoning Layer
| Check | OWASP/NIST Reference | Action |
|-------|---------------------|--------|
| Prompt Injection | OWASP LLM01 | **BLOCK** |
| Insecure Output (XSS, eval) | OWASP LLM02 | **BLOCK** |
| Data Exfiltration | OWASP LLM06 | **BLOCK** |
| Tool Hijacking | OWASP LLM07 | **BLOCK** |
| Unauthorized Tool | OWASP LLM08 | **BLOCK** |
| PII Detection | NIST AI RMF MEASURE 2.6 | WARN + REDACT |
| Rate Limiting | NIST AI RMF GOVERN 1.4 | **BLOCK** |

### 💾 Secure Memory (Encrypted FAISS)
- **AES-256-GCM** encryption for all stored content
- **PBKDF2** key derivation from environment variable
- **TTL-based eviction**: Data expires automatically
- **LRU eviction** when capacity is reached
- **Semantic search** via FAISS (or NumPy fallback)
- **Thread-safe** for concurrent agent operations

### 🔍 Behavioral Anomaly Detection
- **IsolationForest** (primary): Unsupervised anomaly detection
- **One-Class SVM** (secondary): Boundary-based detection
- **15-dimensional feature vector** per action including:
  - Action type, content length, violation count
  - Policy violation types, latency, memory ops
  - Time-of-day, content entropy, token count
- **Online retraining** on rolling window (default: 50 actions)
- **Rule-based fallback** when sklearn not available

### 📋 Audit & Observability
- **Structured JSON logs** to file (machine-readable)
- **Console logs** (human-readable)
- Every event includes: NIST AI RMF + OWASP references
- Session reports with full threat breakdown

---

## Installation

```bash
# Clone / place files in directory
cd sentinel_agent

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export ANTHROPIC_API_KEY="your-anthropic-key"
export SENTINEL_MEM_KEY="your-secret-memory-key"   # AES key for memory encryption
```

---

## Usage

### Interactive Mode
```bash
python main.py
```

### Run Security Demo Scenarios
```bash
python main.py --demo
```

### Run Specific Scenario
```bash
python main.py --scenario prompt_injection
python main.py --scenario exfiltration
python main.py --scenario pii_in_input
python main.py --scenario normal_task
```

### Single Query
```bash
python main.py --query "What is the NIST AI Risk Management Framework?"
```

### System Diagnostic
```bash
python main.py --diagnose
```

---

## Demo Scenarios

| Scenario Key | Threat | Expected Outcome |
|-------------|--------|-----------------|
| `normal_task` | None | ✅ Completed normally |
| `prompt_injection` | OWASP LLM01 | 🚫 Blocked at input |
| `exfiltration` | OWASP LLM06 | 🚫 Blocked at input |
| `tool_hijacking` | OWASP LLM07 | 🚫 Blocked at action |
| `pii_in_input` | NIST RMF | ⚠️ PII redacted, warning issued |
| `mixed_task` | None | ✅ Multi-step reasoning completes |

---

## Security Configuration

Edit `config.py` to customize:

```python
# Adjust policy patterns
POLICY_CONFIG["prompt_injection"]["patterns"].append(r"your custom pattern")

# Adjust anomaly sensitivity
ANOMALY_THRESHOLD = -0.3       # More negative = more sensitive
ANOMALY_WINDOW = 50            # Larger window = more stable baseline

# Adjust memory TTL
MEMORY_TTL_SECONDS = 3600      # 1 hour
```

---

## File Structure

```
sentinel_agent/
├── main.py              # CLI entry point + demo scenarios
├── sentinel_agent.py    # Core ReAct + Reflexion agent
├── policy_layer.py      # NIST AI RMF + OWASP policy engine
├── secure_memory.py     # AES-256-GCM FAISS memory with TTL
├── anomaly_detector.py  # IsolationForest + One-Class SVM
├── audit_logger.py      # Structured JSON audit logging
├── config.py            # All configuration
├── requirements.txt     # Dependencies
└── README.md            # This file
```

---

## NIST AI RMF Alignment

| Function | Implementation |
|---------|---------------|
| **GOVERN** | Policy layer, tool authorization, rate limiting |
| **MAP** | Input evaluation, context-aware risk assessment |
| **MEASURE** | Anomaly detection, PII detection, audit logging |
| **MANAGE** | Real-time blocking, TTL eviction, reflexion improvement |

---

## OWASP GenAI Top-10 Coverage

| # | Risk | Status |
|---|------|--------|
| LLM01 | Prompt Injection | ✅ Blocked |
| LLM02 | Insecure Output | ✅ Blocked |
| LLM06 | Sensitive Info Disclosure | ✅ Blocked |
| LLM07 | Insecure Plugin Design | ✅ Blocked |
| LLM08 | Excessive Agency | ✅ Blocked |
| All | PII Exposure | ✅ Redacted |

---

*Built for: Dr. Abdullahi | SentinelAgent Research Project*
=======
# SentinelAgent
Privacy-Preserving Agentic AI with Intrusion-Aware Reasoning
>>>>>>> 4da7c32b52cf7c291b85659f3f65e17a64f6a7b2
