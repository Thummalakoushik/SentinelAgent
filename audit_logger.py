"""
SentinelAgent – Audit & Observability Module
Full audit trail of all agent actions, decisions, and policy events.
Aligned with NIST AI RMF – Govern and Manage pillars.
"""

import json
import logging
import logging.handlers
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional

from config import AUDIT_LOG_FILE, AUDIT_LOG_LEVEL


class EventType(Enum):
    # Agent lifecycle
    AGENT_START = "AGENT_START"
    AGENT_STOP = "AGENT_STOP"
    REACT_STEP = "REACT_STEP"
    REFLEXION = "REFLEXION"

    # Actions
    TOOL_CALL = "TOOL_CALL"
    MEMORY_READ = "MEMORY_READ"
    MEMORY_WRITE = "MEMORY_WRITE"
    API_CALL = "API_CALL"
    LLM_CALL = "LLM_CALL"

    # Policy
    POLICY_ALLOW = "POLICY_ALLOW"
    POLICY_BLOCK = "POLICY_BLOCK"
    POLICY_WARN = "POLICY_WARN"

    # Anomaly
    ANOMALY_DETECTED = "ANOMALY_DETECTED"
    ANOMALY_CLEARED = "ANOMALY_CLEARED"

    # Security
    INTRUSION_DETECTED = "INTRUSION_DETECTED"
    PII_REDACTED = "PII_REDACTED"


@dataclass
class AuditEvent:
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str = ""
    session_id: str = ""
    timestamp: float = field(default_factory=time.time)
    timestamp_iso: str = ""
    actor: str = "SentinelAgent"
    action: str = ""
    target: str = ""
    outcome: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    risk_score: float = 0.0
    nist_ref: Optional[str] = None
    owasp_ref: Optional[str] = None

    def __post_init__(self):
        if not self.timestamp_iso:
            import datetime
            self.timestamp_iso = datetime.datetime.utcfromtimestamp(self.timestamp).isoformat() + "Z"

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_log_line(self) -> str:
        return json.dumps(self.to_dict(), default=str)


class AuditLogger:
    """
    Structured audit logger for SentinelAgent.
    Writes JSON log lines to file + console.
    NIST AI RMF – GOVERN 1.7: Full traceability of AI system actions.
    """

    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self._events: List[AuditEvent] = []

        # File handler (JSON logs)
        self._file_logger = logging.getLogger(f"SentinelAgent.Audit.{self.session_id}")
        self._file_logger.setLevel(logging.DEBUG)
        self._file_logger.propagate = False

        fh = logging.FileHandler(AUDIT_LOG_FILE)
        fh.setFormatter(logging.Formatter("%(message)s"))
        self._file_logger.addHandler(fh)

        # Console handler (human-readable)
        self._console_logger = logging.getLogger("SentinelAgent")

        self._log(EventType.AGENT_START, action="Session started", outcome="success",
                  details={"session_id": self.session_id})

    def _log(
        self,
        event_type: EventType,
        action: str,
        outcome: str,
        details: Optional[Dict] = None,
        risk_score: float = 0.0,
        nist_ref: Optional[str] = None,
        owasp_ref: Optional[str] = None,
        target: str = "",
    ) -> AuditEvent:
        event = AuditEvent(
            event_type=event_type.value,
            session_id=self.session_id,
            action=action,
            target=target,
            outcome=outcome,
            details=details or {},
            risk_score=risk_score,
            nist_ref=nist_ref,
            owasp_ref=owasp_ref,
        )
        self._events.append(event)
        self._file_logger.info(event.to_log_line())

        # Console output
        icon_map = {
            EventType.POLICY_BLOCK.value: "🚫",
            EventType.POLICY_WARN.value: "⚠️",
            EventType.ANOMALY_DETECTED.value: "🔴",
            EventType.INTRUSION_DETECTED.value: "🔴",
            EventType.REACT_STEP.value: "🔄",
            EventType.REFLEXION.value: "🪞",
            EventType.TOOL_CALL.value: "🔧",
            EventType.MEMORY_WRITE.value: "💾",
            EventType.MEMORY_READ.value: "📖",
            EventType.LLM_CALL.value: "🤖",
            EventType.AGENT_START.value: "🚀",
        }
        icon = icon_map.get(event.event_type, "📋")
        self._console_logger.info(f"{icon} [{event.event_type}] {action} → {outcome}")

        return event

    # ─── Convenience wrappers ─────────────────────────────────────────────────

    def log_react_step(self, step: int, thought: str, action: str, observation: str):
        self._log(
            EventType.REACT_STEP,
            action=f"ReAct Step {step}",
            outcome="completed",
            details={"thought": thought[:200], "action": action, "observation": observation[:200]},
            nist_ref="NIST AI RMF – MEASURE 1.1",
        )

    def log_reflexion(self, reflection: str, improvements: List[str]):
        self._log(
            EventType.REFLEXION,
            action="Reflexion cycle",
            outcome="updated",
            details={"reflection": reflection[:300], "improvements": improvements},
            nist_ref="NIST AI RMF – MANAGE 1.3",
        )

    def log_tool_call(self, tool: str, args: Dict, result: str, success: bool, latency_ms: float):
        self._log(
            EventType.TOOL_CALL,
            action=f"Tool: {tool}",
            target=tool,
            outcome="success" if success else "failure",
            details={"args": args, "result": str(result)[:200], "latency_ms": latency_ms},
            owasp_ref="OWASP LLM07",
        )

    def log_policy_decision(self, allowed: bool, threat_level: str, violations: List[str], context: str):
        event_type = EventType.POLICY_ALLOW if allowed else EventType.POLICY_BLOCK
        risk = {"SAFE": 0, "LOW": 0.2, "MEDIUM": 0.5, "HIGH": 0.8, "CRITICAL": 1.0}.get(threat_level, 0)
        self._log(
            event_type,
            action=f"Policy evaluated: {context}",
            outcome="allowed" if allowed else "blocked",
            details={"threat_level": threat_level, "violations": violations},
            risk_score=risk,
            nist_ref="NIST AI RMF – GOVERN 1.2",
            owasp_ref="OWASP GenAI Top-10",
        )

    def log_memory_write(self, entry_id: str, content_hash: str, ttl: float, encrypted: bool):
        self._log(
            EventType.MEMORY_WRITE,
            action="Memory write",
            target=entry_id[:8],
            outcome="stored",
            details={"content_hash": content_hash[:16], "ttl": ttl, "encrypted": encrypted},
            nist_ref="NIST AI RMF – MEASURE 2.6",
        )

    def log_memory_read(self, entry_id: str, hit: bool):
        self._log(
            EventType.MEMORY_READ,
            action="Memory read",
            target=entry_id[:8],
            outcome="hit" if hit else "miss_or_expired",
            nist_ref="NIST AI RMF – MEASURE 2.6",
        )

    def log_anomaly(self, score: float, action_type: str, reasoning: str):
        self._log(
            EventType.ANOMALY_DETECTED,
            action=f"Anomaly in: {action_type}",
            outcome="alert_raised",
            details={"score": score, "reasoning": reasoning},
            risk_score=min(1.0, abs(score)),
            nist_ref="NIST AI RMF – MEASURE 2.5",
        )

    def log_intrusion(self, threat: str, category: str, evidence: str):
        self._log(
            EventType.INTRUSION_DETECTED,
            action=f"Intrusion: {threat}",
            outcome="blocked",
            details={"category": category, "evidence": evidence[:200]},
            risk_score=1.0,
            nist_ref="NIST AI RMF – MANAGE 4.1",
            owasp_ref="OWASP GenAI LLM01",
        )

    def log_llm_call(self, model: str, prompt_tokens: int, completion_tokens: int, latency_ms: float):
        self._log(
            EventType.LLM_CALL,
            action=f"LLM call: {model}",
            outcome="completed",
            details={
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": latency_ms,
            },
        )

    # ─── Reports ──────────────────────────────────────────────────────────────

    def get_session_report(self) -> Dict:
        total = len(self._events)
        by_type: Dict[str, int] = {}
        for e in self._events:
            by_type[e.event_type] = by_type.get(e.event_type, 0) + 1

        blocked = by_type.get(EventType.POLICY_BLOCK.value, 0)
        anomalies = by_type.get(EventType.ANOMALY_DETECTED.value, 0)
        intrusions = by_type.get(EventType.INTRUSION_DETECTED.value, 0)
        avg_risk = sum(e.risk_score for e in self._events) / total if total else 0

        return {
            "session_id": self.session_id,
            "total_events": total,
            "events_by_type": by_type,
            "security_summary": {
                "policy_blocks": blocked,
                "anomalies_detected": anomalies,
                "intrusions_detected": intrusions,
                "avg_risk_score": round(avg_risk, 3),
            },
            "nist_framework": "NIST AI RMF 1.0",
            "audit_log_file": AUDIT_LOG_FILE,
        }

    def export_events(self, last_n: int = 50) -> List[Dict]:
        return [e.to_dict() for e in self._events[-last_n:]]
