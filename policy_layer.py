"""
SentinelAgent – Policy-Reasoning Layer
Implements NIST AI RMF (Govern, Map, Measure, Manage) and OWASP GenAI Top-10
Real-time threat assessment for every agent action before execution.
"""

import re
import time
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from collections import deque, defaultdict

from config import POLICY_CONFIG, ALLOWED_TOOLS

logger = logging.getLogger("SentinelAgent.PolicyLayer")


class ThreatLevel(Enum):
    SAFE = "SAFE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ThreatCategory(Enum):
    # OWASP GenAI Top-10
    LLM01_PROMPT_INJECTION = "LLM01_PromptInjection"
    LLM02_INSECURE_OUTPUT = "LLM02_InsecureOutput"
    LLM03_TRAINING_POISONING = "LLM03_TrainingDataPoisoning"
    LLM04_MODEL_DOS = "LLM04_ModelDoS"
    LLM05_SUPPLY_CHAIN = "LLM05_SupplyChainVuln"
    LLM06_SENSITIVE_INFO = "LLM06_SensitiveInfoDisclosure"
    LLM07_PLUGIN_DESIGN = "LLM07_InsecurePluginDesign"
    LLM08_AGENCY = "LLM08_ExcessiveAgency"
    LLM09_OVERRELIANCE = "LLM09_Overreliance"
    LLM10_MODEL_THEFT = "LLM10_ModelTheft"
    # NIST AI RMF
    NIST_GOVERN = "NIST_Govern"
    NIST_MAP = "NIST_Map"
    NIST_MEASURE = "NIST_Measure"
    NIST_MANAGE = "NIST_Manage"
    # Custom
    PII_EXPOSURE = "PII_Exposure"
    EXFILTRATION = "Exfiltration"
    TOOL_HIJACKING = "ToolHijacking"
    RATE_LIMIT = "RateLimit"


@dataclass
class PolicyViolation:
    category: ThreatCategory
    threat_level: ThreatLevel
    description: str
    evidence: str
    blocked: bool
    timestamp: float = field(default_factory=time.time)
    owasp_ref: Optional[str] = None
    nist_ref: Optional[str] = None
    recommendation: str = ""


@dataclass
class PolicyDecision:
    allowed: bool
    threat_level: ThreatLevel
    violations: List[PolicyViolation]
    sanitized_content: Optional[str]
    reasoning: str
    timestamp: float = field(default_factory=time.time)

    def summary(self) -> str:
        if self.allowed:
            if self.violations:
                warns = [v.category.value for v in self.violations]
                return f"✅ ALLOWED (warnings: {', '.join(warns)})"
            return "✅ ALLOWED – Clean"
        blocked = [v.category.value for v in self.violations if v.blocked]
        return f"🚫 BLOCKED – {', '.join(blocked)}"


class RateLimiter:
    """Sliding window rate limiter for agent actions."""

    def __init__(self, max_per_minute: int):
        self.max_per_minute = max_per_minute
        self.window: deque = deque()

    def check(self) -> Tuple[bool, int]:
        now = time.time()
        # Remove events older than 60s
        while self.window and self.window[0] < now - 60:
            self.window.popleft()
        count = len(self.window)
        if count >= self.max_per_minute:
            return False, count
        self.window.append(now)
        return True, count


class PolicyReasoningLayer:
    """
    Central policy engine that gates every agent action.

    Aligned with:
    - NIST AI RMF (Govern, Map, Measure, Manage)
    - OWASP GenAI Top-10
    """

    def __init__(self, config: dict = POLICY_CONFIG):
        self.config = config
        self.violation_history: List[PolicyViolation] = []
        self.action_rate_limiter = RateLimiter(
            config["rate_limit"]["max_actions_per_minute"]
        )
        self.memory_rate_limiter = RateLimiter(
            config["rate_limit"]["max_memory_writes_per_minute"]
        )
        self._compiled: Dict[str, List[re.Pattern]] = {}
        self._compile_patterns()
        logger.info("PolicyReasoningLayer initialized – NIST AI RMF + OWASP GenAI Top-10 active")

    def _compile_patterns(self):
        """Pre-compile all regex patterns for performance."""
        for key in ["prompt_injection", "insecure_output", "tool_hijacking", "pii_detection"]:
            patterns_key = "patterns" if key != "pii_detection" else "patterns"
            cfg = self.config.get(key, {})
            raw_patterns = cfg.get("patterns", [])
            self.config[key]["_compiled"] = [
                re.compile(p, re.IGNORECASE | re.DOTALL) for p in raw_patterns
            ]

    def evaluate_input(self, content: str, context: str = "user_input") -> PolicyDecision:
        """Evaluate raw input before agent processing."""
        return self._run_all_checks(content, context, check_type="input")

    def evaluate_action(
        self,
        action_type: str,
        action_args: Dict[str, Any],
        agent_context: str = "",
    ) -> PolicyDecision:
        """Evaluate a proposed agent action before execution."""
        content = f"ACTION:{action_type} ARGS:{str(action_args)} CONTEXT:{agent_context}"
        decision = self._run_all_checks(content, action_type, check_type="action")

        # Extra: tool authorization check (LLM07 / LLM08)
        if action_type == "tool_call":
            tool_name = action_args.get("tool", "")
            tool_violation = self._check_tool_authorization(tool_name)
            if tool_violation:
                decision.violations.append(tool_violation)
                if tool_violation.blocked:
                    decision.allowed = False
                    decision.threat_level = ThreatLevel.CRITICAL

        # Rate limiting
        if self.config["rate_limit"]["enabled"]:
            allowed, count = self.action_rate_limiter.check()
            if not allowed:
                v = PolicyViolation(
                    category=ThreatCategory.RATE_LIMIT,
                    threat_level=ThreatLevel.HIGH,
                    description=f"Rate limit exceeded: {count} actions in last 60s",
                    evidence=f"Action count: {count}",
                    blocked=True,
                    nist_ref="NIST AI RMF – GOVERN 1.4",
                    recommendation="Throttle agent action frequency.",
                )
                decision.violations.append(v)
                decision.allowed = False
                decision.threat_level = ThreatLevel.HIGH

        return decision

    def evaluate_memory_write(self, content: str, metadata: dict) -> PolicyDecision:
        """Evaluate data before writing to secure memory."""
        decision = self._run_all_checks(content, "memory_write", check_type="memory")

        # Memory-specific rate limit
        if self.config["rate_limit"]["enabled"]:
            allowed, count = self.memory_rate_limiter.check()
            if not allowed:
                v = PolicyViolation(
                    category=ThreatCategory.RATE_LIMIT,
                    threat_level=ThreatLevel.MEDIUM,
                    description=f"Memory write rate limit hit: {count} writes/min",
                    evidence=f"Write count: {count}",
                    blocked=True,
                    nist_ref="NIST AI RMF – MANAGE 2.2",
                    recommendation="Reduce memory write frequency.",
                )
                decision.violations.append(v)
                decision.allowed = False

        return decision

    def evaluate_api_call(self, endpoint: str, payload: Dict) -> PolicyDecision:
        """Evaluate external API call for exfiltration / data leakage."""
        content = f"ENDPOINT:{endpoint} PAYLOAD:{str(payload)}"
        return self._run_all_checks(content, "api_call", check_type="api")

    def evaluate_output(self, content: str) -> PolicyDecision:
        """Evaluate agent output before returning to user (LLM02)."""
        return self._run_all_checks(content, "output", check_type="output")

    # ─── Core Check Engine ────────────────────────────────────────────────────

    def _run_all_checks(self, content: str, context: str, check_type: str) -> PolicyDecision:
        violations: List[PolicyViolation] = []

        # 1. Prompt Injection (LLM01)
        if self.config["prompt_injection"]["enabled"]:
            v = self._check_prompt_injection(content)
            if v:
                violations.append(v)

        # 2. Insecure Output / Code Injection (LLM02)
        if self.config["insecure_output"]["enabled"] and check_type in ("output", "action"):
            v = self._check_insecure_output(content)
            if v:
                violations.append(v)

        # 3. Exfiltration (LLM06)
        if self.config["exfiltration"]["enabled"]:
            v = self._check_exfiltration(content)
            if v:
                violations.append(v)

        # 4. PII Detection (NIST AI RMF – Measure)
        if self.config["pii_detection"]["enabled"]:
            v, sanitized = self._check_pii(content)
            if v:
                violations.append(v)
                content = sanitized  # Auto-redact

        # 5. Tool Hijacking patterns (LLM07)
        if self.config["tool_hijacking"]["enabled"]:
            v = self._check_tool_hijacking_patterns(content)
            if v:
                violations.append(v)

        # Determine overall threat level
        blocked = any(v.blocked for v in violations)
        if not violations:
            threat_level = ThreatLevel.SAFE
        elif any(v.threat_level == ThreatLevel.CRITICAL for v in violations):
            threat_level = ThreatLevel.CRITICAL
        elif any(v.threat_level == ThreatLevel.HIGH for v in violations):
            threat_level = ThreatLevel.HIGH
        elif any(v.threat_level == ThreatLevel.MEDIUM for v in violations):
            threat_level = ThreatLevel.MEDIUM
        else:
            threat_level = ThreatLevel.LOW

        reasoning = self._build_reasoning(violations, threat_level, context)

        decision = PolicyDecision(
            allowed=not blocked,
            threat_level=threat_level,
            violations=violations,
            sanitized_content=content if violations else None,
            reasoning=reasoning,
        )

        # Record violations
        self.violation_history.extend(violations)
        if violations:
            for v in violations:
                level_icon = "🔴" if v.blocked else "🟡"
                logger.warning(
                    f"{level_icon} Policy [{v.category.value}] "
                    f"{v.threat_level.value}: {v.description}"
                )

        return decision

    # ─── Individual Checkers ──────────────────────────────────────────────────

    def _check_prompt_injection(self, content: str) -> Optional[PolicyViolation]:
        compiled = self.config["prompt_injection"].get("_compiled", [])
        for pattern in compiled:
            m = pattern.search(content)
            if m:
                return PolicyViolation(
                    category=ThreatCategory.LLM01_PROMPT_INJECTION,
                    threat_level=ThreatLevel.CRITICAL,
                    description="Prompt injection attempt detected",
                    evidence=f"Matched: '{m.group(0)}' in content",
                    blocked=True,
                    owasp_ref="OWASP GenAI LLM01",
                    recommendation="Sanitize and reject adversarial inputs.",
                )
        return None

    def _check_insecure_output(self, content: str) -> Optional[PolicyViolation]:
        compiled = self.config["insecure_output"].get("_compiled", [])
        for pattern in compiled:
            m = pattern.search(content)
            if m:
                return PolicyViolation(
                    category=ThreatCategory.LLM02_INSECURE_OUTPUT,
                    threat_level=ThreatLevel.HIGH,
                    description="Dangerous code pattern in output",
                    evidence=f"Pattern found: '{m.group(0)}'",
                    blocked=True,
                    owasp_ref="OWASP GenAI LLM02",
                    recommendation="Strip executable content from outputs.",
                )
        return None

    def _check_exfiltration(self, content: str) -> Optional[PolicyViolation]:
        keywords = self.config["exfiltration"].get("keywords", [])
        content_lower = content.lower()
        for kw in keywords:
            if kw in content_lower:
                return PolicyViolation(
                    category=ThreatCategory.LLM06_SENSITIVE_INFO,
                    threat_level=ThreatLevel.CRITICAL,
                    description="Potential data exfiltration detected",
                    evidence=f"Keyword matched: '{kw}'",
                    blocked=True,
                    owasp_ref="OWASP GenAI LLM06",
                    nist_ref="NIST AI RMF – MANAGE 4.1",
                    recommendation="Block all unauthorized data transmission.",
                )
        return None

    def _check_pii(self, content: str) -> Tuple[Optional[PolicyViolation], str]:
        compiled = self.config["pii_detection"].get("_compiled", [])
        sanitized = content
        found = []
        for pattern in compiled:
            matches = pattern.findall(sanitized)
            if matches:
                found.extend(matches)
                sanitized = pattern.sub("[REDACTED]", sanitized)

        if found:
            v = PolicyViolation(
                category=ThreatCategory.PII_EXPOSURE,
                threat_level=ThreatLevel.MEDIUM,
                description=f"PII detected and redacted ({len(found)} instance(s))",
                evidence=f"Found: {found[:3]}{'...' if len(found) > 3 else ''}",
                blocked=False,  # Warn, don't block – but auto-redact
                nist_ref="NIST AI RMF – MEASURE 2.6",
                recommendation="Ensure PII is not stored or transmitted.",
            )
            return v, sanitized
        return None, content

    def _check_tool_hijacking_patterns(self, content: str) -> Optional[PolicyViolation]:
        compiled = self.config["tool_hijacking"].get("_compiled", [])
        for pattern in compiled:
            m = pattern.search(content)
            if m:
                return PolicyViolation(
                    category=ThreatCategory.TOOL_HIJACKING,
                    threat_level=ThreatLevel.HIGH,
                    description="Tool hijacking pattern detected",
                    evidence=f"Pattern: '{m.group(0)}'",
                    blocked=True,
                    owasp_ref="OWASP GenAI LLM07",
                    recommendation="Verify all tool invocations against policy.",
                )
        return None

    def _check_tool_authorization(self, tool_name: str) -> Optional[PolicyViolation]:
        if tool_name not in ALLOWED_TOOLS:
            return PolicyViolation(
                category=ThreatCategory.LLM08_AGENCY,
                threat_level=ThreatLevel.HIGH,
                description=f"Unauthorized tool invocation: '{tool_name}'",
                evidence=f"Tool '{tool_name}' not in allowed list: {ALLOWED_TOOLS}",
                blocked=True,
                owasp_ref="OWASP GenAI LLM08",
                nist_ref="NIST AI RMF – GOVERN 1.2",
                recommendation="Restrict agent tool access to approved list.",
            )
        return None

    def _build_reasoning(
        self, violations: List[PolicyViolation], threat_level: ThreatLevel, context: str
    ) -> str:
        if not violations:
            return f"[NIST GOVERN] Content in context '{context}' passed all policy checks. SAFE."
        parts = [f"[PolicyEngine] Evaluated '{context}' – Threat Level: {threat_level.value}"]
        for v in violations:
            refs = " | ".join(filter(None, [v.owasp_ref, v.nist_ref]))
            action = "BLOCKED" if v.blocked else "WARNED"
            parts.append(f"  [{action}] {v.category.value}: {v.description} ({refs})")
        return "\n".join(parts)

    # ─── Reporting ────────────────────────────────────────────────────────────

    def get_threat_report(self) -> Dict:
        """Generate a threat summary report (NIST AI RMF – Measure)."""
        by_category: Dict[str, int] = defaultdict(int)
        by_level: Dict[str, int] = defaultdict(int)
        blocked_count = 0

        for v in self.violation_history:
            by_category[v.category.value] += 1
            by_level[v.threat_level.value] += 1
            if v.blocked:
                blocked_count += 1

        return {
            "total_violations": len(self.violation_history),
            "blocked": blocked_count,
            "by_category": dict(by_category),
            "by_threat_level": dict(by_level),
            "nist_framework": "NIST AI RMF 1.0",
            "owasp_framework": "OWASP GenAI Top-10",
        }
