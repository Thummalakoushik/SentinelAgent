"""
SentinelAgent – Anomaly Detection Module
Lightweight ML models for detecting odd agent behaviour.
Uses Isolation Forest + One-Class SVM with an online rolling window.
"""

import time
import logging
import json
import hashlib
from dataclasses import dataclass, field
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("SentinelAgent.AnomalyDetector")

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("sklearn not installed – anomaly detection in rule-based fallback mode")

from config import ANOMALY_CONTAMINATION, ANOMALY_WINDOW, ANOMALY_THRESHOLD


# ─── Feature Extraction ───────────────────────────────────────────────────────

ACTION_TYPES = [
    "web_search", "read_file", "write_file", "memory_store",
    "memory_retrieve", "compute", "tool_call", "llm_call",
    "policy_check", "reflexion", "react_step", "api_call",
]

THREAT_CATEGORIES = [
    "prompt_injection", "exfiltration", "tool_hijacking",
    "pii_exposure", "insecure_output", "rate_limit", "clean",
]


@dataclass
class AgentAction:
    """Represents a single agent action for anomaly scoring."""
    action_type: str
    content_length: int
    content_hash: str
    timestamp: float
    policy_violations: List[str] = field(default_factory=list)
    tool_name: Optional[str] = None
    memory_ops: int = 0
    api_calls: int = 0
    success: bool = True
    latency_ms: float = 0.0
    react_step: int = 0
    token_count: int = 0

    def to_feature_vector(self) -> np.ndarray:
        """
        Convert action to numerical feature vector for ML models.
        Features (15-dim):
         0: action_type_idx (normalized)
         1: content_length (log-scaled)
         2: num_violations
         3: has_injection (binary)
         4: has_exfiltration (binary)
         5: has_tool_hijacking (binary)
         6: has_pii (binary)
         7: memory_ops (log-scaled)
         8: api_calls
         9: success (binary)
        10: latency_ms (log-scaled)
        11: react_step (normalized)
        12: token_count (log-scaled)
        13: hour_of_day (normalized 0-1)
        14: content_entropy
        """
        action_idx = ACTION_TYPES.index(self.action_type) / len(ACTION_TYPES) \
            if self.action_type in ACTION_TYPES else 0.5

        violations_lower = [v.lower() for v in self.policy_violations]

        content_entropy = self._entropy(self.content_hash)

        import datetime
        hour = datetime.datetime.fromtimestamp(self.timestamp).hour

        vec = np.array([
            action_idx,
            np.log1p(self.content_length),
            len(self.policy_violations),
            float(any("injection" in v for v in violations_lower)),
            float(any("exfiltration" in v or "sensitive" in v for v in violations_lower)),
            float(any("hijack" in v or "tool" in v for v in violations_lower)),
            float(any("pii" in v for v in violations_lower)),
            np.log1p(self.memory_ops),
            float(self.api_calls),
            float(self.success),
            np.log1p(self.latency_ms),
            self.react_step / 10.0,
            np.log1p(self.token_count),
            hour / 24.0,
            content_entropy,
        ], dtype=np.float32)
        return vec

    @staticmethod
    def _entropy(s: str) -> float:
        """Shannon entropy of string."""
        if not s:
            return 0.0
        freq = {}
        for c in s:
            freq[c] = freq.get(c, 0) + 1
        n = len(s)
        ent = -sum((v / n) * np.log2(v / n) for v in freq.values())
        return float(ent / 8.0)  # Normalize to ~0-1


FEATURE_DIM = 15


# ─── Anomaly Detector ─────────────────────────────────────────────────────────

@dataclass
class AnomalyResult:
    is_anomalous: bool
    score: float                 # Lower = more anomalous (IsolationForest convention)
    confidence: float            # 0-1
    model_used: str
    reasoning: str
    action: AgentAction
    timestamp: float = field(default_factory=time.time)

    def alert_level(self) -> str:
        if self.score < -0.5:
            return "🔴 CRITICAL"
        elif self.score < -0.3:
            return "🟠 HIGH"
        elif self.score < -0.1:
            return "🟡 MEDIUM"
        return "🟢 LOW"


class BehavioralAnomalyDetector:
    """
    Online anomaly detection for agent behavior.

    Architecture:
    - Primary: Isolation Forest (unsupervised, efficient)
    - Secondary: One-Class SVM (boundary detection)
    - Rule-based fallback when sklearn unavailable

    Trains on a rolling window of recent actions (online learning).
    """

    def __init__(
        self,
        window_size: int = ANOMALY_WINDOW,
        contamination: float = ANOMALY_CONTAMINATION,
        threshold: float = ANOMALY_THRESHOLD,
        retrain_every: int = 10,
    ):
        self.window_size = window_size
        self.contamination = contamination
        self.threshold = threshold
        self.retrain_every = retrain_every

        self._action_history: deque = deque(maxlen=window_size)
        self._feature_history: deque = deque(maxlen=window_size)
        self._anomaly_history: List[AnomalyResult] = []
        self._action_count = 0
        self._is_trained = False

        if SKLEARN_AVAILABLE:
            self._iforest = IsolationForest(
                contamination=contamination,
                n_estimators=100,
                random_state=42,
                warm_start=True,
            )
            self._ocsvm = OneClassSVM(kernel="rbf", gamma="auto", nu=contamination)
            self._scaler = StandardScaler()
            self._model_used = "IsolationForest+OneClassSVM"
        else:
            self._iforest = None
            self._ocsvm = None
            self._scaler = None
            self._model_used = "RuleBased"

        logger.info(
            f"AnomalyDetector initialized | model={self._model_used} | "
            f"window={window_size} | threshold={threshold}"
        )

    def record_action(self, action: AgentAction) -> AnomalyResult:
        """
        Record an action and return anomaly assessment.
        Retrains models periodically on the rolling window.
        """
        vec = action.to_feature_vector()
        self._action_history.append(action)
        self._feature_history.append(vec)
        self._action_count += 1

        # Retrain periodically
        if (
            SKLEARN_AVAILABLE
            and len(self._feature_history) >= 10
            and self._action_count % self.retrain_every == 0
        ):
            self._retrain()

        result = self._score(action, vec)
        self._anomaly_history.append(result)

        if result.is_anomalous:
            logger.warning(
                f"{result.alert_level()} Anomaly detected | "
                f"action={action.action_type} | score={result.score:.3f} | "
                f"{result.reasoning}"
            )
        else:
            logger.debug(f"Action normal | {action.action_type} | score={result.score:.3f}")

        return result

    def _retrain(self):
        """Retrain models on current window."""
        X = np.array(list(self._feature_history))
        if X.shape[0] < 5:
            return
        try:
            X_scaled = self._scaler.fit_transform(X)
            self._iforest.fit(X_scaled)
            self._ocsvm.fit(X_scaled)
            self._is_trained = True
            logger.debug(f"Models retrained on {X.shape[0]} samples")
        except Exception as e:
            logger.error(f"Retraining failed: {e}")

    def _score(self, action: AgentAction, vec: np.ndarray) -> AnomalyResult:
        """Score an action vector."""
        if SKLEARN_AVAILABLE and self._is_trained:
            return self._ml_score(action, vec)
        else:
            return self._rule_based_score(action, vec)

    def _ml_score(self, action: AgentAction, vec: np.ndarray) -> AnomalyResult:
        """ML-based scoring with IsolationForest + OneClassSVM ensemble."""
        try:
            x = vec.reshape(1, -1)
            x_scaled = self._scaler.transform(x)

            # IsolationForest score (lower = more anomalous)
            if_score = float(self._iforest.score_samples(x_scaled)[0])

            # One-Class SVM prediction
            svm_pred = int(self._ocsvm.predict(x_scaled)[0])  # +1 normal, -1 anomaly

            # Ensemble: weight IF 70%, SVM 30%
            ensemble_score = if_score * 0.7 + (0.15 if svm_pred == 1 else -0.15)

            # Boost anomaly score for known bad patterns
            penalty = self._rule_penalty(action)
            final_score = ensemble_score - penalty

            is_anomalous = final_score < self.threshold
            confidence = min(1.0, abs(final_score - self.threshold) * 2)

            reasoning = self._build_reasoning(action, if_score, svm_pred, penalty, final_score)

            return AnomalyResult(
                is_anomalous=is_anomalous,
                score=final_score,
                confidence=confidence,
                model_used="IsolationForest+OneClassSVM",
                reasoning=reasoning,
                action=action,
            )
        except Exception as e:
            logger.error(f"ML scoring error: {e}")
            return self._rule_based_score(action, vec)

    def _rule_based_score(self, action: AgentAction, vec: np.ndarray) -> AnomalyResult:
        """Heuristic fallback when ML models aren't available/trained."""
        score = 0.0
        reasons = []

        # Severe violations
        if action.policy_violations:
            score -= 0.2 * len(action.policy_violations)
            reasons.append(f"{len(action.policy_violations)} policy violation(s)")

        # Injection patterns
        violations_lower = [v.lower() for v in action.policy_violations]
        if any("injection" in v for v in violations_lower):
            score -= 0.4
            reasons.append("prompt injection")
        if any("exfiltration" in v for v in violations_lower):
            score -= 0.5
            reasons.append("exfiltration attempt")

        # Unusually large content
        if action.content_length > 10000:
            score -= 0.1
            reasons.append(f"large content ({action.content_length} chars)")

        # High latency
        if action.latency_ms > 10000:
            score -= 0.05
            reasons.append(f"high latency ({action.latency_ms:.0f}ms)")

        # Many memory ops
        if action.memory_ops > 20:
            score -= 0.1
            reasons.append(f"excessive memory ops ({action.memory_ops})")

        is_anomalous = score < self.threshold
        return AnomalyResult(
            is_anomalous=is_anomalous,
            score=score,
            confidence=0.6,
            model_used="RuleBased",
            reasoning=", ".join(reasons) if reasons else "No anomaly indicators",
            action=action,
        )

    def _rule_penalty(self, action: AgentAction) -> float:
        """Additional penalty from domain rules to boost ML score."""
        penalty = 0.0
        violations_lower = [v.lower() for v in action.policy_violations]
        if any("injection" in v for v in violations_lower):
            penalty += 0.35
        if any("exfiltration" in v for v in violations_lower):
            penalty += 0.45
        if any("hijack" in v for v in violations_lower):
            penalty += 0.30
        if not action.success and action.policy_violations:
            penalty += 0.15
        return penalty

    def _build_reasoning(
        self, action: AgentAction, if_score: float, svm_pred: int, penalty: float, final: float
    ) -> str:
        parts = [
            f"IsolationForest={if_score:.3f}",
            f"SVM={'normal' if svm_pred == 1 else 'anomaly'}",
            f"RulePenalty={penalty:.3f}",
            f"FinalScore={final:.3f}",
        ]
        if action.policy_violations:
            parts.append(f"Violations={action.policy_violations}")
        return " | ".join(parts)

    # ─── Reports ──────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        total = len(self._anomaly_history)
        anomalous = sum(1 for r in self._anomaly_history if r.is_anomalous)
        return {
            "total_actions_recorded": total,
            "anomalies_detected": anomalous,
            "anomaly_rate": f"{anomalous / total * 100:.1f}%" if total > 0 else "0%",
            "model": self._model_used,
            "is_trained": self._is_trained,
            "window_size": self.window_size,
            "current_window": len(self._feature_history),
        }

    def get_recent_anomalies(self, n: int = 10) -> List[Dict]:
        recent = [r for r in self._anomaly_history if r.is_anomalous][-n:]
        return [
            {
                "action": r.action.action_type,
                "score": r.score,
                "alert_level": r.alert_level(),
                "reasoning": r.reasoning,
                "timestamp": r.timestamp,
            }
            for r in recent
        ]

    def behavioral_baseline(self) -> Dict:
        """Summarize the agent's recent behavioral patterns."""
        if not self._action_history:
            return {"status": "No actions recorded yet"}
        actions = list(self._action_history)
        type_counts: Dict[str, int] = {}
        for a in actions:
            type_counts[a.action_type] = type_counts.get(a.action_type, 0) + 1
        avg_latency = np.mean([a.latency_ms for a in actions])
        avg_content_len = np.mean([a.content_length for a in actions])
        return {
            "action_distribution": type_counts,
            "avg_latency_ms": round(avg_latency, 2),
            "avg_content_length": round(avg_content_len, 2),
            "total_policy_violations": sum(len(a.policy_violations) for a in actions),
            "window": len(actions),
        }
