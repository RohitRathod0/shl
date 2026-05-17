"""
agent/metrics.py - Per-request agent metrics collector.

Collects:
  - intent result + method
  - LLM token usage
  - fallback events
  - retrieval candidate pool size
  - final shortlist size
  - request latency
"""

from __future__ import annotations

import contextvars
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class NodeTiming:
    node: str
    latency_ms: float


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class FallbackEvent:
    node: str
    reason: str


@dataclass
class RequestMetrics:
    """Accumulates metrics for one request."""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    intent: Optional[str] = None
    intent_method: str = "unknown"
    node_timings: list[NodeTiming] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    fallbacks: list[FallbackEvent] = field(default_factory=list)
    retrieval_count: int = 0
    recommendation_count: int = 0
    end_of_conversation: bool = False
    total_latency_ms: float = 0.0
    _t0: float = field(default_factory=time.perf_counter, repr=False)
    _node_start: float = field(default_factory=time.perf_counter, repr=False)

    def start_node(self, node_name: str) -> None:
        self._node_start = time.perf_counter()

    def end_node(self, node_name: str) -> float:
        ms = round((time.perf_counter() - self._node_start) * 1000, 1)
        self.node_timings.append(NodeTiming(node=node_name, latency_ms=ms))
        return ms

    def add_tokens(self, prompt: int, completion: int, total: int) -> None:
        self.token_usage.prompt_tokens += prompt
        self.token_usage.completion_tokens += completion
        self.token_usage.total_tokens += total

    def add_fallback(self, node: str, reason: str) -> None:
        self.fallbacks.append(FallbackEvent(node=node, reason=reason))

    def finalize(self, recommendation_count: int, end_of_conversation: bool) -> None:
        self.total_latency_ms = round((time.perf_counter() - self._t0) * 1000, 1)
        self.recommendation_count = recommendation_count
        self.end_of_conversation = end_of_conversation
        self._print_summary()

    def _print_summary(self) -> None:
        sep = "-" * 60

        lines = [
            "",
            f"+{sep}+",
            f"|  AGENT REQUEST METRICS  [ID: {self.request_id}]",
            f"+{sep}+",
            f"|  Intent        : {self.intent or 'unknown':20s} via {self.intent_method}",
            f"|  Total latency : {self.total_latency_ms:>8.1f} ms",
            f"+{sep}+",
            "|  Node Breakdown:",
        ]
        for t in self.node_timings:
            bar = "#" * min(int(t.latency_ms / 100), 20)
            lines.append(f"|     {t.node:<22s} {t.latency_ms:>8.1f} ms  {bar}")

        lines.append(f"+{sep}+")
        lines.append("|  Token Usage:")
        if self.token_usage.total_tokens > 0:
            lines.append(f"|     Prompt tokens      : {self.token_usage.prompt_tokens:>6}")
            lines.append(f"|     Completion tokens  : {self.token_usage.completion_tokens:>6}")
            lines.append(f"|     Total tokens       : {self.token_usage.total_tokens:>6}")
        else:
            lines.append("|     No LLM tokens recorded")

        lines.append(f"+{sep}+")
        lines.append("|  Retrieval & Output:")
        lines.append(f"|     Retrieved candidates: {self.retrieval_count:>5}")
        lines.append(f"|     Final shortlist    : {self.recommendation_count:>5}")
        lines.append(
            f"|     End of conversation: {'Yes' if self.end_of_conversation else 'No':>5}"
        )

        if self.fallbacks:
            lines.append(f"+{sep}+")
            lines.append("|  Fallback Events:")
            for fb in self.fallbacks:
                lines.append(f"|     [{fb.node}] {fb.reason}")
        else:
            lines.append(f"+{sep}+")
            lines.append("|  No fallbacks - full LLM path executed")

        lines.append(f"+{sep}+")
        lines.append("")
        print("\n".join(lines), flush=True)


_current_metrics: contextvars.ContextVar[Optional[RequestMetrics]] = contextvars.ContextVar(
    "_current_metrics",
    default=None,
)


def new_request_metrics() -> RequestMetrics:
    """Create a new RequestMetrics and store it in context."""
    metrics = RequestMetrics()
    _current_metrics.set(metrics)
    return metrics


def get_metrics() -> Optional[RequestMetrics]:
    """Get the current request metrics object."""
    return _current_metrics.get()
