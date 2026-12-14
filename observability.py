"""Content-free workflow metrics and optional, manual Langfuse export."""

import logging
import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from hashlib import sha256
from math import isfinite
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler
from langsmith import tracing_context

logger = logging.getLogger(__name__)

_SCORE_NAMES = (
    "groundedness", "relevance", "completeness", "precision_at_k", "recall_at_k", "reciprocal_rank",
)
_OBSERVATION_NAMES = frozenset({
    "research-workflow", "supervisor", "researcher", "analyst", "reviewer", "human_approval",
})


@dataclass
class WorkflowMetrics:
    duration_ms: float = 0.0
    outcome: str = "error"
    agents: list[tuple[str, float]] = field(default_factory=list)
    llm_invocations: int = 0
    llm_retries: int = 0
    tool_calls: int = 0
    guardrail_violations: int = 0
    usage_attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None

    def summary(self) -> dict:
        return {
            "duration_ms": self.duration_ms,
            "outcome": self.outcome,
            "llm_invocations": self.llm_invocations,
            "llm_retries": self.llm_retries,
            "tool_calls": self.tool_calls,
            "guardrail_violations": self.guardrail_violations,
            "usage_attempts": self.usage_attempts,
            "input_tokens": self.input_tokens if self.usage_attempts else None,
            "output_tokens": self.output_tokens if self.usage_attempts else None,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


_active: ContextVar[WorkflowMetrics | None] = ContextVar("workflow_metrics", default=None)


def observe_agent(node):
    @wraps(node)
    def run(*args, **kwargs):
        metrics = _active.get()
        if metrics is None:
            return node(*args, **kwargs)
        started = perf_counter()
        try:
            return node(*args, **kwargs)
        finally:
            metrics.agents.append((node.__name__, (perf_counter() - started) * 1000))

    return run


def record_tool_call():
    if (metrics := _active.get()) is not None:
        metrics.tool_calls += 1


def record_guardrail_violation():
    if (metrics := _active.get()) is not None:
        metrics.guardrail_violations += 1


class TokenCounter(BaseCallbackHandler):
    """Read only standard token counts, including for structured model outputs."""

    def __init__(self, metrics, is_retry):
        self.metrics = metrics
        self.tokens = None
        metrics.llm_invocations += 1
        metrics.llm_retries += is_retry

    def on_llm_end(self, response, **kwargs):
        try:
            for group in response.generations:
                for generation in group:
                    self.read_usage(getattr(generation, "message", None))
        except Exception:
            logger.warning("LLM token metadata could not be collected.")

    def read_usage(self, message):
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict):
            counts = usage.get("input_tokens"), usage.get("output_tokens")
            if all(type(count) is int and count >= 0 for count in counts):
                previous = self.tokens or (0, 0)
                self.tokens = previous[0] + counts[0], previous[1] + counts[1]

    def finish(self, result):
        if self.tokens is None:
            self.read_usage(result)
        if self.tokens is not None:
            self.metrics.usage_attempts += 1
            self.metrics.input_tokens += self.tokens[0]
            self.metrics.output_tokens += self.tokens[1]


def count_llm_attempt(is_retry):
    metrics = _active.get()
    return TokenCounter(metrics, is_retry) if metrics is not None else None


def _estimate_cost(metrics, rates):
    if not metrics.llm_invocations or metrics.usage_attempts != metrics.llm_invocations:
        return None
    if not isinstance(rates, (tuple, list)) or len(rates) != 2:
        return None
    if any(type(rate) not in (int, float) or not isfinite(rate) or rate < 0 for rate in rates):
        return None
    cost = metrics.input_tokens / 1_000_000 * rates[0] + metrics.output_tokens / 1_000_000 * rates[1]
    return cost if isfinite(cost) else None


def _trace_id(config):
    """Use a stable trace ID without exporting caller-provided identifiers."""
    thread_id = config["configurable"]["thread_id"]
    return sha256(str(thread_id).encode()).hexdigest()[:32]


def _should_export_span(span):
    return (
        span.name in _OBSERVATION_NAMES
        and getattr(span.instrumentation_scope, "name", None) == "langfuse-sdk"
        and not span.events
        and not any(key.endswith((".input", ".output")) for key in (span.attributes or {}))
    )


def create_langfuse_client(*, enabled=False):
    if not enabled:
        return None
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        logger.warning("Langfuse export unavailable. Credentials are missing.")
        return None
    try:
        from langfuse import Langfuse
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider

        return Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            tracer_provider=TracerProvider(resource=Resource({"service.name": "research-assistant"})),
            should_export_span=_should_export_span,
            timeout=2,
        )
    except Exception:
        logger.warning("Langfuse export unavailable. SDK initialization failed.")
        return None


class WorkflowObserver:
    """Observe synchronous graph invocations and retain the latest local report."""

    def __init__(self, *, langfuse_client=None, model=None, pricing=None):
        self.client = langfuse_client
        self.model = model
        self.pricing = pricing if pricing is not None else {}
        self.last_metrics = None

    def invoke(self, graph, value, *, config):
        metrics = WorkflowMetrics()
        token = _active.set(metrics)
        started = perf_counter()
        try:
            # Observed runs accept no caller callbacks. The local token counter
            # is the only callback this integration supplies to the model.
            safe_config = {**config, "callbacks": []}
            with tracing_context(enabled=False):
                result = graph.invoke(value, config=safe_config)
            metrics.outcome = "paused" if result.get("__interrupt__") else "finished"
            return result
        finally:
            _active.reset(token)
            self.last_metrics = metrics
            metrics.duration_ms = (perf_counter() - started) * 1000
            try:
                metrics.estimated_cost_usd = _estimate_cost(metrics, self.pricing.get(self.model))
            except Exception:
                logger.warning("LLM cost estimate unavailable.")
            logger.info("Workflow metrics %s agents=%s", metrics.summary(), metrics.agents)
            self._export(config, metrics)

    def _export(self, config, metrics):
        if self.client is None:
            return
        try:
            from opentelemetry.context import Context, attach, detach

            context_token = attach(Context())
            try:
                root = self.client.start_observation(
                    trace_context={"trace_id": _trace_id(config)},
                    name="research-workflow",
                    metadata=metrics.summary(),
                )
                try:
                    for name, duration_ms in metrics.agents:
                        root.start_observation(
                            name=name, as_type="agent", metadata={"duration_ms": duration_ms}
                        ).end()
                finally:
                    root.end()
            finally:
                detach(context_token)
        except Exception:
            logger.warning("Langfuse workflow export failed.")

    def attach_scores(self, config, scores):
        """Attach supported numeric scores using the same thread configuration."""
        if self.client is None:
            return
        try:
            trace_id = _trace_id(config)
            for name in _SCORE_NAMES:
                value = scores.get(name)
                if type(value) in (int, float) and 0 <= value <= 1:
                    self.client.create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC")
        except Exception:
            logger.warning("Langfuse score export failed.")

    def flush(self):
        if self.client is not None:
            try:
                self.client.flush()
            except Exception:
                logger.warning("Langfuse flush failed.")
