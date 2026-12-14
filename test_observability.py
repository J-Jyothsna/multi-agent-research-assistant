from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.types import Command
from langsmith import get_tracing_context

from llm_utils import invoke_with_retry
from main import ResearchFindings, Review, build_graph, new_session_config
from observability import WorkflowObserver, create_langfuse_client
from query_rewriting import QueryRewrite


def usage_message(content, **kwargs):
    return AIMessage(
        content=content,
        usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
        **kwargs,
    )


def test_observed_workflow_is_metadata_only_and_resume_uses_same_trace(caplog):
    client = Mock()
    tool_call = {
        "name": "unapproved-private-tool",
        "id": "call-1",
        "args": {"query": "secret-tool-argument"},
    }
    planner = client.bind_tools.return_value.invoke
    planner.side_effect = [usage_message("", tool_calls=[tool_call]), usage_message("Ready.")]
    client.invoke.side_effect = [TimeoutError("secret-error"), usage_message("secret-answer [Source 1].")]

    def structured(schema):
        def invoke(messages, config):
            assert get_tracing_context()["enabled"] is False
            counter, = config["callbacks"]
            counter.on_llm_end(LLMResult(
                generations=[[ChatGeneration(message=usage_message("secret-raw-output"))]]
            ))
            return {
                QueryRewrite: QueryRewrite(rewritten_query="synthetic rewrite"),
                ResearchFindings: ResearchFindings(sufficient_evidence=True, findings="secret-finding [Source 1]."),
                Review: Review(approved=True, feedback=""),
            }[schema]

        return SimpleNamespace(invoke=invoke)

    client.with_structured_output.side_effect = structured
    backend = Mock()
    observer = WorkflowObserver(langfuse_client=backend, model="synthetic", pricing={"synthetic": (1, 2)})
    graph = build_graph(client, require_human_approval=True)
    config = new_session_config(3)
    unwanted_callback = Mock()
    config["callbacks"] = [unwanted_callback]
    chunk = {"chunk_id": "chunk", "text": "secret-evidence", "metadata": {"source": "secret-file", "page": 1}}
    state = {
        "query": "What does the secret-question cover?",
        "research": "", "analysis": "", "approved": False, "next_agent": "researcher",
        "step_count": 0, "max_steps": 3, "retry_count": 0, "max_retries": 0,
    }
    with (
        patch("main.reranked_search", return_value=[chunk]),
        patch("llm_utils.sleep"),
        patch.dict("os.environ", {"LANGSMITH_TRACING": "true"}),
        patch("langchain_core.tracers.langchain.LangChainTracer") as tracer,
    ):
        result = observer.invoke(graph, state, config=config)
        assert result["__interrupt__"]
        metrics = observer.last_metrics
        assert metrics.outcome == "paused"
        assert metrics.llm_invocations == 7
        assert metrics.llm_retries == 1
        assert metrics.tool_calls == metrics.guardrail_violations == 1
        assert metrics.usage_attempts == 6
        assert (metrics.input_tokens, metrics.output_tokens) == (120, 30)
        assert metrics.estimated_cost_usd is None
        assert metrics.duration_ms >= 0
        assert {name for name, _ in metrics.agents} == {
            "supervisor", "researcher", "analyst", "reviewer", "human_approval",
        }
        assert all(duration >= 0 for _, duration in metrics.agents)
        result = observer.invoke(graph, Command(resume=True), config=config)

    assert result["human_approved"]
    assert observer.last_metrics.llm_invocations == 0
    unwanted_callback.assert_not_called()
    assert not unwanted_callback.mock_calls
    tracer.assert_not_called()
    observer.attach_scores(config, {"groundedness": 0.8, "relevance": 2, "secret-score-name": 0.8})
    root_calls = backend.start_observation.call_args_list
    trace = {"trace_id": sha256(config["configurable"]["thread_id"].encode()).hexdigest()[:32]}
    assert len(root_calls) == 2
    assert all(item.kwargs["trace_context"] == trace for item in root_calls)
    assert all(set(item.kwargs) == {"name", "metadata", "trace_context"} for item in root_calls)
    children = backend.start_observation.return_value.start_observation.call_args_list
    assert {item.kwargs["name"] for item in children} == {name for name, _ in metrics.agents}
    assert all(set(item.kwargs["metadata"]) == {"duration_ms"} for item in children)
    backend.create_score.assert_called_once_with(**trace, name="groundedness", value=0.8, data_type="NUMERIC")
    assert "secret-" not in repr(backend.mock_calls)
    assert "secret-" not in caplog.text


@pytest.mark.parametrize(
    ("pricing", "message", "expected"),
    [
        ({"model": (2, 4)}, usage_message("answer"), 0.00006),
        ({"other-model": (2, 4)}, usage_message("answer"), None),
        ({"model": (float("nan"), 4)}, usage_message("answer"), None),
        ({"model": (True, 4)}, usage_message("answer"), None),
        ({"model": (2, 4)}, AIMessage(content="answer"), None),
    ],
)
def test_cost_requires_valid_exact_model_pricing_and_complete_usage(pricing, message, expected):
    observer = WorkflowObserver(model="model", pricing=pricing)
    runnable = Mock()
    runnable.invoke.return_value = message
    graph = Mock()
    graph.invoke.side_effect = lambda value, config: {"text": invoke_with_retry(runnable, value).text}

    observer.invoke(graph, "question", config=new_session_config(1))

    assert observer.last_metrics.estimated_cost_usd == pytest.approx(expected)


def test_disabled_export_skips_credentials_and_sdk():
    with patch("observability.os.getenv", side_effect=AssertionError("read credentials")):
        assert create_langfuse_client() is None


def test_langfuse_factory_uses_private_provider_and_filters_automatic_spans():
    sdk = Mock()
    with (
        patch.dict("sys.modules", {"langfuse": sdk}),
        patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": "test-public", "LANGFUSE_SECRET_KEY": "test-secret"}),
    ):
        assert create_langfuse_client(enabled=True) is sdk.Langfuse.return_value
    options = sdk.Langfuse.call_args.kwargs
    assert options["tracer_provider"].resource.attributes == {"service.name": "research-assistant"}
    accepts = options["should_export_span"]
    span = SimpleNamespace(
        name="researcher", instrumentation_scope=SimpleNamespace(name="langfuse-sdk"), events=(), attributes={}
    )
    assert accepts(span)
    span.attributes["langfuse.observation.input"] = "private prompt"
    assert not accepts(span)
    span.attributes.clear()
    span.instrumentation_scope.name = "openai"
    assert not accepts(span)


def test_enabled_export_is_optional_without_credentials_or_sdk(caplog):
    with patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}):
        assert create_langfuse_client(enabled=True) is None
    with (
        patch.dict("sys.modules", {"langfuse": None}),
        patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": "private-public", "LANGFUSE_SECRET_KEY": "private-secret"}),
    ):
        assert create_langfuse_client(enabled=True) is None
    assert "Credentials are missing" in caplog.text
    assert "SDK initialization failed" in caplog.text
    assert "private-" not in caplog.text


def test_telemetry_failure_does_not_override_results_or_workflow_errors(caplog):
    backend = Mock()
    backend.start_observation.side_effect = RuntimeError("secret-transport-error")
    backend.create_score.side_effect = RuntimeError("secret-score-error")
    backend.flush.side_effect = RuntimeError("secret-flush-error")
    graph = Mock()
    graph.invoke.return_value = {"approved": True}
    observer = WorkflowObserver(langfuse_client=backend)
    config = new_session_config(1)

    assert observer.invoke(graph, {}, config=config) == {"approved": True}
    observer.attach_scores(config, {"relevance": 1.0})
    observer.flush()
    graph.invoke.side_effect = ValueError("original workflow error")
    with pytest.raises(ValueError, match="original workflow error"):
        observer.invoke(graph, {}, config=config)
    assert observer.last_metrics.outcome == "error"
    assert "export failed" in caplog.text
    assert "secret-" not in caplog.text
