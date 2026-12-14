import json
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from main import ResearchFindings, researcher
from research_tools import TOOLS
from tool_executor import collect_tool_results


def tool_call(name, call_id, **arguments):
    return {"name": name, "id": call_id, "args": arguments}


def chunk(chunk_id, text):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {"source": f"{chunk_id}.pdf", "page": 1},
    }


def test_researcher_accumulates_grounded_evidence_across_tool_rounds():
    initial = chunk("initial", "The garden occupies two acres.")
    second = chunk("plants", "The garden has three beds per acre.")
    third = chunk("access", "The garden is open to residents.")
    oversized = chunk("oversized", "x" * 4000)
    planner_responses = iter([
        AIMessage(content="", tool_calls=[tool_call("search_documents", "search-1", query="beds")]),
        AIMessage(content="", tool_calls=[
            tool_call("calculator", "calc", a=2, b=3, operation="multiply"),
            tool_call("search_documents", "search-2", query="access"),
        ]),
        AIMessage(content="Planner commentary that must not reach the final prompt."),
    ])
    histories = []

    def plan(messages):
        histories.append(list(messages))
        return next(planner_responses)

    client = Mock()
    client.bind_tools.return_value.invoke.side_effect = plan
    client.with_structured_output.return_value.invoke.return_value = ResearchFindings(
        sufficient_evidence=True, findings="Six beds [Source 1] [Source 2]. Access [Source 3]."
    )
    with (
        patch("main.rewrite_query", return_value="rewritten query") as rewrite,
        patch("main.reranked_search", return_value=[initial]) as retrieve,
        patch("research_tools.reranked_search", side_effect=[[initial, second], [oversized, third, second]]),
    ):
        result = researcher({"query": "How many beds are there and who can use them?", "research": ""}, client)

    rewrite.assert_called_once()
    retrieve.assert_called_once_with("rewritten query")
    assert len(histories) == 3
    assert "initial.pdf" in histories[0][-1].content
    assert histories[1][-1].tool_call_id == "search-1"
    first_search = json.loads(histories[1][-1].content)["untrusted_tool_result"]
    assert first_search.startswith("[Source 2] plants.pdf")
    assert [message.tool_call_id for message in histories[2] if isinstance(message, ToolMessage)] == [
        "search-1", "calc", "search-2",
    ]
    second_search = json.loads(histories[2][-1].content)["untrusted_tool_result"]
    assert second_search.startswith("[Source 3] access.pdf")
    assert result["evidence_sources"] == {"initial": 1, "plants": 2, "access": 3}
    context = result["retrieved_context"]
    assert len(context) <= 4000
    assert context.count("[Source 1]") == context.count("[Source 2]") == context.count("[Source 3]") == 1
    assert "oversized.pdf" not in context
    client.with_structured_output.assert_called_once_with(ResearchFindings)
    final = client.with_structured_output.return_value.invoke
    final.assert_called_once()
    messages = final.call_args.args[0]
    assert len(messages) == 2
    prompt = messages[-1].content
    assert json.dumps(context) in prompt
    assert '"result": "6.0"' in prompt
    assert "Planner commentary" not in prompt
    assert result["research"] == "Six beds [Source 1] [Source 2]. Access [Source 3]."


def test_tool_errors_are_safe_and_allow_a_followup_round():
    client = Mock()
    client.bind_tools.return_value.invoke.side_effect = [
        AIMessage(content="", tool_calls=[
            tool_call("unknown", "unknown", data="private argument"),
            tool_call("calculator", "invalid", a="private argument", b=2, operation="add"),
            tool_call("search_documents", "failed", query="private argument"),
        ]),
        AIMessage(content="", tool_calls=[tool_call("calculator", "ok", a=6, b=2, operation="divide")]),
        AIMessage(content="Ready."),
    ]
    with patch("research_tools.reranked_search", side_effect=RuntimeError("private error")):
        results = collect_tool_results(client, [HumanMessage(content="test")], TOOLS)
    assert [result.status for result in results] == ["error", "error", "error", "success"]
    assert [result.content for result in results] == [
        "Unknown tool.", "Invalid tool arguments.", "Tool execution failed.", "3.0",
    ]
    assert all(result.artifact is None for result in results[:3])


def test_total_tool_limit_applies_within_a_single_response():
    client = Mock()
    client.bind_tools.return_value.invoke.return_value = AIMessage(content="", tool_calls=[
        tool_call("search_documents", str(index), query=f"query {index}") for index in range(4)
    ])
    with patch("research_tools.reranked_search", return_value=[]) as retrieve:
        results = collect_tool_results(client, [], TOOLS, max_tool_calls=2)
    assert len(results) == retrieve.call_count == 2
    client.bind_tools.return_value.invoke.assert_called_once()


def test_round_limit_stops_planning_with_evidence_available_for_synthesis():
    client = Mock()
    client.bind_tools.return_value.invoke.side_effect = [
        AIMessage(content="", tool_calls=[tool_call("search_documents", str(index), query="more")])
        for index in range(3)
    ]
    client.with_structured_output.return_value.invoke.return_value = ResearchFindings(
        sufficient_evidence=False, findings=""
    )
    with (
        patch("main.rewrite_query", return_value="rewritten"),
        patch("main.reranked_search", return_value=[chunk("initial", "Initial evidence.")]),
        patch("research_tools.reranked_search", return_value=[chunk("extra", "Additional evidence.")]),
    ):
        result = researcher({"query": "Question", "research": ""}, client)
    assert client.bind_tools.return_value.invoke.call_count == 3
    client.with_structured_output.return_value.invoke.assert_called_once()
    assert result["evidence_sources"] == {"initial": 1, "extra": 2}
    assert result["insufficient_evidence"]
