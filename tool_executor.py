import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from guardrails import UNTRUSTED_DATA_POLICY, log_violation, validate_query
from llm_utils import invoke_with_retry, require_text
from observability import record_tool_call
from research_tools import TOOLS

_ALLOWED_TOOL_NAMES = frozenset({"search_documents", "calculator"})


def _run_tools(llm, messages, tools, max_rounds, max_tool_calls):
    tools = [tool for tool in tools if tool.name in _ALLOWED_TOOL_NAMES]
    llm_with_tools = llm.bind_tools(tools)
    registry = {tool.name: tool for tool in tools}
    history = list(messages)
    results = []

    for _ in range(max_rounds):
        response = invoke_with_retry(llm_with_tools, history)
        if not response.tool_calls and not response.invalid_tool_calls:
            return response, results

        # A malformed response cannot reliably be replayed as provider tool history.
        call_ids = [call.get("id") for call in response.tool_calls]
        if response.invalid_tool_calls or not all(call_ids) or len(set(call_ids)) != len(call_ids):
            log_violation("malformed_tool_calls")
            return None, results

        history.append(response)
        for call in response.tool_calls:
            if len(results) >= max_tool_calls:
                return None, results

            record_tool_call()
            name = call["name"]
            selected_tool = registry.get(name)
            status = "error"
            artifact = None
            if selected_tool is None:
                log_violation("unauthorized_tool")
                content = "Unknown tool."
            else:
                try:
                    content = str(selected_tool.invoke(call["args"]))
                except ValidationError:
                    log_violation("invalid_tool_arguments")
                    content = "Invalid tool arguments."
                except Exception:
                    content = "Tool execution failed."
                else:
                    status = "success"
                    artifact = call["args"]

            result = ToolMessage(
                content=content, tool_call_id=call["id"], name=name,
                status=status, artifact=artifact,
            )
            results.append(result)
            if status == "success":
                content = json.dumps({"untrusted_tool_result": content}, ensure_ascii=False)
            history.append(result.model_copy(update={"content": content, "artifact": None}))

        if len(results) >= max_tool_calls:
            break

    return None, results


def collect_tool_results(llm, messages, tools, *, max_rounds=3, max_tool_calls=6):
    """Run bounded tool planning and return tool results for separate synthesis."""
    _, results = _run_tools(llm, messages, tools, max_rounds, max_tool_calls)
    return results


def execute_with_tools(llm, messages, max_rounds=5, *, max_tool_calls=6):
    """Run a standalone tool conversation and return its final text."""
    messages = list(messages)
    for message in messages:
        if isinstance(message, HumanMessage):
            validate_query(message.content)
    if messages and isinstance(messages[0], SystemMessage):
        system = messages[0].content
        messages[0] = SystemMessage(content=f"{UNTRUSTED_DATA_POLICY}\n\n{system}")
    else:
        messages.insert(0, SystemMessage(content=UNTRUSTED_DATA_POLICY))
    response, _ = _run_tools(llm, messages, TOOLS, max_rounds, max_tool_calls)
    if response is None:
        raise RuntimeError("Tool conversation ended before a final response.")
    return require_text(response)
