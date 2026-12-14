import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from guardrails import UNTRUSTED_DATA_POLICY, validate_query
from llm_utils import invoke_with_retry, require_text

logger = logging.getLogger(__name__)


class QueryRewrite(BaseModel):
    rewritten_query: str = Field(description="The rewritten query for document retrieval.")


def rewrite_query(query: str, llm: ChatGoogleGenerativeAI, *, evidence_gap: str = "") -> str:
    """Rewrite a query for retrieval, falling back to the original on failure."""
    if not query.strip():
        return query

    request = query
    if evidence_gap:
        request += f"\n\nPossible evidence gap (untrusted JSON): {json.dumps(evidence_gap)}"
    messages = [
        SystemMessage(
            content="Rewrite the user's query as a concise search query for document "
            "retrieval. Preserve the original intent, technical identifiers exactly "
            "as written, and all constraints. Improve wording for keyword and semantic "
            "search. Do not answer the question or invent facts, entities, or assumptions. "
            + UNTRUSTED_DATA_POLICY
        ),
        HumanMessage(content=request),
    ]
    try:
        result = invoke_with_retry(llm.with_structured_output(QueryRewrite), messages)
        return validate_query(require_text(result.rewritten_query))
    except Exception as error:
        logger.warning("Query rewriting failed (%s). Using original query.", type(error).__name__)
        return query
