import math
import operator
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, FiniteFloat, field_validator

from context_builder import EvidenceContext
from guardrails import validate_query
from retrieval import reranked_search


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: str

    _validate_query = field_validator("query")(validate_query)


class CalculatorArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    a: FiniteFloat
    b: FiniteFloat
    operation: Literal["add", "subtract", "multiply", "divide"]


def make_search_tool(evidence: EvidenceContext | None = None):
    @tool("search_documents", args_schema=SearchArguments)
    def search(query: str) -> str:
        """Search the knowledge base for evidence relevant to a query."""
        context = evidence if evidence is not None else EvidenceContext()
        added = context.add(reranked_search(query))
        if evidence is not None and not added:
            return "No new evidence was added to the available context."
        return added

    return search


search_documents = make_search_tool()
_OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}


@tool(args_schema=CalculatorArguments)
def calculator(a: float, b: float, operation: str) -> float:
    """Perform addition, subtraction, multiplication or division."""
    result = _OPERATIONS[operation](a, b)
    if not math.isfinite(result):
        raise ValueError("Calculation result is not finite.")
    return result


TOOLS = [search_documents, calculator]
