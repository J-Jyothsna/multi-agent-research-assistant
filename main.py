import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


class ResearchState(TypedDict):
    query: str
    research: str
    analysis: str
    approved: bool
    reviewer_feedback: str
    retry_count: int
    max_retries: int


class Review(BaseModel):
    approved: bool = Field(description="Whether the research and analysis pass review.")
    feedback: str = Field(description="Brief review findings and actionable fixes if rejected.")


def researcher(state: ResearchState):
    prompt = state["query"]
    if state["retry_count"] > 0:
        prompt = (
            f"Original query: {state['query']}\n\n"
            f"Previous research:\n{state['research']}\n\n"
            f"Reviewer feedback:\n{state['reviewer_feedback']}\n\n"
            "Revise the research to address the feedback and return the full findings."
        )
    messages = [
        SystemMessage(
            content="You are a researcher. Organize your response into an overview, "
            "key findings, and open questions. Flag uncertain claims."
        ),
        HumanMessage(content=prompt),
    ]
    response = llm.invoke(messages)
    return {"research": response.text}


def analyst(state: ResearchState):
    messages = [
        SystemMessage(
            content="You are an analyst. Evaluate the supplied research and organize "
            "your response into key insights, limitations, and a conclusion."
        ),
        HumanMessage(content=state["research"]),
    ]
    response = llm.invoke(messages)
    return {"analysis": response.text}

def reviewer(state: ResearchState):
    return {
        "approved": False,
        "reviewer_feedback": "Simulated rejection for testing."
    }

# def reviewer(state: ResearchState):
#     messages = [
#         SystemMessage(
#             content="Review the research and analysis for relevance to the original query, "
#             "completeness, clarity, and consistency with each other. Approve only if "
#             "they satisfy all four criteria. If rejected, explain what to improve."
#         ),
#         HumanMessage(
#             content=(
#                 f"Original query: {state['query']}\n\n"
#                 f"Research:\n{state['research']}\n\n"
#                 f"Analysis:\n{state['analysis']}"
#             )
#         ),
#     ]
#     review = llm.with_structured_output(Review).invoke(messages)
#     return {"approved": review.approved, "reviewer_feedback": review.feedback}


def route_review(state: ResearchState):
    if state["approved"] or state["retry_count"] >= state["max_retries"]:
        return END
    return "revision"


def revision(state: ResearchState):
    return {"retry_count": state["retry_count"] + 1}


if __name__ == "__main__":
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")
    if not api_key or not model:
        raise SystemExit("Set GEMINI_API_KEY and GEMINI_MODEL before running the workflow.")

    llm = ChatGoogleGenerativeAI(model=model, api_key=api_key, vertexai=False)

    workflow = StateGraph(ResearchState)
    workflow.add_node("researcher", researcher)
    workflow.add_node("analyst", analyst)
    workflow.add_node("reviewer", reviewer)
    workflow.add_node("revision", revision)
    workflow.add_edge(START, "researcher")
    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", "reviewer")
    workflow.add_conditional_edges("reviewer", route_review, ["revision", END])
    workflow.add_edge("revision", "researcher")
    graph = workflow.compile()

    initial_state: ResearchState = {
        "query": "What are the benefits of urban gardens?",
        "research": "",
        "analysis": "",
        "approved": False,
        "reviewer_feedback": "",
        "retry_count": 0,
        "max_retries": 3,
    }
    final_state = graph.invoke(initial_state, config={"recursion_limit": 20})
    print("Research")
    print(final_state["research"])
    print("\nAnalysis")
    if not final_state["approved"]:
        print("Warning: This analysis was not approved after reaching the revision limit.")
    print(final_state["analysis"])
    print(f"\nApproved: {final_state['approved']}")
    print(f"Reviewer feedback: {final_state['reviewer_feedback']}")
    print(f"Revision count: {final_state['retry_count']}")
