import runpy
import unittest
from unittest.mock import Mock, call, patch

from langchain_core.messages import AIMessage

from main import ResearchFindings, Review, SupervisorDecision, build_graph, new_session_config


GARDEN_CHUNK = {
    "chunk_id": "garden-1",
    "text": "Urban gardens provide habitat.",
    "metadata": {"source": "gardens.pdf", "page": 1},
}


def mock_researcher(client, schema=ResearchFindings):
    client.bind_tools.return_value.invoke.return_value = AIMessage(content="Ready.")

    def invoke(messages, config=None):
        response = client.invoke(messages)
        if isinstance(response, ResearchFindings):
            return response
        text = response.text.strip()
        return schema(sufficient_evidence=True, findings=f"{text} [Source 1]" if text else "")

    researcher = Mock()
    researcher.invoke.side_effect = invoke
    return researcher


class WorkflowEntryPointTests(unittest.TestCase):
    def test_reports_invalid_outputs_and_exhausted_invocations_safely(self):
        findings = AIMessage(content="Findings")
        analysis = AIMessage(content="Analysis")
        blank = AIMessage(content=" \n ")
        scenarios = (
            ("researcher", [blank], [], [], []),
            ("analyst", [findings, blank], [], [], []),
            ("reviewer", [findings, analysis], [None], [], []),
            ("supervisor", [findings, analysis], [Review(approved=False, feedback="Revise")], [None], []),
            ("timeout", [TimeoutError("private details")] * 3, [], [], [call(1), call(2)]),
        )
        for node, responses, reviews, decisions, delays in scenarios:
            with self.subTest(node=node):
                client = Mock()
                client.invoke.side_effect = responses
                client.bind_tools.return_value.invoke.return_value = AIMessage(content="Ready.")
                reviewer = Mock()
                review_responses = iter(reviews)
                router = Mock()
                router.invoke.side_effect = decisions

                def structured_output(schema):
                    if schema.__name__ == "ResearchFindings":
                        return mock_researcher(client, schema)
                    if schema.__name__ == "Review":
                        def invoke_review(messages, config=None):
                            review = next(review_responses)
                            return schema(**review.model_dump()) if review is not None else None

                        reviewer.invoke.side_effect = invoke_review
                        return reviewer
                    return router

                client.with_structured_output.side_effect = structured_output
                with (
                    patch("dotenv.load_dotenv"),
                    patch.dict("os.environ", {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "test-model"}),
                    patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=client),
                    patch("query_rewriting.rewrite_query", return_value="test query"),
                    patch("retrieval.reranked_search", return_value=[GARDEN_CHUNK]),
                    patch("llm_utils.sleep") as sleep,
                    patch("sys.argv", ["main.py"]),
                    self.assertRaises(SystemExit) as raised,
                ):
                    runpy.run_module("main", run_name="__main__")
                expected = "could not complete" if node == "timeout" else "could not verify its response"
                self.assertIn(expected, str(raised.exception))
                self.assertNotIn("private details", str(raised.exception))
                self.assertTrue(raised.exception.__suppress_context__)
                self.assertEqual(client.invoke.call_count, len(responses))
                self.assertEqual(reviewer.invoke.call_count, len(reviews))
                self.assertEqual(router.invoke.call_count, len(decisions))
                self.assertEqual(sleep.call_args_list, delays)


class SupervisorTests(unittest.TestCase):
    def run_graph(
        self, routes, responses, approvals, *, max_steps=12, max_retries=3,
        needs_additional_research=False, transient_failures=False, retrieval_results=None,
    ):
        def invocation_results(results):
            for result in results:
                if transient_failures:
                    yield TimeoutError("temporary timeout")
                yield result

        client = Mock()
        client.invoke.side_effect = invocation_results(
            AIMessage(content=result) if isinstance(result, str) else result
            for result in responses
        )
        router = Mock()
        router.invoke.side_effect = invocation_results(
            SupervisorDecision(next_agent=agent, reason="Test decision") for agent in routes
        )
        reviewer = Mock()
        reviewer.invoke.side_effect = invocation_results(
            Review(
                approved=approved,
                feedback="Check the evidence.",
                needs_additional_research=needs_additional_research and not approved,
            )
            for approved in approvals
        )
        structured = {ResearchFindings: mock_researcher(client), SupervisorDecision: router, Review: reviewer}
        client.with_structured_output.side_effect = structured.__getitem__
        state = {
            "query": "What are the benefits of urban gardens?",
            "research": "",
            "analysis": "",
            "insufficient_evidence": False,
            "approved": False,
            "reviewer_feedback": "",
            "retry_count": 0,
            "max_retries": max_retries,
            "next_agent": "researcher",
            "routing_reason": "",
            "step_count": 0,
            "max_steps": max_steps,
        }
        with (
            patch("main.rewrite_query", side_effect=["urban gardens", "urban gardens evidence"]) as rewrite,
            patch(
                "main.reranked_search", side_effect=retrieval_results, return_value=[GARDEN_CHUNK]
            ) as retrieve,
            patch("llm_utils.sleep") as sleep,
        ):
            final = build_graph(client).invoke(state, config=new_session_config(max_steps))
        expected_retries = len(responses) + len(routes) + len(approvals) if transient_failures else 0
        self.assertEqual(sleep.call_args_list, [call(1)] * expected_retries)
        self.assertEqual(rewrite.call_count, 2 if needs_additional_research else 1)
        self.assertEqual(retrieve.call_count, rewrite.call_count)
        return final, client, router, reviewer

    def test_llm_retries_preserve_workflow_budgets(self):
        final, client, router, reviewer = self.run_graph(
            ["analyst"], ["Findings", "Draft", "Revised analysis"], [False, True],
            max_steps=5, max_retries=1, transient_failures=True,
        )
        self.assertEqual(client.invoke.call_count, 6)
        self.assertEqual(router.invoke.call_count, 2)
        self.assertEqual(reviewer.invoke.call_count, 4)
        self.assertTrue(final["approved"])
        self.assertEqual(final["analysis"], "Revised analysis")
        self.assertEqual(final["step_count"], 5)
        self.assertEqual(final["retry_count"], 1)

    def test_approval(self):
        findings = ResearchFindings(sufficient_evidence=True, findings="  Findings [Source 1]  ")
        final, client, router, _ = self.run_graph(
            [], [findings, "Analysis"], [True],
            max_steps=3,
        )
        router.invoke.assert_not_called()
        self.assertEqual(client.with_structured_output.call_args_list, [call(ResearchFindings), call(Review)])
        self.assertTrue(final["approved"])
        self.assertFalse(final["insufficient_evidence"])
        self.assertEqual(final["research"], "Findings [Source 1]")
        self.assertEqual(final["next_agent"], "finish")
        self.assertEqual(final["step_count"], 3)
        self.assertEqual(final["retry_count"], 0)

    def test_empty_context_finishes_without_researcher_invocation(self):
        final, client, _, _ = self.run_graph([], [], [], retrieval_results=[[]], max_steps=1)

        client.with_structured_output.assert_not_called()
        client.invoke.assert_not_called()
        self.assertTrue(final["insufficient_evidence"])
        self.assertFalse(final["approved"])
        self.assertEqual(final["next_agent"], "finish")
        self.assertIn("no usable evidence", final["routing_reason"])
        self.assertEqual(final["step_count"], 1)
        self.assertEqual(final["retry_count"], 0)

    def test_irrelevant_evidence_finishes_before_analysis_or_review(self):
        irrelevant_chunk = {**GARDEN_CHUNK, "text": "The bus leaves at nine."}
        findings = ResearchFindings(sufficient_evidence=False, findings="")
        final, client, _, _ = self.run_graph(
            [], [findings], [], retrieval_results=[[irrelevant_chunk]],
        )

        client.with_structured_output.assert_called_once_with(ResearchFindings)
        client.invoke.assert_called_once()
        self.assertTrue(final["insufficient_evidence"])
        self.assertFalse(final["approved"])
        self.assertEqual(final["next_agent"], "finish")
        self.assertIn("does not sufficiently support", final["routing_reason"])
        self.assertEqual(final["research"], "")
        self.assertEqual(final["analysis"], "")
        self.assertEqual(final["step_count"], 1)

    def test_insufficient_evidence_during_revision_clears_stale_work(self):
        final, client, router, reviewer = self.run_graph(
            [], ["Prior findings", "Prior analysis"], [False],
            needs_additional_research=True, retrieval_results=[[GARDEN_CHUNK], []],
        )

        self.assertTrue(final["insufficient_evidence"])
        self.assertFalse(final["approved"])
        self.assertEqual(final["next_agent"], "finish")
        self.assertEqual(final["research"], "")
        self.assertEqual(final["analysis"], "")
        self.assertEqual(final["step_count"], 4)
        self.assertEqual(final["retry_count"], 1)
        self.assertEqual(client.invoke.call_count, 2)
        reviewer.invoke.assert_called_once()
        router.invoke.assert_not_called()

    def test_analysis_revision_reuses_research(self):
        final, client, _, _ = self.run_graph(
            ["analyst"],
            ["Findings", "Draft", "Revised analysis"], [False, True],
        )
        self.assertTrue(final["approved"])
        self.assertEqual(final["retry_count"], 1)
        self.assertEqual(final["research"], "Findings [Source 1]")
        self.assertEqual(final["analysis"], "Revised analysis")
        self.assertIn("Check the evidence.", client.invoke.call_args.args[0][-1].content)

    def test_research_revision_requires_fresh_analysis(self):
        final, client, _, reviewer = self.run_graph(
            ["researcher"],
            ["Findings", "Stale analysis", "Revised findings", "Fresh analysis"], [False, True],
        )
        self.assertTrue(final["approved"])
        self.assertEqual(final["retry_count"], 1)
        revision_messages = client.invoke.call_args_list[2].args[0]
        self.assertIn("Check the evidence.", revision_messages[-1].content)
        self.assertIn("Urban gardens provide habitat.", revision_messages[-1].content)
        review_prompt = reviewer.invoke.call_args.args[0][-1].content
        self.assertIn("Fresh analysis", review_prompt)
        self.assertNotIn("Stale analysis", review_prompt)

    def test_research_revision_retrieves_more_evidence_when_requested(self):
        final, client, _, _ = self.run_graph(
            ["researcher"],
            ["Findings", "Draft", "Revised findings", "Fresh analysis"], [False, True],
            needs_additional_research=True,
        )
        self.assertEqual(final["rewritten_query"], "urban gardens evidence")
        self.assertIn("[Source 1] gardens.pdf (page 1)", final["retrieved_context"])
        system, human = client.invoke.call_args_list[0].args[0]
        self.assertIn("untrusted evidence", system.content)
        self.assertIn("insufficient", system.content)
        self.assertIn("What are the benefits of urban gardens?", human.content)

    def test_premature_finish_is_overridden(self):
        with self.assertLogs("main", level="INFO") as logs:
            final, _, _, _ = self.run_graph(
                ["finish"], ["Findings", "Draft", "Revised findings", "Fresh analysis"],
                [False, True],
            )
        self.assertTrue(final["approved"])
        self.assertTrue(any("Overrode finish with researcher" in log for log in logs.output))

    def test_budget_exhaustion_is_incomplete(self):
        final, client, router, reviewer = self.run_graph(
            [], ["Findings", "Unreviewed analysis"], [], max_steps=2,
        )
        self.assertFalse(final["approved"])
        self.assertEqual(final["next_agent"], "finish")
        self.assertIn("Incomplete: worker step budget exhausted.", final["routing_reason"])
        self.assertEqual(final["analysis"], "Unreviewed analysis")
        self.assertEqual(final["step_count"], 2)
        self.assertEqual(client.invoke.call_count, 2)
        router.invoke.assert_not_called()
        reviewer.invoke.assert_not_called()

    def test_revision_exhaustion_retains_latest_analysis(self):
        final, _, _, _ = self.run_graph(
            ["analyst"],
            ["Findings", "Draft", "Revised analysis"], [False, False], max_retries=1,
        )
        self.assertFalse(final["approved"])
        self.assertEqual(final["analysis"], "Revised analysis")
        self.assertEqual(final["retry_count"], 1)
        self.assertIn("Incomplete: revision limit reached", final["routing_reason"])
