import unittest
from unittest.mock import Mock, call, patch

import httpx
import httpx2
from google.genai.errors import ClientError, ServerError
from langchain_core.exceptions import ModelRateLimitError, OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError
from pydantic import BaseModel, ValidationError

from llm_utils import EmptyResponseError, invoke_with_retry, require_text


class Answer(BaseModel):
    answer: str


class RequireTextTests(unittest.TestCase):
    def test_strips_message_text(self):
        response = AIMessage(content=[{"type": "text", "text": "  answer  "}])
        self.assertEqual(require_text(response), "answer")

    def test_rejects_missing_or_blank_text(self):
        for response in (None, object(), AIMessage(content=""), AIMessage(content=" \n ")):
            with self.subTest(response=response):
                with self.assertRaises(EmptyResponseError):
                    require_text(response)


class InvokeWithRetryTests(unittest.TestCase):
    def setUp(self):
        self.messages = [HumanMessage(content="private prompt")]
        self.runnable = Mock(spec=Runnable)
        sleep_patcher = patch("llm_utils.sleep")
        self.sleep = sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)

    def assert_invocations(self, count):
        self.assertEqual(self.runnable.invoke.call_args_list, [call(self.messages)] * count)

    def test_rejects_none_without_retrying(self):
        self.runnable.invoke.return_value = None
        with self.assertRaises(EmptyResponseError):
            invoke_with_retry(self.runnable, self.messages)
        self.assert_invocations(1)
        self.sleep.assert_not_called()

    def test_returns_chat_and_structured_results_unchanged(self):
        for result in (AIMessage(content="response"), Answer(answer="response")):
            with self.subTest(result_type=type(result).__name__):
                invoke = Mock(return_value=result)
                runnable = RunnableLambda(invoke)
                self.assertIs(invoke_with_retry(runnable, self.messages), result)
                invoke.assert_called_once_with(self.messages)
        self.sleep.assert_not_called()

    def test_retries_transient_errors(self):
        response = httpx.Response(503)
        errors = (
            ConnectionResetError("connection reset"),
            httpx.ConnectError("connection failed"),
            httpx2.ReadTimeout("timed out"),
            TimeoutError("timed out"),
            ModelRateLimitError("quota"),
            GoogleRateLimitError("quota"),
            ClientError(429, {"error": {"message": "quota"}}),
            ServerError(599, {"error": {"message": "server error"}}),
            GoogleAPIError(503, {"error": {"message": "server error"}}),
            httpx.HTTPStatusError(
                "unavailable",
                request=httpx.Request("POST", "https://example.com"),
                response=response,
            ),
        )
        for error in errors:
            with self.subTest(error_type=type(error).__name__):
                self.runnable.reset_mock()
                self.sleep.reset_mock()
                self.runnable.invoke.side_effect = [error, "response"]
                self.assertEqual(invoke_with_retry(self.runnable, self.messages), "response")
                self.assert_invocations(2)
                self.sleep.assert_called_once_with(1)

    def test_raises_final_exception_after_three_attempts(self):
        final_error = TimeoutError("last timeout")
        self.runnable.invoke.side_effect = [ConnectionError(), TimeoutError(), final_error]
        with self.assertLogs("llm_utils", level="WARNING") as logs:
            with self.assertRaises(TimeoutError) as raised:
                invoke_with_retry(self.runnable, self.messages)
        self.assertIs(raised.exception, final_error)
        self.assert_invocations(3)
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2)])
        self.assertIn("outcome=failed", logs.output[-1])

    def test_does_not_retry_permanent_errors(self):
        with self.assertRaises(ValidationError) as validation:
            Answer.model_validate({})
        errors = (
            ClientError(401, {"error": {"message": "unauthorized"}}),
            ClientError(403, {"error": {"message": "forbidden"}}),
            ClientError(400, {"error": {"message": "bad request"}}),
            validation.exception,
            OutputParserException("bad output"),
            RuntimeError("unexpected"),
        )
        for error in errors:
            with self.subTest(error_type=type(error).__name__):
                self.runnable.reset_mock()
                self.runnable.invoke.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    invoke_with_retry(self.runnable, self.messages)
                self.assertIs(raised.exception, error)
                self.assert_invocations(1)
        self.sleep.assert_not_called()

    def test_logs_only_attempt_metadata(self):
        self.runnable.invoke.side_effect = [
            TimeoutError("private prompt, secret credential, raw error"),
            "private response",
        ]
        with self.assertLogs("llm_utils", level="INFO") as logs:
            invoke_with_retry(self.runnable, self.messages)
        self.assertRegex(
            logs.output[0],
            r"attempt=1 latency_ms=\d+\.\d error_type=TimeoutError outcome=retrying$",
        )
        self.assertRegex(
            logs.output[1],
            r"attempt=2 latency_ms=\d+\.\d error_type=none outcome=success$",
        )
        for record in logs.records:
            self.assertIsNone(record.exc_info)
        for private_value in ("private prompt", "secret credential", "raw error", "private response"):
            self.assertNotIn(private_value, "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
