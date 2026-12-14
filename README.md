# Multi-agent research assistant

This Python application uses LangGraph to produce source-cited research from an indexed PDF collection. The supervisor routes work through the researcher, analyst, and automated reviewer in sequence. A rejected automated review can trigger a bounded revision, including another retrieval pass when the reviewer identifies an evidence gap.

## Architecture and features

- `ingestion.py` indexes local PDFs into Chroma. `retrieval.py` runs vector search and BM25 concurrently, fuses their rankings, and reranks the candidates.
- `main.py` runs the graph. The researcher rewrites queries, gathers evidence, and can call document search and a calculator. The analyst synthesizes the findings, and the reviewer checks the draft. Agent steps, revision attempts, tool calls, and transient LLM retries are bounded.
- `guardrails.py` validates queries and source labels. The workflow treats evidence and tool results as untrusted data, validates tool calls against an allowlist and argument schemas, and logs violation codes.
- `InMemorySaver` checkpoints each research session under its own thread ID. An optional human review can pause the workflow after automated approval.
- `evaluation.py` and `evaluate.py` implement retrieval metrics, injection-detector metrics, and an optional structured LLM judge.
- `observability.py` collects local metrics and can export metadata-only Langfuse observations and numeric evaluation scores.

## Run research and approve a draft

Use Python 3.11 or newer. The workflow uses `langgraph`, `langchain-core`, `langchain-google-genai`, `python-dotenv`, and `pydantic`. PDF ingestion and retrieval also use `pymupdf`, `langchain-text-splitters`, `chromadb`, `sentence-transformers`, and `rank-bm25`.

To run against your own indexed collection, set `GEMINI_API_KEY` and `GEMINI_MODEL` in the process environment. With your PDFs in `documents/`, run `python ingestion.py` to build the index. Then run the example research query.

```sh
python main.py
python main.py --human-approval
```

With human approval enabled, the CLI previews the draft and prompts for `y` or `n`. For library use, build the graph with `require_human_approval=True` and create one configuration per session with `new_session_config(max_steps)`. When the result contains `__interrupt__`, review the draft and invoke the same graph with `Command(resume=True)` to approve or `Command(resume=False)` to reject. Reuse the original session config. The automated decision is stored in `approved` and the human decision in `human_approved`. Only release a draft after the required approval.

## Evaluate and test

```sh
python evaluate.py --k 3
python -m pytest
```

The evaluation command reports individual and aggregate retrieval and guardrail results using synthetic fixtures. To also score groundedness, relevance, and completeness with Gemini, explicitly run `python evaluate.py --k 3 --live-judge` with the Gemini credentials in the process environment. Judge failures are shown separately and excluded from means. The evaluation runner needs no research graph, documents, or index.

## Optional observability

The CLI logs a local, content-free metrics summary by default. Library callers can use `WorkflowObserver.invoke(graph, value, config=config)` for the same instrumentation and read `observer.last_metrics`. Each invocation records elapsed time, agent timings, LLM attempts and retries, handled tool calls, guardrail violations, and reported input and output token counts. A paused run and its resume produce separate measurements on the same trace. Human review wait time is outside those measurements.

To enable Langfuse export, install the optional SDK with `python -m pip install "langfuse>=5.3,<6"`, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, and run `python main.py --langfuse`. Combine it with `--human-approval` if needed. Set `LANGFUSE_BASE_URL` for a compatible self-hosted instance. SDK v5 requires Python 3.11+ and Langfuse Cloud or self-hosted Langfuse 4.59+. [Langfuse SDK compatibility](https://langfuse.com/docs/observability/sdk/overview)

The integration uses manual observations on a private OpenTelemetry provider. It passes timings, counts, fixed operation names, and a trace ID derived from the checkpoint thread ID. Queries, prompts, document text, answers, tool arguments, and evaluation explanations are excluded. A local LangChain callback reads token counts. Observed runs strip callbacks supplied through the run config and disable implicit LangSmith tracing. Host applications should account for any instrumentation they attach directly to models or install globally.

For library use, pass `create_langfuse_client(enabled=True)` to `WorkflowObserver(langfuse_client=...)`. Attach available scores with `observer.attach_scores(config, {"groundedness": result.groundedness.score})`, where `result` is a judge result for that research session. Call `observer.flush()` at the end of the process. SDK setup and export failures leave research results intact.

The cost estimate is unavailable by default. Library callers can pass `model=<exact model ID>` and `pricing={<exact model ID>: (input_rate, output_rate)}` to `WorkflowObserver`. Rates are USD per one million tokens. An estimate requires valid rates for the configured model and reported usage for every observed attempt.

## Known limitations

- Checkpoints are process-local and disappear when the graph is discarded or the process exits. Pending approval state contains the draft for the reviewer.
- Guardrail detection is heuristic. Source validation checks citation labels against retrieved evidence. Factual support still depends on review, and synthetic evaluations do not establish production quality.
- Token counts depend on provider metadata. Cost estimates use flat input and output rates and can differ from billing for cached tokens and tiered prices. SDK-internal retries are outside the application retry count.
- Langfuse child observations are written after each invocation. The `duration_ms` metadata contains measured latency. Export is best effort, and the mocked suite does not verify remote ingestion.
