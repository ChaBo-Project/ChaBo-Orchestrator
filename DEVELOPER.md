# ChaBo — Developer Guide

This document is for contributors and developers working on the ChaBo codebase. For deployment and configuration, see [README.md](README.md).

---

## Local Setup

```bash
# Activate the virtual environment (always required before running Python)
source chabo_env/bin/activate

# Export required env vars
export HF_TOKEN=your_token
export QDRANT_API_KEY=your_key

# Run locally without Docker (from repo root)
cd src
python main.py
```

API will be available at `http://localhost:7860`. Interactive docs at `http://localhost:7860/docs`.

> Configuration precedence: **kwargs → env vars → `INSTANCE_CONFIG_DIR/params.override.cfg` → `params.cfg` → hardcoded defaults**

### Dependencies

Each requirements set has two files:

| You edit | Generated lock (installed by Docker, CI, local envs) |
|---|---|
| `requirements.in` (app) | `requirements.txt` |
| `tests/eval/ragas/requirements-eval.in` (RAGAS eval) | `tests/eval/ragas/requirements-eval.txt` |

The `.in` files list only **direct** dependencies, pinned exactly. The `.txt` locks pin everything, transitive dependencies included, with `# via` comments showing why each one is there. Never edit a `.txt` by hand.

To add, remove or upgrade a dependency, edit the `.in` file and regenerate its lock **on Linux with Python 3.11** (the image's platform), then commit both files:

```bash
pip install -r requirements-dev.txt          # provides pip-compile
pip-compile --strip-extras requirements.in
pip-compile --strip-extras tests/eval/ragas/requirements-eval.in
```

`pip-compile` keeps the existing pins in the lock unless you pass `--upgrade` (all packages) or `--upgrade-package <name>`. Dependabot understands this layout: it updates the `.in` pin and regenerates the lock.

---

## Codebase Layers

Not all files are equal. The codebase has four distinct layers — understanding which layer a file sits in tells you immediately whether to touch it.

```
┌──────────────────────────────────────────────────────────────────────┐
│  CONFIGURE — params.cfg only, zero code changes                      │
│                                                                      │
│  LLM provider · model · endpoints · Qdrant URL · collection         │
│  top_k · reranker_top_k · filterable_fields · MAX_TURNS · chunking  │
│  query_rewriter · input_guard · output_guard (each own llm_* config)│
└──────────────────────────────────────────────────────────────────────┘
                                ↓
┌──────────────────────────────────────────────────────────────────────┐
│  CUSTOMIZE — files expected to change per deployment / corpus        │
│                                                                      │
│  Must                              Optional                          │
│  ──────────────────────────────    ──────────────────────────────    │
│  retriever/filters.py              orchestration/renderers.py       │
│  → valid filter values for           format_filters_footnote()      │
│    your corpus; startup fails         controls the italic text        │
│    if any declared field missing      shown in ChatUI when filters    │
│                                       are applied                    │
│  generator/prompts.py                                                │
│  → system_prompt controls all                                        │
│    RAG behavior: tone, citation                                      │
│    rules, response format,                                           │
│    missing-info handling                                             │
│  → build_filter_extraction_messages()                                │
│    controls how the LLM extracts                                     │
│    metadata filters from queries                                     │
└──────────────────────────────────────────────────────────────────────┘
                                ↓
┌──────────────────────────────────────────────────────────────────────┐
│  EXTEND — touch when adding new capabilities to the framework        │
│                                                                      │
│  orchestration/nodes.py       → define a new async node function     │
│  orchestration/workflow.py    → wire it into the graph               │
│  orchestration/state.py       → add new fields the node reads/writes │
│  llm/llm_client.py            → add a new LLM provider               │
└──────────────────────────────────────────────────────────────────────┘
                                ↓
┌──────────────────────────────────────────────────────────────────────┐
│  INFRASTRUCTURE — don't touch                                        │
│                                                                      │
│  retriever/retriever_orchestrator.py   ingestor/ingestor.py          │
│  ingestor/upload_parquet.py            generator/sources.py          │
│  generator/generator_orchestrator.py   orchestration/telemetry.py   │
│  orchestration/streaming.py (core)     utils.py                      │
│  api/ (openai_compat)                  rewriter/db_context.py        │
│  logging_setup.py                                                    │
│  guardrails/ (input_guard, output_guard, output_classification,      │
│               llm_guard)                                             │
└──────────────────────────────────────────────────────────────────────┘
```

```
┌──────────────────────────────────────────────────────────────────────┐
│  TESTS — adapt to your corpus before use                             │
│                                                                      │
│  tests/health/test_components.py    → hardcoded filter tests;        │
│                                       replace values for your corpus │
│  tests/health/test_rag_pipeline.py  → domain spot-check scenarios;   │
│                                       replace example queries        │
│  tests/eval/test_questions.py       → eval question sets;            │
│                                       replace with your domain       │
│  tests/unit/test_extract_filters.py → unit tests; extend as needed   │
│                                                                      │
│  tests/health/run_all.py            → orchestrator; no changes needed│
│  tests/eval/eval.py                 → runner; no changes needed      │
│  tests/eval/report.py               → formatter; no changes needed   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Full File Reference

```
src/
├── main.py                                     # FastAPI app, /v1 + LangServe route registration, startup validation of filterable_fields vs instance.yaml
└── components/
    ├── utils.py                                # Shared: getconfig, get_config_value, build_conversation_context, HTTP helpers (_call_hf_endpoint, _acall_hf_endpoint)
    ├── logging_setup.py                        # Log format, RUN ids, ExecutionLoggingMiddleware, optional log files + retention (LOG_* env) — INFRASTRUCTURE
    ├── health.py                               # /health/deep: per-component checks (services, each LLM profile, answer routes, optional test query), [health] settings — INFRASTRUCTURE
    ├── api/                                     # Frontend-agnostic HTTP surface — INFRASTRUCTURE
    │   └── openai_compat.py                    # /v1/chat/completions + /v1/models (OpenAI-compatible), shares consume_stream/process_query_streaming with Chabo-ChatUI
    ├── llm/
    │   ├── llm_client.py                       # LLMClient (builds each provider's chat class via init_chat_model; CHAT_MODEL_KWARGS pass-through; fallback chain via with_fallbacks, served_by/failed_steps logging, wake_early) + build_llm_client() per-task factory — EXTEND (add a provider here)
    │   ├── profiles.py                         # [llm.<name>] profile sections: allowed keys, validation
    │   ├── breaker.py                          # Per-profile circuit breakers for fallback chains (purgatory, [llm_fallback])
    │   └── startup_checks.py                   # Warn-only /v1/models check for HF router and dedicated endpoints, once per URL, run by build_llm_client()
    ├── guardrails/                              # Input/output safety layer, both opt-in — INFRASTRUCTURE
    │   ├── input_guard.py                      # InputGuardClient — wraps a guard backend in a timeout, fails open
    │   ├── output_guard.py                     # OutputClassificationConfig + StreamingBlocklistFilter (streaming keyword blocklist)
    │   ├── output_classification.py            # Windowed streaming classifier over a sliding window of generated text
    │   └── llm_guard.py                        # Shared GuardVerdict model + LLMGuardBackend (mode=llm) / QwenGuardBackend (mode=classifier)
    ├── rewriter/
    │   └── db_context.py                       # DBContext — loads query-rewriter grounding (abstract/glossary) from instance.yaml — INFRASTRUCTURE
    ├── orchestration/
    │   ├── workflow.py                         # Builds and compiles the LangGraph state machine — EXTEND
    │   ├── nodes.py                            # The 8 async graph node functions (ingest, extract_filters, retrieve, generate_streaming, rewrite_query, input_guard, guard_gate, blocked_response) — EXTEND
    │   ├── state.py                            # GraphState TypedDict + ChatUIInput / ChatUIFileInput Pydantic models — EXTEND
    │   ├── streaming.py                        # Frontend-agnostic pipeline: process_query_streaming + consume_stream (the single event consumer, owns the output guards), request unpacking — INFRASTRUCTURE
    │   ├── ui_adapters.py                      # Chabo-ChatUI (LangServe) adapter only — chatui_adapter (serves both routes) — INFRASTRUCTURE
    │   ├── renderers.py                        # Internal event stream → wire format, one class per frontend — EXTEND (add a frontend)
    │   │                                       # Optional customize: format_filters_footnote() controls filter display text
    │   └── telemetry.py                        # Extracts retriever telemetry from Document metadata for logging — INFRASTRUCTURE
    ├── retriever/
    │   ├── retriever_orchestrator.py           # ChaBoHFEndpointRetriever: Embed → Qdrant Search → Rerank — INFRASTRUCTURE
    │   └── filters.py                          # FILTER_VALUES, loaded from INSTANCE_CONFIG_DIR/instance.yaml — INFRASTRUCTURE (real values live in instance.yaml, not here)
    ├── generator/
    │   ├── generator_orchestrator.py           # Generator: wraps an LLMClient (llm/llm_client.py) + RAG metadata handling (citations), generate() / generate_streaming() — INFRASTRUCTURE
    │   ├── prompts.py                          # All LLM prompt content — MUST / OPTIONAL CUSTOMIZE
    │   │                                       # system_prompt → RAG behavior, citations, tone (must)
    │   │                                       # build_filter_extraction_messages() → filter extraction behavior (optional)
    │   │                                       # build_messages() → assembles context + history into LLM input (infrastructure)
    │   └── sources.py                          # Pure utility: citation regex parsing, source list formatting — INFRASTRUCTURE
    └── ingestor/
        ├── ingestor.py                         # In-memory PDF/DOCX → chunked text (no disk writes) — INFRASTRUCTURE
        └── upload_parquet.py                   # One-off script: bulk-upload parquet into Qdrant (follow schema, no changes needed) — INFRASTRUCTURE
```

---

## Request Lifecycle

A complete trace of a text query from HTTP request to streamed response:

```
POST /chatfed-ui-stream
  → LangServe (main.py)
      RunnableLambda(text_adapter) registered via add_routes()

  → chatui_adapter(data, compiled_graph, ...) [ui_adapters.py]
      - Parses messages[], extracts latest user query
      - Builds conversation_context  — full N-turn history for LLM generation
      - Builds user_messages_history — user-only turns (no assistant text) for filter extraction
      - Calls process_query_streaming()

  → process_query_streaming() [streaming.py]
      - Constructs initial GraphState dict
      - compiled_graph.astream(initial_state, stream_mode="custom")

      ┌─ ingest_node [nodes.py] ───────────────────────────────────────
      │  If file_content + filename in state:
      │    calls process_document() [ingestor.py] → chunked text string
      │  Writes: ingestor_context → state
      └────────────────────────────────────────────────────────────────

      ┌─ extract_filters_node [nodes.py] ──────────────────────────────
      │  If filterable_fields empty: no-op, returns {}
      │  Calls build_filter_extraction_messages() [prompts.py]
      │    → builds [SystemMessage, HumanMessage] from filterable_fields,
      │      FILTER_VALUES, current query, and user history
      │  Calls generator._call_llm(messages)
      │  Parses JSON response via _parse_filter_response()
      │    → validates field names, casts types
      │  Writes: metadata_filters → state (or None on failure)
      └────────────────────────────────────────────────────────────────

      ┌─ retrieve_node [nodes.py] ─────────────────────────────────────
      │  Calls retriever.ainvoke(query, filters=metadata_filters)
      │
      │    → _aget_relevant_documents() [retriever_orchestrator.py]
      │        A. _acall_hf_endpoint(embedding_url) → query_vector
      │        B. _asearch_qdrant(query_vector, filters)
      │             - Builds Qdrant rest.Filter from filters dict
      │             - AND-safeguard: if 0 results with multi-field AND,
      │               retries with first (priority) field only
      │             - Returns (results, applied_filter, narrowed)
      │        C. _acall_hf_endpoint(reranker_url) → reranked scores
      │             - Fallback: if reranker fails, returns vector-search order
      │        D. Injects _applied_filter + _narrowed into docs[0].metadata
      │           so filter info travels with the ainvoke result
      │
      │  Pops _applied_filter / _narrowed from docs[0].metadata
      │  Emits writer({"event": "filters_applied", ...}) custom event
      │  Writes: raw_documents, applied_filters, filters_narrowed → state
      └────────────────────────────────────────────────────────────────

      ┌─ generate_node_streaming [nodes.py] ───────────────────────────
      │  If ingestor_context present: prepends as Document to raw_documents
      │  Calls generator.generate_streaming(query, context=raw_docs, ...)
      │    → process_context() [sources.py] formats docs + metadata for LLM
      │    → build_messages() [prompts.py] assembles system_prompt + context
      │       + conversation history into [SystemMessage, HumanMessage]
      │    → streams tokens via _call_llm_streaming()
      │    → after stream: clean_citations(), parse_citations(),
      │      create_sources_list() [sources.py]
      │  writer({"event": "data", "data": chunk}) per token
      │  writer({"event": "final_answer", "data": {webSources: [...]}})
      └────────────────────────────────────────────────────────────────

  ← process_query_streaming yields typed dicts:
      "data"            → {"type": "data",            "content": chunk}
      "filters_applied" → {"type": "filters_applied", "content": {filters, narrowed}}
      "final_answer"    → {"type": "sources",          "content": [...]}
      "end"             → {"type": "end"}

  ← consume_stream (streaming.py) assembles the final stream via the renderer (renderers.py):
      - Yields token chunks to ChatUI as they arrive
      - Stores filters_footnote when filters_applied event received
      - At "end": renders the filters footnote then the sources markdown
```

For file uploads the flow is identical — `chatui_adapter` also serves `/chatfed-with-file-stream`. The only difference is `file_content` + `filename` are decoded from base64 and added to initial state, causing `ingest_node` to run instead of skip.

`POST /v1/chat/completions` (`api/openai_compat.py`) runs the same pipeline. It differs only in
request unpacking and renderer: `OpenAIChunkRenderer` instead of `MarkdownRenderer`.

---

## GraphState Field Reference

`GraphState` is a `TypedDict` in `state.py`. All nodes read from and write to this shared dict.

| Field | Type | Written by | Read by | Purpose |
|-------|------|-----------|---------|---------|
| `query` | `str` | `streaming.py` | all nodes | Current user query |
| `conversation_context` | `str` | `streaming.py` | `generate_node` | Full N-turn history for LLM generation |
| `user_messages_history` | `str` | `streaming.py` | `extract_filters_node` | User-only turns — no assistant text, no retrieved content |
| `file_content` | `bytes` | `streaming.py` | `ingest_node` | Raw uploaded file bytes |
| `filename` | `str` | `streaming.py` | `ingest_node`, `generate_node` | Uploaded filename (used as source label) |
| `ingestor_context` | `str` | `ingest_node` | `generate_node` | Chunked text extracted from uploaded document |
| `metadata_filters` | `dict` | `extract_filters_node` | `retrieve_node` | LLM-extracted `{field: value}` filters, or `None` |
| `raw_documents` | `List[Document]` | `retrieve_node` | `generate_node` | Reranked documents returned by the retriever |
| `applied_filters` | `dict` | `retrieve_node` | `streaming.py` (via event) | Actual filter used — may differ if AND-safeguard fired |
| `filters_narrowed` | `bool` | `retrieve_node` | `streaming.py` (via event) | `True` if AND-safeguard fired and fell back to priority field |
| `metadata` | `dict` | all nodes | — | Per-request telemetry (durations, success flags, counts) |

`applied_filters` and `filters_narrowed` reach `streaming.py`'s `process_query_streaming` via a LangGraph custom event (`writer({"event": "filters_applied", ...})`), not by reading state directly after graph completion.

---

## Qdrant Modes

Configured via `[qdrant] mode` in `params.cfg`. Two modes are supported:

| Mode | Client used | When to use |
|------|------------|-------------|
| `native` | `QdrantClient` / `AsyncQdrantClient` | ChaBo can reach Qdrant directly — self-hosted or Qdrant Cloud |
| `gradio` | `GradioClient` (sync, wrapped in executor for async) | Qdrant is behind a HuggingFace Space or access-controlled Gradio app |

Both modes implement the same AND-safeguard retry logic. Clients are initialised lazily on first use.

---

## Filter Values Contract

Allowed values for each filterable field are **instance content, not source** — they live in
`INSTANCE_CONFIG_DIR/instance.yaml`'s `filters` key, loaded via `load_instance_yaml()` and exposed
through `validate_filterable_fields()`. No real values ship in the repo, by design (the published
image is instance-blind — see README's "Instance Configuration").

- **Keys must exactly match** field names declared in `[metadata_filters] filterable_fields` in `params.cfg`
- **Every declared field must have an entry** — `main.py` calls `filters.validate_filterable_fields()` at
  startup and it raises `ValueError` if any field is missing
- **Values must match what is stored in Qdrant** — the LLM uses this list to snap user queries to the closest valid value
- Extra keys in `instance.yaml`'s `filters` not in `filterable_fields` are silently ignored

**To add a new filterable field:**

1. Add it to `params.cfg`: `filterable_fields = existing_field:str,new_field:str`
2. Add it to `INSTANCE_CONFIG_DIR/instance.yaml`:
   ```yaml
   filters:
     new_field: ["value_a", "value_b"]
   ```
3. Ensure your Qdrant payloads store the field under `metadata.new_field`

If you're running without `INSTANCE_CONFIG_DIR` set (e.g. local dev against a test corpus),
`FILTER_VALUES` resolves to `{}` and startup will fail as soon as `filterable_fields` is non-empty —
that's the intended signal to go configure `instance.yaml`, not a bug.

---

## How to Extend

### Add a new LLM provider

1. Add the provider's LangChain package to `requirements.in` and regenerate `requirements.txt`. It must be one that LangChain's `init_chat_model` supports.
2. Add a branch to `LLMClient._chat_model_args()` in `llm/llm_client.py` that returns the model, the `init_chat_model` provider name and the connection arguments (API key, base URL). Other settings need no code: users pass them through `CHAT_MODEL_KWARGS`.
3. Add the provider's auth lookup to `get_auth_for_generator()` in `utils.py`
4. Add the provider and its API key env var to the "LLM providers" table in `README.md`
5. Profiles and fallback chains need no change: they pass `provider` through to `LLMClient`. If the provider takes a URL, allow `endpoint_url` for it in `_profile_connection()`

### Add a new graph node

1. Define `async def my_node(state: "GraphState", ...) -> "GraphState"` in `nodes.py`
2. Import and register it in `workflow.py` via `workflow.add_node("my_node", my_node)`
3. Wire edges — insert between two existing nodes or append before `END`
4. Add any new state fields the node reads/writes to `GraphState` in `state.py`

### Change RAG behavior (prompts.py)

`prompts.py` is the primary file for tuning how the assistant responds — no orchestration code needs changing:

- **`system_prompt`** — citation format, response structure, language matching, missing-info handling, follow-up question logic
- **`build_filter_extraction_messages()`** — the instructions given to the LLM for extracting metadata filters; tune this if extraction accuracy is poor for your domain

### Change filter display

Edit `format_filters_footnote()` in `renderers.py` to change the wording, emoji, or format of the italic footnote shown when filters are applied. (Shared by every frontend.)

### Add a frontend

Subclass `BaseRenderer` in `renderers.py` (text / notice / footnote / sources / error / prelude / finish) and pass an instance to `consume_stream` (`streaming.py`). The graph, the output guards, and the citation logic are shared. See `docs/frontend-integration.md`.

### Change retrieval parameters at runtime

`top_k` (retriever candidate count) and `reranker_top_k` (final reranked count) are set in the `[retrieval]` section of `params.cfg`. Unlike the deployment-identity settings, these tuning knobs have no env-var override - read from `params.cfg` only. The same applies to the hybrid retrieval knobs (`hybrid_enabled`, `reranker_enabled`, `prefetch_top_k`, `dense_weight`, `sparse_weight`, `rrf_k`) - `params.cfg` only, no env-var override.

Hybrid works in both `[qdrant]` modes. At startup `validate_hybrid_collection()` reads the collection layout (native: `get_collection`; gradio: the Qdrant Space's `collection_info` API) and, when present, the BM25 recipe stored in the collection metadata under `chabo_retrieval` — that recipe overrides `sparse_model` / `sparse_language`. In gradio mode `_gradio_query_kwargs()` builds every `query_points` call: hybrid off sends exactly the pre-hybrid arguments, hybrid on adds `vector_name`, the sparse vector and the fusion settings. Only `Qdrant/bm25` is tested.

---

## Known Tech Debt

| Location | Issue |
|----------|-------|
| `nodes.py` top docstring | Says "NEEDS TO BE UPDATED" — safe to ignore, the code is current |
| `nodes.py` lines ~290–390 | Large block of commented-out old `retrieve_node` implementations — dead code, pending cleanup |
| `streaming.py` | `process_query_streaming` is functional but flagged for future rework toward an agentic workflow |
| `state.py` `raw_context` field | Listed as "Alias for backward compatibility" — not written by any current node, candidate for removal |

## Logging and troubleshooting

Application logs include a UTC timestamp, severity, process ID (PID),
request correlation ID (RUN), logger name and message.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| LOG_LEVEL | INFO | DEBUG, INFO, WARNING, ERROR or CRITICAL |
| LOG_TO_FILE | false | `true` also writes process and request log files to LOG_DIR. Default: console only |
| LOG_DIR | logs | Directory for log files when LOG_TO_FILE=true. Empty means the default |
| LOG_COLOR | auto | auto, always or never; colors ERROR and CRITICAL console messages red |

Set these variables in the process environment before starting the Orchestrator
(they are read before `params.cfg` is loaded, so they are env-only).
DEBUG may include full LLM context; use it only for troubleshooting.

**Log content:** at INFO, logs (console and files) contain excerpts of the user's
query and of the rewritten query. Treat log files as user data.

### Log files (LOG_TO_FILE=true)

With LOG_TO_FILE=true, startup fails if LOG_DIR cannot be created or written
(no silent fallback to console). A request whose own log file cannot be
created later still runs, with a console warning.

Each process creates `process-<PID>-<unique-id>/process.log`.
Each HTTP request except `/health` creates
`run-<PID>-<unique-id>/execution.log`.

Process logs contain startup and request messages. Request files isolate
individual executions, including streamed responses and Gradio predict
calls made through `asyncio.to_thread()`.

Console output and process files may interleave concurrent requests.
Use the separate request files when investigating one execution.

**In a container**, LOG_DIR is the mount point (the image does not declare a
volume; the deployment mounts one):

```bash
docker run -e LOG_TO_FILE=true -e LOG_DIR=/app/logs \
  -v /var/log/chabo:/app/logs ... chabo
```

The host directory must be writable by the container user. If the image runs
as a non-root user (uid 1000), `chown 1000 /var/log/chabo` on the host first.

### Request IDs and summaries

A valid incoming `X-Request-ID` becomes the RUN value and is returned in
the response header. Accepted IDs contain 1–128 ASCII letters, digits,
dots, underscores or hyphens. Missing, invalid or duplicate headers receive
a generated ID. Reused IDs still get separate execution directories.
`/health` (with or without a trailing slash) bypasses request-ID handling and
request-file creation. `/health/deep` does not: each check run is logged like a request.

Request summaries include method, path, HTTP status, elapsed seconds,
response completion, execution outcome, generation outcome, retrieval
outcome, document count and which guard blocked the request.

`outcome`:
- `finished`: the application returned.
- `client_disconnected`: the client went away before the response completed.
- `failed`: an unhandled exception. Before the response started, the
  middleware logs the traceback once and answers HTTP 500 itself, so the 500
  keeps its RUN id and `x-request-id`.
- `cancelled`: the request task was cancelled.

HTTP 200 and `response_complete=True` do not guarantee successful answer
generation: a handled LLM failure can still complete the response stream.

`generation_outcome` tracks the answer-generation LLM call:
- `not_started`: the tracked LLM call was not reached.
- `running`: the call started but no terminal outcome was recorded.
- `succeeded`: the LLM call completed; answer quality and citations
  are not assessed by this field.
- `failed`: a generation failure was recorded.
- `cancelled`: cancellation reached the tracked generation call (e.g. the
  output guard stopped the stream).
- `stopped_early`: the consumer closed the generation stream.

A recorded generation failure is preserved for the rest of the request.
The middleware also emits a WARNING when a request ends with that failure.

`retrieval_outcome` (with `documents`, the count passed to generation):
- `not_started`: retrieval was not reached (e.g. the input guard blocked).
- `ok`: documents were retrieved (and reranked, or reranking is disabled).
- `empty`: the search succeeded but matched nothing.
- `failed`: embedding or Qdrant failed; the answer was generated without
  documents. A failure is preserved for the rest of the request.
- `rerank_fallback`: reranking failed; documents are in vector-search order.

`failed` and `rerank_fallback` also emit a WARNING
(`Request ended with degraded retrieval`), since such requests still end with
HTTP 200 and `generation_outcome=succeeded`.

`blocked_by` names the first guard that blocked the request: `input_guard`,
`output_blocklist`, `output_classifier` or `output_guidelines` (`-` if none).
Output-guard blocks stop generation, so they usually show
`generation_outcome=cancelled`.

### Stage timings

Embedding, sparse (BM25) encoding, Qdrant search, reranking and LLM calls log
elapsed seconds. Qdrant search lines show `hybrid=True` only when a sparse
vector was actually sent (BM25 can fall back to dense-only per request).
Qdrant search timing includes client initialization and filter retries.
Reranking logs distinguish completion, disabled mode and failure with
fallback to vector-search order.

LLM lines name the task (`task=generation`, `query_rewrite`,
`filter_extraction`, `input_guard`, `output_classification`). Streaming LLM
timing includes time spent yielding chunks to the consumer; `first_chunk_s` is
the time to the first content chunk (`-` if none arrived), which separates a
slow start from slow token output. A stream the
consumer stops early logs `LLM streaming ended early` with its reason and
`output_chars`.

Routine httpx and httpcore messages are suppressed at INFO.
Set LOG_LEVEL=DEBUG to restore detailed HTTP diagnostics.

Confirmed blocklist hits log the matched text, match type and up to 20
characters of context either side at WARNING. Output-classifier blocks are
also WARNING. Whole-word matches (and their
context) use normalized, lowercased text, which may differ from the original
answer. Tentative matches do not produce blocking warnings.

### Rotation and retention

Files rotate around 5 MiB. Process logs keep three backups; request logs
keep one backup.

Completed directories receive a `.finished` marker after their handler
closes. Process markers are written during normal Python exit.

Cleanup runs at startup and when logged requests begin, at most once per
minute per process and log directory, off the event loop. It removes matching
directories whose finished marker is older than seven days.

Directories without a marker (left by a crashed or killed process) are removed
seven days after their last write, unless their PID belongs to another running
process. Several containers sharing one LOG_DIR do not share a PID namespace,
so give each its own directory.

Uncaught main-thread exceptions after logging configuration are recorded
through the configured handlers.

### Server logging

The entry point starts Uvicorn with `log_config=None` and the configured
log level so it uses the application logging configuration. This applies only
when started as `python src/main.py` (as in the Dockerfile); `uvicorn main:app`
uses Uvicorn's own logging configuration.
