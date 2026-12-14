# ChaBo

A RAG (Retrieval-Augmented Generation) orchestrator API built with FastAPI, LangChain, and LangGraph. ChaBo orchestrates embedding, vector search, reranking, and LLM generation to answer queries using retrieved context. It also supports query rewriting (including cross-lingual), LLM-based metadata filtering, and optional input/output safety guardrails.

## Optional trusted managed context

An operator may set a dedicated 64-hex `MANAGED_CONTEXT_KEY` to register the private
`POST /internal/v1/managed-answer` adapter. Without it the route does not exist.
Expose it only to the trusted backend coordinator, never directly to browsers.
Requests require `Authorization: Bearer <MANAGED_CONTEXT_KEY>` and bounded JSON:
`messages` (by default up to nine user/assistant messages, last role user) and
`documents` (by default up to five `{id, ordinal, title, content}` objects). By
default `id` is a 32-hex artifact ID, the body is limited to 64 KiB, document text
to 24 KiB and history to 24 KiB. All limits are configurable under the optional
`[managed_context]` section of `params.cfg` (or `params.override.cfg`); see the
commented defaults there. Unknown fields, system prompts and invalid credentials
are rejected.

The backend must authorize the user/bot/collection and enforce document lifecycle
before supplying context. The adapter passes documents into the existing graph
as retrieval results, preserving configured generation and output guards. Empty
results remain empty and never trigger default-corpus retrieval. It returns
`{"answer":"..."}`; provider failures return a safe 503 rather than answer text.
It is initially non-streaming. All public LangServe/OpenAI routes, schemas and
default retrieval remain unchanged. Central identity, history and logging belong
to the backend coordinator, not this adapter. This feature is independent of
provider PR #66; HF router support requires that separately reviewed provider.

## Architecture

```mermaid
flowchart LR
    subgraph Frontends["Frontends"]
        UI1["ChaBo-ChatUI (LangServe)<br/>/chatfed-ui-stream<br/>/chatfed-with-file-stream"]
        UI2["Any UI — curl, OpenWebUI, LibreChat, ...<br/>/v1/chat/completions (OpenAI-compatible)"]
    end

    subgraph ChaBo["ChaBo"]
        direction LR
        ingest(["Ingest"])
        rewrite{{"Rewrite*"}}
        extract{{"Extract Filters*"}}
        guard{{"Input Guard*"}}
        gate{{"Gate"}}
        blocked["Blocked Response"]
        embed["Embed (HF)"]
        search[("Smart Search (Qdrant)")]
        rerank["Rerank (HF)"]
        generate["Generate (Multi-LLM)"]
        outguard{{"Output Guard*"}}

        ingest --> rewrite --> extract --> gate
        ingest -. "parallel" .-> guard --> gate
        gate -- unsafe --> blocked
        gate -- safe --> embed --> search --> rerank --> generate --> outguard
    end

    UI1 --> ingest
    UI2 --> ingest
    blocked --> Response(("Streamed Response"))
    outguard --> Response
```

**Pipeline:** Query → [Rewrite*] → Extract Filters* → Smart Search → Rerank → Generate → [Output Guard*]
(with citations), with [Input Guard*] running as a parallel branch off the initial query that
gates retrieval on a safe verdict.

> Stages marked `*` are optional and configured in `params.cfg`; all are off unless enabled.
> Both frontends are served by the same graph — see [API Endpoints](#api-endpoints) below.

> **Smart Search** applies LLM-extracted metadata filters to narrow Qdrant results before reranking. Filters are pulled from the current query, with conversation history as fallback. When filters are applied, ChatUI displays a footnote at the end of each response (e.g. *🔍 Searched within: category: news · lang: en*) — including a note if the AND-safeguard fired and narrowed the filter to the priority field. Activated only when `filterable_fields` is configured under `[metadata_filters]` in `params.cfg` — omit or leave empty for standard unfiltered search.

> **Query rewriting** normalises the query (term/acronym expansion, pronoun resolution, query completion) and can translate it into the corpus language before retrieval. Grounded by `instance.yaml`'s `db_context` key (see Instance Configuration below). Configured under `[query_rewriter]`.

> **Guardrails** are two independent, opt-in defenses. The **input guard** classifies the query for prompt-injection/jailbreak and harmful content before retrieval (runs in parallel with rewrite/filter, ≈zero added latency); an unsafe verdict short-circuits to a fixed message. The **output guard** screens the streamed answer against a multilingual blocklist and replaces it with a notice on a hit. Configured under `[input_guard]` / `[output_guard]`.

**Supported LLM Providers:** HuggingFace (your own Inference Endpoint or vLLM/TGI server via `huggingface`, hosted models via the HF router with `huggingface_router`), OpenAI, Anthropic, Cohere, Mistral, Azure OpenAI

## Deployment

Deploy ChaBo as a standalone API using the root `Dockerfile`. This is the setup used on HuggingFace Spaces, where a frontend (e.g. ChatUI) runs separately. Full-stack deployment (ChatUI, local TEI, local Qdrant via Docker Compose) lives in a separate stack outside this repo.

**Prerequisites:** Remote HuggingFace Inference Endpoints for embedding and reranking, an existing Qdrant instance, and API keys.

#### Configuration

Edit `params.cfg` with your service endpoints:

```ini
[hf_endpoints]
embedding_endpoint_url = https://your-embedding-endpoint.huggingface.cloud
reranker_endpoint_url = https://your-reranker-endpoint.huggingface.cloud

[qdrant]
mode = native
url = https://your-qdrant-instance.cloud.qdrant.io:6333
collection = your_collection

[retrieval]
top_k = 20
reranker_top_k = 5
# Set to false to skip reranking and keep the first reranker_top_k results in retrieval order.
reranker_enabled = true
# Set to true to combine dense and BM25 sparse retrieval.
hybrid_enabled = false

[generator]
PROVIDER = huggingface_router
MODEL = Qwen/Qwen3.8-27B:fastest
MAX_TOKENS = 1024
TEMPERATURE = 0.1
ORGANIZATION = XYZ
# Turn reasoning off for faster, cheaper answers (see "LLM providers" below)
CHAT_MODEL_KWARGS = {"reasoning_effort": "none"}
CONTEXT_META_FIELDS = filename,project_id,document_source
TITLE_META_FIELDS = filename,page

[metadata_filters]
filterable_fields = project_id:str,year:int,tags:list

[conversation_history]
MAX_TURNS = 3
MAX_CHARS = 8000
```

Put `#` comments on their own lines in `params.cfg` and `params.override.cfg`,
as shown above. A `#` that follows a space starts a comment, so
`key = value  # note` is read as `value`.

If Qdrant is accessed through a Gradio gateway on Hugging Face Spaces, use
`mode = gradio` and the full `https://` URL:

```ini
[qdrant]
mode = gradio
url = https://your-org-your-space.hf.space
collection = your_collection
```

A bare hostname is rejected at startup: `gradio_client` would read it as a
Hugging Face Space ID and fail with a 404.

#### LLM providers

Each task's chat model is built with LangChain's
[`init_chat_model`](https://python.langchain.com/api_reference/langchain/chat_models/langchain.chat_models.base.init_chat_model.html).
ChaBo adds only the connection settings (key, URL, billing header).

| `PROVIDER` | Use for | Key (env var) |
|---|---|---|
| `huggingface_router` | Hosted models via `https://router.huggingface.co/v1` | `HF_TOKEN` |
| `huggingface` | Your own endpoint: HF Inference Endpoint, vLLM or TGI, via `<url>/v1` | `HF_TOKEN` |
| `openai`, `azure` | OpenAI, Azure AI Foundry (`AZURE_ENDPOINT`; `endpoint_url` in a profile) | `OPENAI_API_KEY`, `AZURE_API_KEY` |
| `anthropic`, `cohere`, `mistralai` | Native APIs | `ANTHROPIC_API_KEY`, `COHERE_API_KEY`, `MISTRAL_API_KEY` |

**HF router:** pick the provider after the model name: `Qwen/Qwen3.8-27B:novita`,
`:fastest` or `:cheapest`. Without a suffix, the router picks and fails over
automatically; a pinned provider never fails over. `INFERENCE_PROVIDER` still
works and only adds the suffix. Optional `ORGANIZATION` sets the
`X-HF-Bill-To` header. Rate-limit (429) and 5xx errors are retried up to 2
times by the OpenAI SDK before failing.

**Your own endpoint:** set `MODEL` to the served model name and `ENDPOINT_URL`
to the endpoint (`llm_endpoint_url` in the other sections). vLLM rejects any
other model name. `MODEL = <endpoint URL>` alone still works: the served name
is read from `<url>/v1/models` at startup, or on the first request if the
endpoint is asleep. vLLM is recommended (HF's default
engine). For reasoning models, keep `--reasoning-parser` in its server
arguments (HF's default sets it); without it the model's `<think>` text reaches
the answer.

`PROVIDER = huggingface` with a hosted model ID (no URL) is deprecated: it logs
a warning and is sent through the HF router.

**Startup check:** for both HF providers, ChaBo reads `/v1/models` once per
URL at startup (waiting at most 5 s per URL) and logs a warning, never an
error, when the model or pinned provider isn't live, a `CHAT_MODEL_KWARGS`
setting or `reasoning_effort` level isn't supported, `MAX_TOKENS` is above the
limit, or your endpoint is unreachable. Endpoints with `wake_early` are skipped, so a start doesn't wake them.

#### LLM profiles and fallbacks

Instead of repeating provider, model and keys in every task, define each model
once as a profile and reference it from tasks. Tasks keep their own
`max_tokens` / `temperature` (and optional `chat_model_kwargs`, merged over the
profile's). A task with a profile ignores its own provider/model keys; tasks
without one work as before.

```ini
[llm.qwen_novita]
provider = huggingface_router
model = Qwen/Qwen3.8-27B:novita
chat_model_kwargs = {"reasoning_effort": "none"}

[llm.qwen_auto]
provider = huggingface_router
model = Qwen/Qwen3.8-27B             # no suffix: HF picks the provider

[llm.qwen_own]
provider = huggingface
model = Qwen/Qwen3.8-27B
endpoint_url = https://xxxx.endpoints.huggingface.cloud
wake_early = true
scale_up_timeout_s = 120
endpoint_name = my-org/qwen-own        # optional: lets /health/deep read its state

[generator]
PROFILE = qwen_novita
FALLBACK_PROFILES = qwen_auto, qwen_own
MAX_TOKENS = 1024

[input_guard]
llm_profile = qwen_novita            # no fallback
```

| Profile key | Meaning |
|---|---|
| `provider`, `model` | Required, as in the provider table above |
| `endpoint_url` | Azure resource URL (`provider = azure`) or your own HF endpoint |
| `inference_provider`, `organization` | HF router provider suffix and `X-HF-Bill-To` |
| `api_key_env` | Env var holding the key (default per provider, e.g. `HF_TOKEN`); lets two Azure resources use different keys |
| `chat_model_kwargs`, `chat_template_kwargs` | As the task keys of the same name |
| `wake_early` | Own endpoint that scales to zero: woken in the background as soon as an earlier step of the chain fails |
| `scale_up_timeout_s` | Sends `X-Scale-Up-Timeout`, so HF holds the request while the endpoint starts instead of returning 503 |
| `endpoint_name` | `<namespace>/<name>` of a `wake_early` endpoint; `/health/deep` reads its state through the HF Endpoints API instead of calling it |

Unknown profile names, unknown keys and typos fail at startup with the section name.
Environment overrides follow the task keys, e.g. `GENERATOR_PROFILE`,
`GENERATOR_FALLBACK_PROFILES`, `QUERY_REWRITE_LLM_FALLBACK_PROFILES`.

**Fallbacks** (`FALLBACK_PROFILES` / `llm_fallback_profiles`, any task): when a
step fails before its first token, the next profile answers that request. An
error after the answer has started is not retried, so an answer never mixes two
models. Log lines show `served_by=` and `failed_steps=`. Every step of a chain
is explicit, so to fall back from a pinned HF provider to the router's own
choice, add a profile without the suffix (as `qwen_auto` above).

**Circuit breaker:** one failure only falls back for that request. After 3
consecutive failures a profile is skipped without a request for 5 minutes,
then one request tests it. Breakers are per profile, shared by all tasks, and
kept in memory per process.

```ini
[llm_fallback]
failure_threshold = 3
cooldown_s = 300
```

#### Metadata Filters Setup

Enabling `filterable_fields` requires two additional steps beyond `params.cfg`:

**1. Set `filters` in `INSTANCE_CONFIG_DIR/instance.yaml`** with valid values for each declared field (see Instance Configuration below):

```yaml
filters:
  project_id: ["proj-001", "proj-002", "proj-003"]
  year: [2022, 2023, 2024]
  tags: ["report", "policy", "technical"]
```

Every field listed in `filterable_fields` must have an entry here — ChaBo validates this at startup and will refuse to start if any field is missing. Values must exactly match what is stored in your Qdrant collection (the LLM will snap user queries to the closest match from this list).

**2. Ensure your Qdrant payloads use the correct schema.** ChaBo expects filterable fields stored as a nested `metadata` object inside each point's payload:

```json
{
  "text": "document content...",
  "metadata": {
    "project_id": "proj-001",
    "year": 2023,
    "tags": ["report", "policy"]
  }
}
```

Fields stored as top-level keys or as JSON strings will not be found by the filter. If you use `upload_parquet.py` for ingestion (see Data Upload below), this schema is handled automatically.

> Omit or leave `filterable_fields` empty to run standard unfiltered search — no `instance.yaml` changes needed.

#### Query Rewriting & Guardrails Setup (optional)

Three optional pipeline stages, all configured in `params.cfg` and **off by default**. Omit each section (or set `enabled = false`) to skip it.

> **Upgrading from an earlier version:** each optional stage now uses its **own** independent LLM config (`llm_provider` / `llm_model`, etc.) under its own `params.cfg` section — there is no fallback to `[generator]` anymore. If you already have `[metadata_filters] filterable_fields` set and/or `[query_rewriter] enabled = true`, you must add `llm_provider` / `llm_model` (and, for HuggingFace, `llm_inference_provider` / `llm_organization`) under those same sections before upgrading, or ChaBo will fail to start. The startup error names the exact missing key, e.g. `LLM config missing: [metadata_filters] llm_provider (or env FILTER_EXTRACTION_LLM_PROVIDER) is required.` See the example blocks below for the full set of keys each stage expects.
>
> **No implicit reuse of `[generator]` across stages, ever — not even as a fallback.** This isn't just an upgrade-time gotcha: there is no mechanism, now or later, where an unconfigured guard/filter/rewriter stage silently falls back to the main generation model. If you want the input guard (or output classifier, filter extraction, query rewriter) to run on the *same* underlying model/endpoint you already use for generation, you must explicitly repeat those same `provider` / `model` values (and any provider-specific fields, e.g. `inference_provider` / `organization` for HuggingFace) under that stage's own section — copy-paste, not inheritance. An unconfigured stage that's turned on fails to start rather than quietly reusing `[generator]`.

**Query rewriter** — normalises the query and optionally translates it into the corpus language before retrieval:

```ini
[query_rewriter]
enabled = true
target_language =                   # ISO code (e.g. "ar") for cross-lingual rewriting; empty to disable
```

Grounding (corpus abstract + glossary) comes from `INSTANCE_CONFIG_DIR/instance.yaml`'s `db_context` key — see Instance Configuration below. With an empty/absent abstract and glossary it runs in conservative mode (pronoun/filler/language normalisation only) and logs a startup warning.

**Input guard** — classifies the query before retrieval; an unsafe verdict short-circuits to `blocked_message`:

```ini
[input_guard]
enabled = true
mode = llm                    # 'llm' = in-context classification via its own LLM (see llm_* below); 'classifier' calls a Qwen3Guard-Gen endpoint
endpoint_url =                 # required for mode = classifier, e.g. http://qwen3guard:8000
model = Qwen/Qwen3Guard-Gen-0.6B
llm_provider = huggingface     # required for mode = llm — its own independent LLM config, no fallback to [generator]
llm_model = ...
llm_max_tokens = 64
llm_temperature = 0.0
block_controversial = false
timeout_s = 2.0                # on timeout/error the guard fails open (allows the query)
blocked_message = I'm sorry, but I can't help with that request.
```

> `mode = llm` needs no extra infrastructure beyond its own `llm_*` config above, but its latency tracks that model — set `timeout_s` above its typical response time or the guard will time out and fail open (silently disabling protection). It does **not** reuse `[generator]`'s model — see the note above. `mode = classifier` needs a Qwen3Guard-Gen endpoint (see the `guard` Compose profile below).

**Output guard** — two independent sub-features, both off by default, applied to the streamed answer:

```ini
[output_guard]
# 1. Windowed classification — re-classifies a sliding window of the streamed
#    answer as it's generated; a hit stops the stream and classification_message
#    replaces it. Same mode/backend choice as the input guard.
classification_enabled = true
mode = llm                     # 'llm' or 'classifier', same semantics as input_guard
endpoint_url =                 # required for mode = classifier
model = Qwen/Qwen3Guard-Gen-0.6B
llm_provider = huggingface     # required for mode = llm — its own independent LLM config
llm_model = ...
window_chars = 200             # re-classify every N new chars of the answer
block_controversial = true
timeout_s = 5.0
classification_message = This application is not able to answer certain queries. Please try again.

# 2. Keyword blocklist — screens the stream against a multilingual term list
#    (Arabic-aware normalisation + CJK/Thai substring matching).
blocklist_enabled = true
blocklist_path = src/components/guardrails/blocklist.txt
blocklist_message = There was an error in the output. Please try again.
```

#### System Prompt: Framework Values vs Instance Guidelines

The generator's system prompt is composed from three layers, in this order:

1. **`FRAMEWORK_VALUES`** — the framework owner's non-negotiable content rules (currently: don't dispute scientific consensus, stay politically/religiously neutral, avoid divisive stances). This is a **code-only constant** in `src/components/generator/prompts.py` — it is never read from `params.cfg` or any instance file, and changing it requires a deliberate source edit, not a config flip.
2. **`BASE_PROMPT`** — the generic RAG instructions (citation format, context-only answers, formatting) — the same for every deployment.
3. **Instance guidelines** *(optional, off by default)* — your own deployment-specific guidance (tone, domain scope, formatting preferences), loaded from `INSTANCE_CONFIG_DIR/instance.yaml`'s `instance_guidelines` key (see Instance Configuration below) — empty/absent = none.

If an instance guideline ever conflicts with a Framework Value, the composed prompt tells the model the Framework Value takes precedence.

`BASE_PROMPT` has no follow-up-question policy: by default answers end without suggesting a follow-up question. A deployment that wants follow-ups (or other short answer-shaping rules) adds them via `instance.yaml` — in `instance_guidelines` (system prompt), or in `instance_user_instructions`, which places them in the user message after the question and before the closing language instruction. Prefer `instance_guidelines`; use `instance_user_instructions` only for short rules that the model follows unreliably from the system prompt, since text placed next to the question carries strong weight and can override `BASE_PROMPT` behaviour (e.g. citations) if it contradicts it.

**Output-guard enforcement of these two layers is asymmetric, by design:** the windowed output classifier (above) always checks the answer against `FRAMEWORK_VALUES` (a violation always blocks, using `classification_message` — not configurable). It can *additionally* check compliance with your instance guidelines, but only under `mode = llm` (the `classifier`/Qwen3Guard-Gen backend is a fixed-taxonomy model and cannot evaluate custom instance text at all). The consequence for instance-guideline non-compliance is your own choice:

```ini
[output_guard]
guideline_enforcement = off   # off (default) | warn (log only) | block (stop the stream, same as a framework violation)
```

This exists so a deployment can check its own rules against itself without ever being able to weaken the framework-values check — `guideline_enforcement` has no effect on Framework Values enforcement, which is always on.

Pass API keys as environment variables at runtime:

| Variable | Required | Description |
|----------|----------|-------------|
| `HF_TOKEN` | Yes | HuggingFace API token |
| `QDRANT_API_KEY` | Yes | Qdrant API key |
| `OPENAI_API_KEY` | If using OpenAI | OpenAI API key |
| `ANTHROPIC_API_KEY` | If using Anthropic | Anthropic API key |
| `COHERE_API_KEY` | If using Cohere | Cohere API key |
| `AZURE_API_KEY` | If using Azure OpenAI | Azure OpenAI API key (shared by all tasks; a profile can name another variable with `api_key_env`) |
| `LOG_LEVEL` | No (default `INFO`) | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `LOG_TO_FILE` | No (default `false`) | `true` also writes per-process and per-request log files to `LOG_DIR` (default: console only). Startup fails if `LOG_DIR` isn't writable |
| `LOG_DIR` | No (default `logs`) | Log file directory, and the mount point in a container (e.g. `/app/logs`) |
| `LOG_COLOR` | No (default `auto`) | `auto`, `always` or `never` |

**Azure:** every task using `provider = azure` needs its own endpoint: `[generator] AZURE_ENDPOINT` and `llm_azure_endpoint` in `[metadata_filters]` / `[query_rewriter]` / `[input_guard]` / `[output_guard]` (env: `GENERATOR_AZURE_ENDPOINT`, `FILTER_EXTRACTION_LLM_AZURE_ENDPOINT`, `QUERY_REWRITE_LLM_AZURE_ENDPOINT`, `INPUT_GUARD_LLM_AZURE_ENDPOINT`, `OUTPUT_CLASSIFICATION_LLM_AZURE_ENDPOINT`). In a profile the key is `endpoint_url`. It must be a full `https://` URL; ChaBo refuses to start otherwise, to avoid requests (and the Azure key) going to api.openai.com, the OpenAI SDK's default.

**Model settings and reasoning (optional):** `[generator] CHAT_MODEL_KWARGS` and `llm_chat_model_kwargs` in the other four sections (env: `GENERATOR_CHAT_MODEL_KWARGS`, `FILTER_EXTRACTION_LLM_CHAT_MODEL_KWARGS`, …) take a JSON object of optional settings for the provider's LangChain chat class. These settings are applied last and can override ChaBo's defaults for options such as reasoning effort, temperature, token limits, and timeouts. Select the model with `MODEL` or the task's equivalent model setting. The keys `model` and `model_name` are rejected in this JSON object. Other examples include `{"top_p": 0.9, "seed": 42, "max_retries": 3, "timeout": 60, "extra_body": {"top_k": 20}}`; see the [ChatOpenAI](https://python.langchain.com/api_reference/openai/chat_models/langchain_openai.chat_models.base.ChatOpenAI.html), [ChatAnthropic](https://python.langchain.com/api_reference/anthropic/chat_models/langchain_anthropic.chat_models.ChatAnthropic.html), [ChatCohere](https://python.langchain.com/api_reference/cohere/chat_models/langchain_cohere.chat_models.ChatCohere.html) and [ChatMistralAI](https://python.langchain.com/api_reference/mistralai/chat_models/langchain_mistralai.chat_models.ChatMistralAI.html) references. Reasoning models are slow and costly by default and can return an empty answer when reasoning uses up `MAX_TOKENS` (ChaBo logs a warning). To turn reasoning down:

| Provider | Setting |
|---|---|
| `huggingface_router`, `openai`, `azure`, `huggingface` (vLLM) | `{"reasoning_effort": "none"}` (levels depend on the model) |
| `anthropic` | `{"reasoning_effort": "low"}` or `{"thinking": {...}}` |
| `mistralai`, or Mistral via `huggingface_router` | `{"reasoning_effort": "low"}` for Mistral Large 4, which always reasons and rejects `none` (the HF router's model list wrongly offers `none`); some Mistral models, e.g. Mistral Medium 3.5, accept `none`. See [Mistral's docs](https://docs.mistral.ai/studio-api/conversations/reasoning/adjustable). |
| self-hosted vLLM/SGLang | also `CHAT_TEMPLATE_KWARGS = {"enable_thinking": false}` |

`CHAT_TEMPLATE_KWARGS` / `llm_chat_template_kwargs` send chat-template variables in the request body for `huggingface`, `huggingface_router`, `openai` and `azure`; other providers fail at startup if it is set. The HF router now ignores `enable_thinking`, so use `reasoning_effort` there. Whether a server honours a setting depends on the server.

**Source list (optional):** `[generator] SOURCES_DISPLAY` (env: `GENERATOR_SOURCES_DISPLAY`) chooses which sources are listed under the answer: `cited` (default, only the sources the answer cites) or `all_retrieved` (every document given to the model). Each source is labelled with the `[n]` the answer uses for it, gaps included (`- [2] …`, `- [4] …`). `all_retrieved` needs a ChaBo-ChatUI release that reads the number on each source line; older releases label the chips wrongly. Format details: [`docs/api-spec.md`](docs/api-spec.md), "Sources and citation numbers".

#### Build and Run

```bash
docker build -t chabo .
docker run -p 7860:7860 \
  -e HF_TOKEN=your_token \
  -e QDRANT_API_KEY=your_key \
  chabo
```

To keep log files on the host (logs go to the console only by default):

```bash
docker run -p 7860:7860 \
  -e HF_TOKEN=your_token \
  -e QDRANT_API_KEY=your_key \
  -e LOG_TO_FILE=true -e LOG_DIR=/app/logs \
  -v /var/log/chabo:/app/logs \
  chabo
```

The host directory must be writable by the container user. Log files contain excerpts of user queries; see DEVELOPER.md "Logging and troubleshooting".

## Instance Configuration

The image this repo publishes is generic and instance-blind — it ships no corpus content,
filter values, or per-deployment prompt text. Everything specific to one deployment is
supplied at runtime via the `INSTANCE_CONFIG_DIR` environment variable, pointing at a
directory with up to three files. All three are optional; if `INSTANCE_CONFIG_DIR` is unset,
or a given file is absent, that piece falls back to a safe generic default (empty filters, no
extra blocklist terms, no instance guidelines, default prompt wording) — no behavior change
from today.

| File | Tier | Format | Contains |
|---|---|---|---|
| `params.override.cfg` | 1 — pipeline knobs | INI, same `[section]key=value` shape as `params.cfg` | Retrieval tuning, endpoints, provider/model selection, guardrail toggles. Layered on top of `params.cfg`; later value wins per key. |
| `prompt_overrides.md` | 1 — prompt engineering | Markdown, `## section_name` headers | `query_rewrite_steps`, `filter_extraction_steps` — overrides the *decision-making* portion of those two prompts only. The output JSON schema/contract is always core-owned and never overridden, so a bad override can degrade quality but can't break parsing. |
| `instance.yaml` | 2 — safe content | YAML, five independent top-level keys | `filters` (valid values for `[metadata_filters] filterable_fields`), `db_context` (`abstract`/`glossary` for the query rewriter), `blocklist` (`{lang: [terms]}`, additions on top of the shipped list — never removes from it), `instance_guidelines` (plain text appended to the system prompt, subordinate to the framework's non-negotiable content rules), `instance_user_instructions` (short plain-text rules placed in the user message after the question — see "System Prompt" above). |

**Tier 1 is "change at your own risk."** These values affect pipeline behavior directly — a
bad edit can degrade retrieval or generation quality, not just wording. Tier 2 is safe for a
non-engineer to edit: worst case is a less helpful answer, never a broken pipeline.

`instance.yaml` example, showing all five keys:

```yaml
filters:
  crop_type: ["wheat", "maize", "cotton"]
  title: ["Cultivation and producing Wheat", "Cultivation and producing Maize"]

db_context:
  # Short natural-language description of what's in the document store
  # (domain, scope, time period, document types).
  abstract: "Agricultural extension guides published by the Ministry of Agriculture, covering crop cultivation practices."
  # Each entry: canonical term to rewrite into, plus acronyms/synonyms/variant
  # spellings that should resolve to it, and an optional short gloss for the LLM.
  glossary:
    - canonical: "Egyptian Ministry of Agriculture and Land Reclamation"
      aliases: ["MALR", "Ministry of Agriculture"]
      definition: "Egyptian government body responsible for agricultural policy."

blocklist:
  # Additions only, per language — layered on top of the shipped list, never
  # removes from it.
  en: ["some-term"]
  ar: ["مصطلح"]

instance_guidelines: |
  Keep answers focused on crop cultivation topics. Prefer metric units.

instance_user_instructions: |
  If the context covers a useful related topic your answer did not, end with one short
  follow-up question offering to explain it. Skip it when you only explain missing information.
```

Note: `db_context`'s `target_language` for cross-lingual rewriting is **not** part of this
key — it's configured separately via `[query_rewriter] target_language` in `params.cfg` (or
`params.override.cfg`).

Example layout (working starting-point copies of all three files are in
[`instance_config.example/`](instance_config.example/) — copy that directory, rename it, and
edit it in place):

```
instance_config/
├── params.override.cfg
├── prompt_overrides.md
└── instance.yaml
```

```bash
docker run -p 7860:7860 \
  -e HF_TOKEN=your_token \
  -e QDRANT_API_KEY=your_key \
  -e INSTANCE_CONFIG_DIR=/app/instance_config \
  -v $(pwd)/instance_config:/app/instance_config \
  chabo
```

## Data Upload

To populate a Qdrant collection with your embedding data, place your data file at `data/data.parquet` and run (inside the activated `chabo_env` virtual environment, or via `docker exec` into a running `chabo` container):

```bash
python src/components/ingestor/upload_parquet.py \
    --file data/data.parquet \
    --collection YOUR_COLLECTION_NAME \
    --vector_size 1024
```

Deployments built from ChaBo-Deploy ingest through their own path instead: the Qdrant Space's `initialize_qdrant.py` (HF Spaces) or the compose README's ingestion example. `upload_parquet.py` remains a development tool.

**For hybrid retrieval**, add `--hybrid`. This builds the collection with a *named* dense vector plus a BM25 sparse vector, and computes the sparse vectors from each chunk's `text`:

```bash
python src/components/ingestor/upload_parquet.py \
    --file data/data.parquet \
    --collection YOUR_COLLECTION_NAME \
    --vector_size 1024 \
    --hybrid \
    --sparse_language english        # use 'arabic' for an Arabic corpus
```

> **`--sparse_model` and `--sparse_language` must match `[retrieval] sparse_model` and `sparse_language` in `params.cfg`.** `upload_parquet.py` doesn't record them on the collection. Collections built by ChaBo-Deploy ingestion (Qdrant Space with `SPARSE_MODEL` set, or the compose hybrid example) store their BM25 recipe in the collection metadata (`chabo_retrieval`); the orchestrator reads it at startup and uses it instead of `params.cfg`, with a warning if they differ.

Hybrid needs a **fresh** collection — an existing dense-only collection stores one unnamed vector and cannot gain a sparse one in place, so re-ingest under a new `--collection` name. It also requires **Qdrant server 1.17 or newer** (weighted RRF); this isn't checked at startup, but a failed hybrid search logs a hint about it. Both `[qdrant]` modes are supported: `native`, and `gradio` with a ChaBo-Deploy Qdrant Space that has hybrid support (its `collection_info` API, checked at startup; older Spaces fail with a message to redeploy). With `hybrid_enabled = false`, requests to the Space are unchanged.

Only `Qdrant/bm25` is tested as `sparse_model`; neural sparse models (e.g. SPLADE) are not supported, since the sparse vector uses Qdrant's IDF modifier, which suits BM25 only. Its assets (stopword lists for 18 languages) are baked into the image, so hybrid startup needs no HF Hub access.

**Tuning (`[retrieval]`).** Hybrid runs a dense search (meaning) and a BM25 search (exact words), each returning `prefetch_top_k` candidates (default 100, must be ≥ `top_k`). Reciprocal Rank Fusion merges the two lists by rank, roughly `dense_weight / (rrf_k + dense rank) + sparse_weight / (rrf_k + sparse rank)`, so documents found by both searches rise to the top. Only the ratio of `dense_weight` / `sparse_weight` matters (default 0.5 / 0.5): favour sparse (e.g. 0.3 / 0.7) when exact terms such as project IDs, acronyms or names matter, favour dense (e.g. 0.7 / 0.3) for paraphrased or cross-language questions. Keep `rrf_k = 60`, the standard value. With the reranker on, fusion decides which `top_k` candidates reach it; the reranker sets the final order.

**Expected parquet schema** — the file must have two columns:

| Column | Type | Description |
|--------|------|-------------|
| `vector` | list of float | Pre-computed embedding vector for this chunk |
| `payload` | dict | Must contain `text` (string) and `metadata` (dict) |

Each row becomes one Qdrant point with three components:

```
id      → auto-assigned as row index
vector  → df.vector  (your pre-computed embedding)
payload → { "text": "...", "metadata": { "field": "value", ... } }
```

The `metadata` dict inside `payload` is where filterable fields live (see Metadata Filters Setup above). The upload script handles collection creation automatically if it does not already exist.

> **Note:** Use the same collection name as in your `params.cfg` and the correct vector dimension for your embedding model (e.g. 1024 for BGE-large, 768 for BGE-base). The `vector_size` must match when the collection is first created — it cannot be changed afterwards.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check; also reports the running `version` and `commit` (`dev`/`unknown` outside a release image) |
| `/health/deep` | GET | Whether each piece of the instance's infrastructure is serving; only with `HEALTH_API_KEY` set (see below) |
| `/docs` | GET | Interactive API documentation |
| `/v1/chat/completions` | POST | OpenAI-compatible chat, streaming or single response |
| `/v1/models` | GET | OpenAI-compatible model listing (frontend discovery) |
| `/chatfed-ui-stream` | POST | Text query streaming (LangServe — ChatUI) |
| `/chatfed-with-file-stream` | POST | File upload + query streaming (LangServe — ChatUI) |

### Deep health check

`/health` only says the process is up. `/health/deep` checks whether each piece of the
instance's infrastructure is serving, one entry per component, each with its own status
(`ok`, `error`, `not_checked`, `skipped`), latency and error. There is no overall verdict:
a dashboard groups the entries.

It is off unless the `HEALTH_API_KEY` env var is set, and returns 404 without the matching
`X-Health-Token` header:

```bash
curl -H "X-Health-Token: $HEALTH_API_KEY" http://localhost:7860/health/deep
```

| Kind | Components | How |
|---|---|---|
| `service` | `qdrant`, `embedding`, `reranker`, guard classifier endpoints | Qdrant collection status and point count where available. A Gradio wrapper without `/collection_info` reports `not_checked`. Embedding and reranker make one call each. Guard endpoints use `GET /v1/models`. |
| `llm` | `llm.<profile>`, each profile once (`llm.legacy:<task>` without profiles) | One real call with `max_tokens = 1` to the profile's API, outside the fallback chain and its circuit breakers. Shows provider, model, the tasks using it and its circuit state. A `wake_early` endpoint is never called: its state comes from the HF Endpoints API (`endpoint_name` profile key), or it is `not_checked` |
| `pipeline` | `pipeline.test_query` (opt-in) | One real question through the RAG pipeline; error when retrieval fails or finds nothing, generation fails, a guard blocks it or the answer is empty |
| `api` | every answer route this instance exposes | `error` when a required retrieval or test-query check fails or all generation steps fail or are blocked by a circuit breaker. If an eligible step is unprobed and none passed, generation availability is `not_checked`. Other failures appear under `failing`. The managed-answer route uses supplied documents and excludes the default retrieval checks and test query. |

Every check costs real calls (one short LLM call per profile; with `test_query`, one full
answer). Overlapping requests share one run even when caching is disabled. Completed
results are cached for `[health] cache_s` seconds. Settings are in the
commented `[health]` section of `params.cfg`.

### Connecting a frontend

`/v1/chat/completions` is frontend-agnostic. Any UI (e.g. OpenWebUI, LibreChat, curl etc.) can talk to it with no bespoke connector. The LangServe routes are the Chabo-ChatUI connector (kept for the existing deployments). 

Because generic UIs extract from files and pass raw text - so we just get them to send the filename and the text:
`files: [{"name": "report.pdf", "content": "<extracted text>"}]`.

```bash
curl -N http://localhost:7860/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chabo","stream":true,
       "messages":[{"role":"user","content":"When is wheat sown?"}]}'
```

Per-UI setup, the deviations from OpenAI's API (sampling params ignored, no `usage`), and
the OpenWebUI Pipe function are in documented in: 
[`docs/frontend-integration.md`](docs/frontend-integration.md). Behaviour is tuned in the
`[api]` section of `params.cfg`.


## Health Checks & Testing

The `tests/health/` directory contains scripts to verify your setup before or after deployment. These run **locally outside Docker**, against already-running services, using the project's virtual environment.

### Prerequisites

Before running any health checks ensure:
1. Services are up — Qdrant, embedding endpoint, reranker endpoint
2. `params.cfg` is configured with correct endpoint URLs and collection name
3. Required env vars are exported (`HF_TOKEN`, `QDRANT_API_KEY`, etc.)

### Setup

```bash
# Navigate to repo root — required for src/ imports to resolve
cd /path/to/chabo

```

### Running the full health suite

```bash
python tests/health/run_all.py
```

`run_all.py` checks each component in order and prints a pass/fail summary:

| Step | Check | What it verifies |
|------|-------|-----------------|
| 1 | Qdrant | Reachable and configured collection exists |
| 1 | Embedding endpoint | Returns a valid vector |
| 1 | Reranker endpoint | Returns scores |
| 2 | Retriever unit | Full retrieval + reranking returns ranked documents |
| 2 | RAG pipeline | End-to-end retrieval → streaming generation with a sample query |
| 2 | Metadata filters | Three sub-tests against live Qdrant: single-field filter returns docs; valid multi-field AND returns docs; impossible AND combination triggers the priority-field safeguard and retries with the first `filterable_fields` entry only |

Step 2 (component checks) only runs if all Step 1 connectivity checks pass. Logs are written to `tests/health/logs/` with a timestamp for each run.

> **Note — Metadata Filters check:** requires `filterable_fields` to be configured in `params.cfg` and the Qdrant collection to have the corresponding payload fields stored as nested dicts (not JSON strings).
>
> The three sub-tests are hardcoded to a sample corpus — **you must adapt them to your own collection** before running. Open `tests/health/test_components.py` and update the queries and filter values inside `test_metadata_filters()`:
>
> | Sub-test | What to change | Example (agriculture corpus) |
> |----------|---------------|------------------------------|
> | 1 — single field | Query + one valid field/value | `filters={"crop_type": ["wheat"]}` |
> | 2 — valid AND | Query + two fields that co-exist in your data | `filters={"crop_type": ["maize"], "title": "Maize cultivation in the old and new lands"}` |
> | 3 — safeguard | Query + an impossible combination (valid value for field 1, non-existent value for field 2) so AND returns 0 and the retry fires | `filters={"crop_type": ["wheat"], "title": "Cultivation and producing Maize"}` |
>
> The priority field (used in the safeguard retry) is always the **first key in `filterable_fields`** in `params.cfg`.

### Running individual scripts

```bash
# Retriever + pipeline tests only (skips connectivity pre-checks)
python tests/health/test_rag_pipeline.py
```

`test_rag_pipeline.py` is for manual, qualitative spot-checks during development — inspect
logs to verify retrieval scores and response quality for specific scenarios.

Edit the `test_cases` list to add your own scenarios. The examples below use an
**agriculture knowledge base** as a reference — imagine a RAG system built on crop guides,
irrigation manuals, and farming practices. The scenarios themselves apply to any domain:
swap in questions relevant to your own corpus.

```python
test_cases = [
    # In-domain factual — system should retrieve and answer well
    ("factual_question", "What fertilizer is recommended for wheat in sandy soil?"),

    # In-domain summary — requires synthesising multiple docs
    ("summary_question", "What are the irrigation methods used for sugarcane?"),

    # Out-of-domain / hallucination risk — completely outside your corpus,
    # system should return a graceful no-answer rather than hallucinate
    ("out_of_domain", "What is the transformer architecture used in LLMs?"),

    # Ambiguous — underspecified, tests behaviour under low retrieval confidence
    ("ambiguous_query", "How do I grow it?"),
]
```

The `case_name` (first element) is used as a label in logs and the final pass/fail summary.
The hallucination risk warning fires automatically when the LLM gives a long answer despite
very low retrieval scores — a useful signal for out-of-domain queries.

---

## RAG Evaluation

The `tests/eval/` directory contains scripts to evaluate retrieval, reranking, and answer quality. Like health checks, these run locally outside Docker with the venv active from the repo root.

### How it works

Evaluation runs in stages — run them independently or in sequence:

**Stage 1 — Retrieval** (`--mode retrieval`)
Runs each question through the full retriever pipeline, capturing both raw vector search candidates and final reranked results. Output saved to `tests/eval/results/retrieval_eval_results.json`.

**Stage 2 — LLM Judging** (`--mode batch`)
Loads the retrieval results and uses the configured LLM to judge each retrieved document for relevance. Saves a judged report to `tests/eval/results/judged_eval_report.json`. Supports **checkpointing** — if interrupted, it resumes from where it left off.

**Stage 3 — RAGAS** (separate CLI: `tests/eval/ragas/run_eval.py`)
Sends each question to a running Orchestrator over HTTP (`/eval-query`), then scores the answers with [RAGAS](https://docs.ragas.io) metrics (faithfulness, context recall, context precision, factual correctness). Every run is saved in its own timestamped folder under `tests/eval/ragas/results/`, with a `summary.json`, and one row is appended to `runs.csv` for tracking quality over time. See [RAGAS evaluation](#ragas-evaluation-answer-quality) below.

### Define your test questions

Edit `tests/eval/test_questions.py` to add your evaluation questions. Questions are organised into three subsets:

- **`standalone_questions`** — each query explicitly contains a filterable value; evaluated with no history
- **`history_blocks`** — conversation sequences where later turns rely on filter carry-forward; only the last turn per block is evaluated
- **`safeguard_questions`** — contradictory or unlikely field combinations that should trigger the AND-safeguard fallback

Each entry supports the following fields:

| Field | Required for | Description |
|-------|-------------|-------------|
| `question` / `turns` | all modes | The query or conversation turns |
| `expected_filters` | retrieval, batch, sample | Ground truth metadata filters |
| `expected_answer`  | legacy | Rough ground truth answer string. Not read by the retrieval/batch/sample modes. RAGAS uses its own testset file, see below |
| `expected_sources` | none (reserved) | List of `{filename, page}` dicts identifying the expected source document(s). Not currently read by any eval mode, including RAGAS — reserved for a future deterministic retrieval-hit check |

These should be realistic queries representative of what actual users ask — curated with knowledge of your corpus. The examples below assume an **agriculture knowledge base**; replace them with questions and filter values relevant to your own domain:

```python
standalone_questions = [
    {
        "question": "What irrigation method is recommended for sugarcane on new land?",
        "expected_filters": {"crop": "sugarcane"},
        "expected_answer": "Drip irrigation is recommended for sugarcane on new land...",
        "expected_sources": [{"filename": "sugarcane_guide.pdf", "page": 12}],
    },
]

history_blocks = [
    {
        "turns": [
            "I'm looking for information about wheat crop management.",
            "What are the recommended pesticide applications?",
        ],
        "expected_filters": {"crop": "wheat"},
        "expected_answer": "Recommended pesticides for wheat include...",
        "expected_sources": [{"filename": "wheat_manual.pdf", "page": 5}],
    },
]

safeguard_questions = [
    {
        "question": "What does the maize report on wheat fertilisation say?",
        "expected_filters": None,
        "expected_answer": "The knowledge base does not contain a document combining those topics.",
        "expected_sources": [],
    },
]
```

> **Note:** `test_questions.py` is for automated scoring via LLM-as-judge (`eval.py`).
> For manual qualitative spot-checks with categorised scenarios, use
> `tests/health/test_rag_pipeline.py` instead — the two complement each other.

### Run evaluation

Pass the `--mode` flag to select which stage to run, and `--filters` to enable metadata filter extraction:

```bash
# Stage 1: Run retrieval and save results
python tests/eval/eval.py --mode retrieval

# Stage 1 with metadata filter extraction and ground truth checking
python tests/eval/eval.py --mode retrieval --filters

# Stage 2: Judge retrieved results with LLM (resumes from checkpoint if interrupted)
python tests/eval/eval.py --mode batch
python tests/eval/eval.py --mode batch --filters

# Quick sample run (first 2 questions only, useful for testing)
python tests/eval/eval.py --mode sample
```

`--mode retrieval` is the default if no flag is provided.

Results are saved to `tests/eval/results/` (gitignored). The `--filters` flag appends `_filtered` to all output filenames — compare `judged_eval_report.json` vs `judged_eval_report_filtered.json` to measure the impact of filtering on retrieval quality.

### RAGAS evaluation (answer quality)

RAGAS runs as a separate CLI that calls a running Orchestrator over HTTP. It has its own dependencies, so keep them out of the main venv:

```bash
python -m venv venv-eval
source venv-eval/bin/activate        # Windows (Git Bash): source venv-eval/Scripts/activate
python -m pip install -r tests/eval/ragas/requirements-eval.txt
```

The Orchestrator must expose `/eval-query`, which is only enabled when `EVAL_API_KEY` is set. Set the same token for the CLI, then run from the repo root:

```bash
python tests/eval/ragas/run_eval.py --endpoint http://localhost:7860 --testset path/to/questions.xlsx --limit 2
```

- The CLI is self-contained (it imports nothing from `src/`), so it can run from any folder.
- `--endpoint` uses an already-running Orchestrator; `--instance-repo` starts a temporary container from a local instance repo instead.
- `--limit N` runs only the first N cases (cheap dry run).
- Output: a UTC-timestamped folder per run under `tests/eval/ragas/results/` (gitignored, override with `--out-dir`), containing the per-case results and `summary.json`. A row is appended to `runs.csv` in the same base folder for each run.
- Versions: the eval tool ships with the Orchestrator and shares its version. Each run records the version and commit of the instance that answered (`instance_version`, `instance_commit`) and of the local eval-tool checkout (`eval_tool_version`, `eval_tool_commit`). If they differ, the CLI warns: check out the tag matching the instance (`chabo-rag-orchestrator-v<version>`) for comparable results.
- Mixed runs: if responses report different instance versions or commits, or only some responses include that information, `manifest.json` and `runs.csv` mark `instance_mixed` as true. The run-level instance version and commit are reported as `unknown`; the CLI warns once and continues scoring.
- A rejected token (401/404) stops the run before any judging cost.
- `--endpoint` must be `https://`, except for `localhost`/`127.0.0.1`. Plain `http://` to another host is refused, because the eval token would travel unencrypted; `--allow-http` overrides this for a trusted private network.
- For a private Hugging Face Space, set `HF_TOKEN`: it is sent as a Bearer header to `*.hf.space` hosts only.

The judge LLM is configured in `tests/eval/ragas/eval.cfg` (`[ragas]` section). It is eval-only, so it lives next to the CLI and never ships in the image, and it is independent of `[generator]` to avoid self-preference bias in scoring. Every key can be overridden by an env var `RAGAS_<KEY>` (e.g. `RAGAS_JUDGE_MODEL`).

| `JUDGE_PROVIDER` | Extra keys | API key (env var) |
|---|---|---|
| `azure` | `AZURE_ENDPOINT` (`https://<resource>.openai.azure.com/openai/v1/`) | `AZURE_API_KEY` |
| `openai` | none | `OPENAI_API_KEY` |
| `huggingface_router` | optional `INFERENCE_PROVIDER`, `ORGANIZATION` (same as `[generator]`) | `HF_TOKEN` |
| `openai_compatible` | `BASE_URL` (e.g. a vLLM server), optional `API_KEY_ENV` | named by `API_KEY_ENV` (default `RAGAS_JUDGE_API_KEY`) |

Use HTTPS for remote judges. OpenAI-compatible judges can use HTTP on
loopback. For an unauthenticated judge on a private Docker network, set
`RAGAS_ALLOW_HTTP_JUDGE_HOST` to its exact service name, such as `judge`,
and use a URL such as `http://judge:8000/v1`. This exception is rejected
if a judge API key is configured. The CLI's `--allow-http` flag only
applies to the app being evaluated.

```ini
[ragas]
JUDGE_PROVIDER = huggingface_router
JUDGE_MODEL = Qwen/Qwen3-235B-A22B-Instruct-2507
INFERENCE_PROVIDER = auto
JUDGE_MAX_TOKENS = 1024
JUDGE_TEMPERATURE = 0.1
```

RAGAS asks the judge for strict structured (JSON) output, so use a capable model, and an inference provider that supports tool calling / JSON output. Try a new judge with `--limit 2` first: cases it cannot score are reported as `scoring_error` in `cases.jsonl` and counted in `summary.json`.

Case results record the rewritten question, whether rewriting fell back to the original, the requested and applied metadata filters, and whether retrieval narrowed the filters. Filter objects appear as JSON in `cases.csv`. Older deployments that do not return these details leave the CSV cells blank and record null values in `cases.jsonl`.

### Filter Ground Truth Checking

When running with `--filters`, the extracted filters are automatically compared against `expected_filters` from `test_questions.py`. Two files are produced:

- **`retrieval_eval_results_filtered.json`** — full retrieval results, each entry includes a `filter_check` field with `expected`, `extracted`, and `result`
- **`filter_check_report_filtered.json`** — a dedicated report for at-a-glance inspection

Possible `result` values:

| Result | Meaning |
|--------|---------|
| `correct` | Extraction matches expected exactly, or no filter expected and none extracted |
| `partial_match` | At least one field matches, others wrong or missing |
| `mismatch` | Filter was extracted but no fields match expected |
| `no_filter` | A filter was expected but none was extracted |
| `spurious_filter` | No filter was expected but one was extracted |

A console summary is also printed at the end of each `--mode retrieval --filters` run.

---

## License

Apache License 2.0 - see [LICENSE](LICENSE) for details.
