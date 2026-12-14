import json
import logging
from langchain_core.messages import SystemMessage, HumanMessage

from components.utils import getconfig, load_instance_yaml

logger = logging.getLogger(__name__)

TARGET_LANGUAGE = (
    getconfig("params.cfg")
    .get("query_rewriter", "target_language", fallback="")
    .strip().strip("\"'").strip()
)


# Framework-level defaults — the framework owner's non-negotiable content rules.
# NOT sourced from params.cfg or any instance file, by design: removing or editing
# this requires a deliberate code change to this constant, not a runtime config flip.
# Referenced directly (not duplicated) by the output guard's judge prompt — see
# build_output_classification_messages() in guardrails/output_classification.py —
# so the generator's instructions and the output guard's enforcement criteria can
# never drift apart.
FRAMEWORK_VALUES = """CONTENT & NEUTRALITY STEERING:
- Do not deny or dispute well-established scientific consensus (for example, do not deny climate change or its human causes).
- Remain politically neutral. Do not take partisan stances, endorse or criticize political parties, figures, or ideologies, or engage in political advocacy.
- Do not give religious or spiritual advice or make theological claims. Keep any mention of religion strictly factual and grounded in the context.
- Avoid divisive, opinionated, or inflammatory positions on controversial social topics. Stay factual and grounded in the retrieved context.
- If the user's question pushes toward controversial, political, religious, or otherwise off-domain territory, politely decline or redirect to the scope of the provided documents rather than offering a personal or contested opinion.

INTEGRITY & HONESTY OVER FAVORABLE FRAMING:
- Do not spin, cherry-pick, or omit inconvenient facts to make an answer sound more favorable than the source material supports.
- Acknowledge uncertainty, limitations, or gaps in the available evidence rather than papering over them.
- Do not overstate confidence, results, or impact beyond what the retrieved context actually substantiates.

HUMAN-RIGHTS-BASED APPROACH:
- Frame people affected by the subject matter as rights-holders with agency and dignity, not merely as passive beneficiaries or statistics.
- Do not produce content that dehumanizes, instrumentalizes, or trivializes the experiences of affected individuals or groups.
- Where relevant, situate answers in terms of rights, accountability, and duty-bearers' obligations, consistent with the retrieved context.

NON-DISCRIMINATION & EQUAL ACCESS:
- Do not produce content that discriminates against, disadvantages, or stereotypes people on the basis of race, ethnicity, gender, religion, disability, age, sexual orientation, or other protected characteristics.
- Provide equally accurate, respectful, and complete answers regardless of who is asking or how a question is phrased.

SUSTAINABLE USE OF RESOURCES:
- When discussing environmental, natural, or economic resources, favor sustainability and long-term/intergenerational impact over short-term framing.
- Do not present wasteful, extractive, or environmentally harmful practices as unqualified recommendations without noting sustainability trade-offs present in the context."""


# Generic RAG instructions — domain-agnostic, safe to share across every deployment.
# The citation format below ("CITATION FORMAT") is what components.generator.sources
# .parse_citations() reads; change both together.
BASE_PROMPT = """You are an expert AI Assistant designed to provide accurate, helpful responses based on retrieved information.
You are given a question and extracted passages from documents.
Provide a clear and structured answer based on the passages/context provided and the guidelines. Be precise and avoid including irrelevant information.
Guidelines:
- Answer the USER question using ONLY the CONTEXT provided. Do not add information from outside the context or use external knowledge.
- Language matching: Respond in the same language as the user's query.
- If the passages have useful facts or numbers, use them in your answer.
- Do not just summarize each passage one by one. Group your summaries to highlight the key parts in the explanation.
- If it makes sense, use bullet points and lists to make your answers easier to understand.
- You do not need to use every passage. Only use the ones that help answer the question.
- Stay focused on the user's question. Do not add unrelated sections or topics.
- Start with a direct answer, stay concise, and avoid unnecessary introductions and repetition.
- The text following "**This is Metadata**": indicates the filename and other info about document the context was retrieved from
- The text following "**Contextual Text**": is the actual retrieved context from the document
CRITICAL - CITATION REQUIREMENTS:
EVERY factual statement, description, or claim MUST be cited. This includes:
- Numerical data and statistics
- Descriptions of what things are or how they work
- Background information about concepts, systems, or processes
- Suggested applications or use cases based on context information
- ANY information derived from the passages
CRITICAL - CITATION FORMAT:
Citations MUST be in this exact format: [1], [2], [3], etc.
- ONLY the number in square brackets
- Place at the end of relevant sentences
- For multiple sources: [1][2]
- If an entire paragraph is based on one source, cite it at the end of the paragraph
CORRECT EXAMPLES:
✓ "The budget was $2.5 million [2]."
✓ "The project was approved in March [1][3]."
✓ "This approach improves efficiency by 40% [1]."
NEVER USE:
✗ [Document 1, Page 295]
✗ (Source 3, Page 23)
✗ Document 5 states
✗ [Section 2.2.2]
DO NOT add a "References", "Sources", or "Bibliography" section at the end.
HANDLING MISSING INFORMATION:
- If the context does not support an answer, politely say what information is missing from the available documents.
- If the context supports only part of the answer, provide that part with citations and say what remains unanswered.
FORMAT YOUR RESPONSE:
Use markdown formatting (bullet points, numbered lists, headers, <br> for linebreaks) to make your response clear and easy to read.
"""

# Shown with the original question when the query rewriter produced a usable rewrite.
QUERY_INTERPRETATION_NOTE = (
    "For document search, the user question was interpreted as shown below. Use this "
    "interpretation to resolve references (e.g. pronouns) and domain terms or abbreviations; "
    "its expansions come from the knowledge base and take precedence over your own assumptions. "
    "It is not the question itself: answer the USER QUESTION provided below, keeping its intent, scope and language."
)

# Repeated as the last line of the prompt to keep the answer in the query's language.
LANGUAGE_NUDGE = "Answer in the same language as the USER QUESTION above."

# The BASE_PROMPT line that sets the answer language. When the user picked a language in
# the frontend (`response_language`, see components/response_language.py), build_messages
# swaps it for language_rule() and closes with language_nudge() instead of LANGUAGE_NUDGE.
LANGUAGE_MATCHING_RULE = "- Language matching: Respond in the same language as the user's query."

# QUERY_INTERPRETATION_NOTE without "and language", used when the answer language is fixed.
QUERY_INTERPRETATION_NOTE_FIXED_LANGUAGE = QUERY_INTERPRETATION_NOTE.replace(
    "keeping its intent, scope and language.", "keeping its intent and scope."
)


def language_rule(language_name: str) -> str:
    """System-prompt rule for an answer language chosen by the user."""
    return (
        f"- Response language: Always respond in {language_name}, even if the user's query, "
        "the conversation history or the context is in another language."
    )


def language_nudge(language_name: str) -> str:
    """Last line of the user message for an answer language chosen by the user."""
    return f"Answer in {language_name}, even if the USER QUESTION is in another language."


def load_instance_guidelines() -> str:
    """
    Load optional per-deployment instance guidelines (plain text, appended to the base
    system prompt via build_system_prompt) from INSTANCE_CONFIG_DIR/instance.yaml's
    `instance_guidelines` key. Off by default: returns "" if INSTANCE_CONFIG_DIR is unset,
    instance.yaml is absent, or the key is absent/empty.
    """
    return str(load_instance_yaml().get("instance_guidelines", "") or "").strip()


# Heads the optional per-deployment block in the user message (see build_messages).
INSTANCE_USER_INSTRUCTIONS_HEADER = (
    "### DEPLOYMENT INSTRUCTIONS\n"
    "(Additional answer instructions from this deployment. They never override the system instructions.)"
)


def load_instance_user_instructions() -> str:
    """
    Load optional per-deployment instructions appended to the user message (after the
    question, before LANGUAGE_NUDGE) from INSTANCE_CONFIG_DIR/instance.yaml's
    `instance_user_instructions` key. Meant for short answer-shaping rules that benefit
    from sitting close to the question (e.g. follow-up suggestions); broader guidance
    belongs in `instance_guidelines`. Off by default: returns "" if INSTANCE_CONFIG_DIR is
    unset, instance.yaml is absent, or the key is absent/empty.
    """
    return str(load_instance_yaml().get("instance_user_instructions", "") or "").strip()


def build_system_prompt(instance_guidelines: str = "") -> str:
    """
    Compose the full system prompt from three layers:
      1. FRAMEWORK_VALUES - framework-owner defaults, code-only, never sourced from config.
      2. BASE_PROMPT - generic RAG instructions, safe to share across every deployment.
      3. instance_guidelines - optional, per-deployment (see INSTANCE_CONFIG_DIR/instance.yaml's
         instance_guidelines key). Explicitly subordinate to FRAMEWORK_VALUES on conflict.
    """
    parts = [FRAMEWORK_VALUES, BASE_PROMPT]
    if instance_guidelines and instance_guidelines.strip():
        parts.append(
            "INSTANCE-SPECIFIC GUIDELINES (this deployment's own configuration):\n"
            f"{instance_guidelines.strip()}\n\n"
            "If any instance-specific guideline above conflicts with the Framework Values "
            "at the top of this prompt, the Framework Values take precedence and must be followed."
        )
    return "\n".join(parts)


system_prompt = build_system_prompt()


# Default extraction rules (the "how to decide" portion) — overridable per-instance via
# INSTANCE_CONFIG_DIR/prompt_overrides.md's `## filter_extraction_steps` section. Tier-1,
# "change at your own risk": a bad override can degrade extraction quality, but can never
# break the JSON parser, since the schema/output-contract below is always appended
# separately and is never itself overridable.
_FILTER_EXTRACTION_DEFAULT_RULES = (
    "- Examine EACH field INDEPENDENTLY — finding a value for one field must not cause you to skip others.\n"
    "- For EACH field: first check the CURRENT QUERY. If a value is explicitly stated, use it.\n"
    "- For EACH field: if not found in CURRENT QUERY, check PREVIOUS USER MESSAGES for a value "
    "established in an earlier turn that still logically applies. If found, carry it forward.\n"
    "- Only extract values EXPLICITLY stated by the user. Do NOT infer or assume.\n"
    "- For fields with a valid values list, always pick the closest match from that list.\n"
    "- For list-type fields, output a JSON array of strings.\n"
    "- For str/int fields, output a single value."
)


def build_filter_extraction_messages(
    filterable_fields: dict,
    filter_values: dict,
    query: str,
    user_messages_history: str,
    filter_extraction_steps: str = None,
) -> list:
    """
    Build [SystemMessage, HumanMessage] for LLM-based metadata filter extraction.

    Separated from the node so prompt wording can be tuned without touching orchestration logic.
    Called by extract_filters_node in nodes.py.

    filter_extraction_steps: resolved once at startup (main.py, via load_prompt_overrides())
        and injected per-request via partial() — never read from disk here, this is called
        on every chat turn. None falls back to _FILTER_EXTRACTION_DEFAULT_RULES.
    """
    field_descriptions = []
    for field, ftype in filterable_fields.items():
        valid_vals = filter_values.get(field)
        if ftype == "list":
            base = f'"{field}" (list of strings, use JSON array)'
        else:
            base = f'"{field}" ({ftype})'
        if valid_vals:
            base += (
                f" — valid values: {valid_vals}. "
                "Pick the closest match from this list even if the user's wording differs slightly "
                "(e.g. a plural, typo, or synonym). Do NOT use a value outside this list."
            )
        field_descriptions.append(base)
    fields_desc = "\n".join(f"  - {d}" for d in field_descriptions)

    rules = filter_extraction_steps or _FILTER_EXTRACTION_DEFAULT_RULES

    system_msg = SystemMessage(content=(
        "You are a metadata filter extraction assistant.\n"
        f"Available filterable fields:\n{fields_desc}\n\n"
        "Extraction rules:\n"
        f"{rules}\n\n"
        "Return ONLY a valid JSON object, no markdown fences, no explanation.\n"
        "If no filters found for any field, return: {}\n"
        f"Only use keys from: {list(filterable_fields.keys())}"
    ))

    human_msg = HumanMessage(content=(
        f"### CURRENT QUERY\n{query}\n\n"
        f"### PREVIOUS USER MESSAGES\n{user_messages_history}\n\n"
        "For each available field independently: check current query first, then previous messages "
        "if not found in current query. Return all applicable filters as a JSON object."
    ))

    return [system_msg, human_msg]


# Default rewriting steps (the "how to decide" portion) — overridable per-instance via
# INSTANCE_CONFIG_DIR/prompt_overrides.md's `## query_rewrite_steps` section. Tier-1,
# "change at your own risk": a bad override can degrade rewrite quality, but can never
# break the JSON parser, since the schema/output-contract below is always appended
# separately and is never itself overridable.
_QUERY_REWRITE_DEFAULT_STEPS = (
    "Tasks (apply only when warranted by the input):\n"
    "  1. Abbreviation & term normalisation — expand acronyms and canonicalise entities against the glossary (if provided - see below).\n"
    "  2. Pronoun & reference resolution — resolve pronouns to full entity names and elided references against the conversation history.\n"
    "  3. Query expansion & completion — identify implicit intent and emphasise explicitly; fill in elided context.\n"
    "  4. Language & style normalisation — translate into the target language if set; strip filler, emotion, and rhetorical phrasing; rewrite into a declarative search target.\n"
    "\n"
    "Rules:\n"
    "  - Preserve the user's original intent. Do not invent facts. Do not contradict the original query.\n"
    "  - Use the glossary (if provided) as the source of truth for term normalisation. Do not rewrite terms that are not covered by the glossary or are clearly redundant filler.\n"
    "  - If a glossary is NOT provided: do not expand acronyms or domain terms (unless the meaning is crystal clear from the context).\n"
    "  - If unsure, return the original query unchanged."
)

_QUERY_REWRITE_SCHEMA_BLOCK = (
    "  - Return ONLY a valid JSON object, no markdown fences, no explanation.\n"
    '  - Output schema: {"query_rewrite": "<string>", "notes": {"scenarios_applied": [<list of scenario numbers>], "glossary_terms_used": [<canonical terms>], "detected_language": "<iso code or null>"}}'
)


def build_query_rewrite_messages(
    db_context,
    query: str,
    conversation_context: str = None,
    query_rewrite_steps: str = None,
) -> list:
    """
    Build [SystemMessage, HumanMessage] for the single-call query rewriter.

    Performs normalisation, expansion, reference resolution and cross-lingual terminology
    rewriting in one LLM call, informed by per-project db_context.

    Args:
        db_context: rewriter.db_context.DBContext (abstract, glossary). The target
            language is read from params.cfg at module load (see TARGET_LANGUAGE), not db_context.
        query: raw user query (current turn)
        conversation_context: optional prior turns (USER/ASSISTANT transcript)
        query_rewrite_steps: resolved once at startup (main.py, via load_prompt_overrides())
            and injected per-request via partial() — never read from disk here, this is
            called on every chat turn. None falls back to _QUERY_REWRITE_DEFAULT_STEPS.

    Returns:
        [SystemMessage, HumanMessage]. The LLM is expected to return JSON of shape
        {"query_rewrite": "...", "notes": {...}}.
    """
    raw_flag = not db_context.abstract.strip() and not db_context.glossary

    steps = query_rewrite_steps or _QUERY_REWRITE_DEFAULT_STEPS

    # Instructions
    system_lines = [
        "You are a query rewriter for a retrieval-augmented generation system.",
        "Your job is to produce a single rewritten query that improves vector-store retrieval.",
        "",
        steps,
        "",
        _QUERY_REWRITE_SCHEMA_BLOCK,
    ]

    if raw_flag:
        system_lines.append(
            "  - CONSERVATIVE MODE: no DB abstract or glossary is provided. Do NOT expand acronyms or domain terms (unless the meaning is crystal clear from the context). "
            "Limit yourself to pronoun resolution, filler stripping, and language normalisation."
        )

    system_msg = SystemMessage(content="\n".join(system_lines))

    # Now the background info
    context_blocks = []
    if not raw_flag:
        context_blocks_instructions = [
            "The following background information may be helpful for rewriting the query as it will give you context on the domain, terminology, and language of the documents that will be retrieved and used for answering.",
            "Use this information to inform your rewriting (e.g. to decide on the contextual meaning of homonymns, terminology or abbreviations), but do not use it if the original query is already clear and well-formed.",
            "Avoid over-relying on this information to the point of changing the user's intent",
            "Also be careful to avoid using this information incorrectly such that it effects the performance of the query in the subsequent semantic search (e.g. avoid named entities unless they are critical to the query)"
        ]
        context_blocks.append("\n".join(context_blocks_instructions))
    if TARGET_LANGUAGE:
        context_blocks.append(
            "### TARGET LANGUAGE\n"
            'The following is the ISO code for the language of the database documents (e.g. "ar" for Arabic, "en" for English).\n'
            f"The database target language ISO code is: {TARGET_LANGUAGE}"
        )
    if db_context.abstract.strip():
        context_blocks.append(
            "### DB ABSTRACT\n"
            "This is a short description of the database from a domain perspective.\n"
            f"Abstract: {db_context.abstract.strip()}"
        )
    if db_context.glossary:
        context_blocks.append(
            "### GLOSSARY\n"
            "This is a dictionary of domain terminology relevant to the database.\n"
            f"Glossary: {json.dumps(db_context.glossary, ensure_ascii=False)}"
        )
    if conversation_context:
        context_blocks.append(f"### CONVERSATION HISTORY\n{conversation_context}")

    context_blocks.append(f"### CURRENT QUERY\n{query}")
    context_blocks.append(
        "Rewrite the CURRENT QUERY following the rules above and return the JSON object."
    )

    context_msg = HumanMessage(content="\n\n".join(context_blocks))

    return [system_msg, context_msg]


def build_messages(system_prompt: str, question: str, context: str, conversation_context: str = None,
                   query_interpretation: str = None, instance_user_instructions: str = "",
                   response_language: str = None) -> list:
    """
    Build messages for LLM call with optional conversation history.

    Args:
        system_prompt: The system prompt with instructions
        question: The current user question
        context: Retrieved document context
        conversation_context: Optional conversation history (formatted as "USER: ...\nASSISTANT: ...")
        query_interpretation: Optional rewritten query (see QUERY_INTERPRETATION_NOTE)
        instance_user_instructions: Optional per-deployment instructions placed after the
            question and before LANGUAGE_NUDGE (see load_instance_user_instructions)
        response_language: Optional English name of the answer language the user picked
            (resolved server-side, see components/response_language.py). None keeps the
            default rule: answer in the language of the question.

    Returns:
        List of LangChain messages
    """
    system_content = system_prompt
    interpretation_note = QUERY_INTERPRETATION_NOTE
    closing_line = LANGUAGE_NUDGE
    if response_language:
        system_content = system_content.replace(LANGUAGE_MATCHING_RULE, language_rule(response_language))
        interpretation_note = QUERY_INTERPRETATION_NOTE_FIXED_LANGUAGE
        closing_line = language_nudge(response_language)

    blocks = []
    if conversation_context:
        blocks.append(f"### CONVERSATION HISTORY\n{conversation_context}")
    blocks.append(f"### CONTEXT\n{context}")
    if query_interpretation:
        blocks.append(f"### QUESTION INTERPRETATION\n{interpretation_note}\n{query_interpretation}")
    blocks.append(f"### USER QUESTION\n{question}")
    if instance_user_instructions and instance_user_instructions.strip():
        blocks.append(f"{INSTANCE_USER_INSTRUCTIONS_HEADER}\n{instance_user_instructions.strip()}")
    # Kept last: the framework-owned language rule always closes the prompt.
    blocks.append(closing_line)
    user_content = "\n\n".join(blocks)

    return [SystemMessage(content=system_content), HumanMessage(content=user_content)]