"""Generate question-answer pairs from a ChaBo library with the RAGAS test set generator.

Run from the ChaBo repo root, with HF_TOKEN set:
    .\\venv-eval\\Scripts\\python.exe generate_qa_ragas.py

Needs the packages in tests/eval/ragas/requirements-eval.txt, plus rapidfuzz.
"""

import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage statistics to RAGAS

import numpy as np
import pandas as pd
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from ragas.cache import DiskCacheBackend
from ragas.llms import llm_factory
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.persona import Persona
from ragas.testset.transforms import Parallel, apply_transforms
from ragas.testset.transforms.extractors.llm_based import NERExtractor, ThemesExtractor
from ragas.testset.transforms.relationship_builders import CosineSimilarityBuilder, OverlapScoreBuilder

# --- Settings ---
CHUNKS_FILE = "hf://datasets/your-org-name/your-dataset/your-file.parquet"
NUM_DOCUMENTS = 3    # a random document plus the ones most similar to it; None = whole library
MAX_CHUNKS = 300     # limit for all selected documents together (not used for the whole library)
NUM_QUESTIONS = 12
RANDOM_SEED = 42     # change it to get other documents
PERSONAS = [
    Persona(
        name="Project adviser",
        role_description="Plans and supports energy access projects in partner countries.",
    )
]
GUIDANCE = (
    "Ask one question only, in one short sentence. "
    "Ask about the content, never about the document itself, such as its title, publisher "
    "or list of abbreviations. "
    "Do not reveal any part of the answer in the question."
)

# --- Model ---
BASE_URL = "https://router.huggingface.co/v1"
MODEL = "Qwen/Qwen3.8-27B:deepinfra"
ORGANIZATION = "your-org-name"

OUTPUT_DIR = Path("tests/eval/ragas/results/synthetic")  # ignored by git

# requests sent to the inference provider, by HTTP status (200 = successful)
calls = Counter()  
async def count_call(response):
    calls[response.status_code] += 1

def load_chunks():
    df = pd.read_parquet(CHUNKS_FILE, columns=["payload", "vector"])
    return pd.DataFrame({
        "filename": [p["metadata"]["filename"] for p in df["payload"]],
        "page": [p["metadata"].get("page") for p in df["payload"]],
        "text": [p["text"] for p in df["payload"]],
        "vector": df["vector"],
    })


def select_documents(chunks):
    """Pick a random document and the ones most similar to it, up to MAX_CHUNKS chunks."""
    sizes = chunks["filename"].value_counts()
    sizes = sizes[sizes <= MAX_CHUNKS].sort_index()
    if sizes.empty:
        raise ValueError(f"Every document has more than {MAX_CHUNKS} chunks. Increase MAX_CHUNKS.")

    # One vector per document: the average of its chunk vectors, scaled to length 1
    vectors = {}
    for name, group in chunks[chunks["filename"].isin(sizes.index)].groupby("filename"):
        mean = np.mean(np.stack(group["vector"].tolist()), axis=0)
        vectors[name] = mean / np.linalg.norm(mean)

    start = sizes.index[np.random.default_rng(RANDOM_SEED).integers(len(sizes))]
    selected, num_chunks = [], 0
    # The start document is most similar to itself, so it always comes first
    for name in sorted(vectors, key=lambda n: vectors[start] @ vectors[n], reverse=True):
        if len(selected) < NUM_DOCUMENTS and num_chunks + sizes[name] <= MAX_CHUNKS:
            selected.append(name)
            num_chunks += sizes[name]
    return selected


def build_graph(chunks, llm):
    """RAGAS knowledge graph: describe each chunk, then link the related ones."""
    graph = KnowledgeGraph(nodes=[
        Node(type=NodeType.CHUNK, properties={"page_content": c.text, "embedding": list(c.vector)})
        for c in chunks.itertuples()
    ])
    apply_transforms(graph, [
        Parallel(NERExtractor(llm=llm), ThemesExtractor(llm=llm)),
        Parallel(
            # Uses the library's own vectors. RAGAS looks for the links under this name.
            CosineSimilarityBuilder(
                property_name="embedding", new_property_name="summary_similarity", threshold=0.7
            ),
            OverlapScoreBuilder(threshold=0.01),
        ),
    ])
    return graph


def to_table(testset, chunks):
    """One row per question, in the format that run_eval.py reads."""
    source_by_text = {c.text: (c.filename, c.page) for c in chunks.itertuples()}
    rows = []
    for number, sample in enumerate(testset.samples, start=1):
        qa = sample.eval_sample
        # RAGAS puts "<1-hop>", "<2-hop>", ... in front of the texts of combined questions
        texts = [re.sub(r"^<\d+-hop>\n\n", "", text) for text in qa.reference_contexts]
        sources = [source_by_text[text] for text in texts]
        question_type = sample.synthesizer_name.replace("_query_synthesizer", "")
        rows.append({
            "#": number,
            "Question": qa.user_input,
            "Expected answer": qa.reference,
            "Should be answered": "Yes",
            "Source document": "; ".join(dict.fromkeys(name for name, _ in sources)),
            "Notes": f"{question_type} | " + "; ".join(f"{name} p. {page}" for name, page in sources),
        })
    return pd.DataFrame(rows)


def main():
    chunks = load_chunks()
    print(f"Library: {chunks['filename'].nunique()} documents, {len(chunks)} chunks")
    if NUM_DOCUMENTS is not None:
        chunks = chunks[chunks["filename"].isin(select_documents(chunks))]
        print("Selected documents:")
        for name, size in chunks["filename"].value_counts().items():
            print(f"  {size:>4} chunks  {name}")
    # RAGAS starts with the first chunks, so mix them to cover all documents
    chunks = chunks.drop_duplicates("text").sample(frac=1, random_state=RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    llm = llm_factory(
        MODEL,
        client=AsyncOpenAI(
            base_url=BASE_URL,
            api_key=os.environ["HF_TOKEN"],
            default_headers={"X-HF-Bill-To": ORGANIZATION},
            max_retries=6,
            http_client=DefaultAsyncHttpxClient(event_hooks={"response": [count_call]}),
        ),
        # Remembers finished model calls: after an error, a new run continues where it stopped
        cache=DiskCacheBackend(str(OUTPUT_DIR / "cache")),
        temperature=0.3,
        max_tokens=1024,
        extra_body={"reasoning_effort": "none"},
    )

    graph = build_graph(chunks, llm)
    print("Links:", pd.Series([link.type for link in graph.relationships]).value_counts().to_dict())

    generator = TestsetGenerator(
        llm=llm,
        embedding_model=None,  # not needed: the library already has vectors
        knowledge_graph=graph,
        persona_list=PERSONAS,
        llm_context=GUIDANCE,
    )
    table = to_table(generator.generate(testset_size=NUM_QUESTIONS), chunks)

    path = OUTPUT_DIR / f"qa_{datetime.now():%Y-%m-%d_%H%M%S}.xlsx"
    table.to_excel(path, sheet_name="Questions", index=False)
    across = table["Source document"].str.contains("; ").sum()
    print(f"\n{len(table)} questions, {across} of them across documents. Saved to {path}")
    print(f"Calls to the inference provider: {calls.total()}, of which {calls[200]} successful")

if __name__ == "__main__":
    main()