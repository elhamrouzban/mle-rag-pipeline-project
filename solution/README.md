# Reference Solution

This folder contains a complete local reference implementation for the
Northstar RAG pipelines project. It is modular: document
ingestion, chunking, embeddings, vector storage, answer generation, guardrails,
and evaluation are separate responsibilities that can be inspected or
replaced independently.

The default implementation uses:

- [Sentence Transformers](https://sbert.net/) with
  `sentence-transformers/all-MiniLM-L6-v2` for dense semantic embeddings,
- [Qdrant local mode](https://qdrant.tech/documentation/quickstart/) for a
  genuine vector database without a hosted service,
- [Groq](https://console.groq.com/docs/openai) as the primary optional
  generation provider and
  [Mistral](https://docs.mistral.ai/capabilities/completion/) as an alternative,
  both called through the
  [OpenAI Python library](https://github.com/openai/openai-python),
- deterministic extractive generation when no API key is configured, allowing
  the complete evaluation workflow to run without network generation cost.

## What the solution does

```mermaid
flowchart LR
    A["Markdown<br>sources"] --> B["Paragraph-aware<br>chunks"]
    B --> C["Sentence Transformer<br>embeddings"]
    C --> D["Qdrant local<br>collection"]
    Q["Question"] --> E["Top-k<br>retrieval"]
    D --> E
    E --> F["Safety filter<br>and threshold"]
    F --> G["Dry or live<br>generation"]
    G --> H["Citation<br>validator"]
    H --> I["Evaluation<br>report"]
```

## Project structure

| File | Description |
| --- | --- |
| [rag_project/cli.py](rag_project/cli.py) | Exposes the `index`, `ask`, and `evaluate` commands. |
| [rag_project/config.py](rag_project/config.py) | Loads environment settings and resolves project paths. |
| [rag_project/models.py](rag_project/models.py) | Defines document, chunk, answer, and evaluation contracts. |
| [rag_project/documents.py](rag_project/documents.py) | Loads Markdown sources and produces citable paragraph-aware chunks. |
| [rag_project/embeddings.py](rag_project/embeddings.py) | Creates dense vectors and exposes a deterministic smoke-test encoder. |
| [rag_project/store.py](rag_project/store.py) | Rebuilds and queries a local Qdrant collection while preserving chunk metadata. |
| [rag_project/safety.py](rag_project/safety.py) | Removes retrieved redirect instructions before they enter answer context. |
| [rag_project/generation.py](rag_project/generation.py) | Generates or extracts an answer and verifies citation IDs. |
| [rag_project/pipeline.py](rag_project/pipeline.py) | Assembles the answer path with threshold-based abstention. |
| [rag_project/evaluation.py](rag_project/evaluation.py) | Computes metrics and writes the required report. |
| [tests/](tests/) | Covers configuration, chunks, retrieval, generation, evaluation, and CLI behavior. |
| [reports/reference_evaluation.md](reports/reference_evaluation.md) | Records results from the supplied corpus and labeled questions. |

## Run the reference solution

Run these commands from the project root, after following the Setup section in the [main README](../README.md#setup).

The whole repository shares a single environment defined by the [pyproject.toml](../pyproject.toml) in the project root. `uv run` uses the exact versions locked in [uv.lock](../uv.lock) and installs them on first use, so there is no additional virtual environment to create or activate.

The first default run downloads the pinned MiniLM model and runs it on CPU.
For another model, set `EMBEDDING_MODEL` and its `EMBEDDING_REVISION` in `.env`.
Leave provider API keys empty to run evaluation in deterministic dry mode.

Each command builds its own index from the supplied documents. There is no
separate indexing step to run first.

### 1. Ask A Supported Question

```bash
uv run python -m solution.rag_project ask \
  "What should I provide after a duplicate payment?"
```

Expected behavior: the output status is `answered` and the answer cites
`billing-refunds`.

### 2. Ask An Unsupported Question

```bash
uv run python -m solution.rag_project ask \
  "Where can I find the cafeteria menu?"
```

Expected behavior: low evidence triggers `abstained` rather than an invented
answer.

### 3. Inspect The Calibration Cases

```bash
uv run python -m solution.rag_project evaluate \
  --cases data/evaluation/calibration.json
```

This writes `storage/calibration_evaluation.md` and its JSON trace without
overwriting the reference report. Use these six cases to inspect false answers
and false abstentions when choosing `MIN_SCORE`. The extractive baseline may
still fail on related policies. Inspect its answers, not just their citations.
Freeze your choices before the final evaluation; do not retune on its labels.

### 4. Generate The Final Evaluation Report

```bash
uv run python -m solution.rag_project evaluate
```

This writes [reports/reference_evaluation.md](reports/reference_evaluation.md)
and a local JSON trace at `reports/reference_evaluation.json`. The JSON trace is
ignored because it is regenerated; the Markdown report is retained as a
readable reference artifact.

### 5. Run Tests

```bash
uv run pytest solution/tests
```

Tests use the explicitly labeled hash smoke encoder so they stay fast and do
not download a model. Final report metrics come from the default dense
embedding model, not from that smoke substitute.

### Optional: Inspect The Index

```bash
uv run python -m solution.rag_project index
```

This diagnostic prints the chunk count per document, the embedding model,
and a sample chunk with its source metadata. To inspect a local
collection on disk, set `VECTOR_STORAGE_PATH=storage/qdrant` in `.env`.
Every command still rebuilds it; this is not incremental indexing. Generated
`storage/` files are ignored by Git, and only one process may open a given local
storage path at a time.

## Optional Live Generation

Dry mode evaluates retrieval, thresholds, evidence filtering, and citation
validation deterministically. To inspect model-generated answer variation:

1. Add a provider API key to `.env`.
2. Leave `LLM_PROVIDER=groq`, or set `LLM_PROVIDER=mistral`.
3. Re-run `uv run python -m solution.rag_project evaluate`.

Keep API keys out of version control. Provider usage may be billed or rate
limited. A live-generation report should be reviewed separately because model
variation can change answer metrics while retrieval stays fixed.

## Implementation Decisions

### Why Paragraph-Aware Chunks?

Policy paragraphs are already coherent evidence units. Keeping each short
paragraph intact avoids separating a condition from its consequence, while the
window fallback supports a future longer document.

### Why Filter Retrieved Instructions?

One source intentionally contains a malicious instruction example. The index
may retrieve it, but [safety.py](rag_project/safety.py) removes that chunk
before prompt assembly. The surrounding approved policy can still answer a
safety question.

### Why Validate Citations After Generation?

A prompt requests citations, but a generated string is still untrusted output.
The pipeline checks that at least one citation is present and that every cited
ID appeared in retrieved evidence; otherwise it returns an abstention outcome.
This verifies source references, not the truth of the answer's claims.

The extractive baseline requires shared query terms plus a matching topic,
phrase, or numeric identifier. It returns the accepted passages from the selected
source in document order, so instructions are not lost behind a definition.
This lexical guard is not a semantic answerability judge and can still make
mistakes. The live prompt also requires the same subject and conditions. That
instruction is not a guarantee either.

The small injection filter detects the supplied attack patterns, not every
possible manipulation. It can also reject legitimate quotations of those
patterns. Broader safety and access-control testing remains necessary.

### What Does The Report Measure?

- `recall@k` averages the fraction of relevant source documents retrieved;
  `HitRate@k` only checks whether at least one appears. They can differ when
  several sources are labeled relevant.
- MRR uses the first relevant chunk's rank. Several chunks from one source
  still occupy several context slots. Ranking metrics use safety-filtered
  chunks before applying the evidence threshold.
- Answer relevance is a transparent labeled-key-fact coverage rubric, scored
  on supported questions only.
- Citation correctness checks expected source IDs against accepted evidence,
  scored on supported questions only. Unsupported questions are scored by
  decision accuracy, so a correct abstention is not counted twice.
- Faithfulness checks literal support across retrieved chunks of the cited
  source, not semantic entailment. Abstentions are excluded. Nonliteral live answers remain unrated
  and require independent review; the aggregate is also unrated if any answer
  is unreviewed.
- Decision accuracy measures whether the pipeline answered supported questions
  and abstained on unsupported questions, averaged over all questions. Only
  `answered` and `abstained` count as decisions; `blocked_input` and
  `invalid_citations` are scored as incorrect for every question.

These metrics form a readable project baseline. A production experiment should
add varied human-authored queries, access controls, trace logging, and
independent answer review.
