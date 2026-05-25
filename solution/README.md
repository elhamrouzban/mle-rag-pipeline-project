# Reference Solution

This folder contains a complete local reference implementation for the
Northstar RAG pipelines project. It is deliberately modular: document
ingestion, chunking, embeddings, vector storage, answer generation, guardrails,
and evaluation are separate responsibilities that can be inspected or
replaced independently.

The default implementation uses:

- [Sentence Transformers](https://sbert.net/) with
  `sentence-transformers/all-MiniLM-L6-v2` for dense semantic embeddings;
- [Qdrant local mode](https://qdrant.tech/documentation/quickstart/) for a
  genuine vector database without a hosted service;
- [Groq](https://console.groq.com/docs/openai) as the primary optional
  generation provider and
  [Mistral](https://docs.mistral.ai/capabilities/completion/) as an alternative,
  both called through the
  [OpenAI Python library](https://github.com/openai/openai-python);
- deterministic extractive generation when no API key is configured, allowing
  the complete evaluation workflow to run without network generation cost.

## Read The Solution In This Order

1. [documents.py](rag_project/documents.py) loads Markdown sources and
   produces citable paragraph-aware chunks.
2. [embeddings.py](rag_project/embeddings.py) creates dense vectors for the
   default pipeline and exposes a fast deterministic smoke-test encoder.
3. [store.py](rag_project/store.py) rebuilds and queries a local Qdrant
   collection while preserving chunk metadata.
4. [safety.py](rag_project/safety.py) removes retrieved redirect
   instructions before they enter answer context.
5. [generation.py](rag_project/generation.py) generates or extracts an
   answer and verifies citation IDs.
6. [pipeline.py](rag_project/pipeline.py) assembles the user-facing answer
   path with threshold-based abstention.
7. [evaluation.py](rag_project/evaluation.py) computes metrics and writes
   the report required by the assignment.

```mermaid
flowchart LR
    A["Markdown sources"] --> B["Paragraph-aware chunks"]
    B --> C["Sentence Transformer embeddings"]
    C --> D["Qdrant local collection"]
    Q["Question"] --> E["Top-k retrieval"]
    D --> E
    E --> F["Safety filter and threshold"]
    F --> G["Dry or live generation"]
    G --> H["Citation validator"]
    H --> I["Evaluation report"]
```

## Folder Layout

```text
solution/
|-- reports/
|   `-- reference_evaluation.md
|-- rag_project/
|   |-- cli.py
|   |-- config.py
|   |-- documents.py
|   |-- embeddings.py
|   |-- evaluation.py
|   |-- generation.py
|   |-- models.py
|   |-- pipeline.py
|   |-- safety.py
|   `-- store.py
|-- tests/
`-- README.md
```

The input documents, environment variables, and dependencies remain at the
project root, so there is one setup path and the reference solution is
evaluated on the exact artifacts provided to participants.

## Create The Environment

Run these commands from the repository root so the shared input data and the
reference implementation are available through one consistent project path.

### macOS

```bash
pyenv local 3.11.3
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

### Windows PowerShell

```powershell
pyenv local 3.11.3
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### Windows Git Bash

```bash
pyenv local 3.11.3
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

The first default run downloads the configured Sentence Transformers model.
Leave provider API keys empty to run evaluation in deterministic dry mode.

## Run The Reference Pipeline

All commands below run from the repository root with the virtual environment
active. The `solution.rag_project` module keeps the reference code separate
from the participant-facing project area.

### 1. Build The Index

```bash
python -m solution.rag_project index
```

This loads the source documents, chunks them, embeds each chunk, and creates a
Qdrant local collection in memory for the command.

To inspect a persistent local collection across commands, set
`VECTOR_STORAGE_PATH=storage/qdrant` in `.env`. The generated `storage/`
directory is ignored by Git; the Markdown sources remain the reproducible
input used to rebuild the index.

### 2. Ask A Supported Question

```bash
python -m solution.rag_project ask \
  "What should I provide after a duplicate payment?"
```

Expected behavior: the output status is `answered` and the answer cites
`billing-refunds`.

### 3. Ask An Unsupported Question

```bash
python -m solution.rag_project ask \
  "Where can I find the cafeteria menu?"
```

Expected behavior: low evidence triggers `abstained` rather than an invented
answer.

### 4. Generate The Evaluation Report

```bash
python -m solution.rag_project evaluate
```

This writes [reports/reference_evaluation.md](reports/reference_evaluation.md)
and a local JSON trace at `reports/reference_evaluation.json`. The JSON trace is
ignored because it is regenerated; the Markdown report is retained as a
readable reference artifact.

### 5. Run Tests

```bash
python -m pytest solution/tests
```

Tests use the explicitly labeled hash smoke encoder so they stay fast and do
not download a model. Final report metrics come from the default dense
embedding model, not from that smoke substitute.

## Optional Live Generation

Dry mode evaluates retrieval, thresholds, evidence filtering, and citation
validation deterministically. To inspect model-generated answer variation:

1. Add a provider API key to `.env`.
2. Leave `LLM_PROVIDER=groq`, or set `LLM_PROVIDER=mistral`.
3. Re-run `python -m solution.rag_project evaluate`.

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

### What Does The Report Measure?

- `recall@k` and MRR describe retrieval of labeled supporting documents.
- Answer relevance is a transparent labeled-key-fact coverage rubric.
- Faithfulness requires supported answers to cite only expected retrieved
  sources and unsupported queries to abstain.
- Decision accuracy measures whether the pipeline answered supported questions
  and abstained on unsupported questions.

These metrics form a readable project baseline. A production experiment should
add varied human-authored queries, access controls, trace logging, and
independent answer review.
