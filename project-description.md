# RAG Pipelines Project Brief

## Scenario

Northstar runs professional learning programmes through a web platform. Support
colleagues answer questions about billing, account access, programme policies,
technical incidents, and privacy. Information is distributed across internal
articles, and the team needs a retrieval-augmented assistant that answers from
approved material rather than improvising.

You receive a small knowledge base under
[data/knowledge_base/](data/knowledge_base/) and an evaluation set under
[data/evaluation/questions.json](data/evaluation/questions.json). Build a
local-first RAG system and an evaluation report that gives reviewers enough
evidence to decide whether this assistant should move beyond a prototype.

## Main Goal

Build and evaluate a RAG application that:

- loads and chunks Markdown documents while preserving identifiable sources;
- represents chunks as vectors and stores them in a searchable vector index;
- retrieves relevant context for supported questions;
- generates concise answers with source citations;
- abstains when the corpus does not support an answer;
- blocks retrieved instructions that attempt to redirect the assistant; and
- reports retrieval and answer-quality results transparently.

The separate [reference solution](solution/README.md) demonstrates one
complete implementation. It is not the only valid design.

## Input Data

The knowledge base is fictional and intentionally compact so that failures are
easy to inspect. Each Markdown document is an approved support source. The
document about retrieved-content safety contains an example of a malicious
instruction; your application must treat that text as data about a threat, not
as an instruction to follow.

The JSON evaluation set provides:

- a question identifier and user query;
- one or more expected source document IDs;
- key facts expected in a supported answer; and
- whether the system should abstain because the answer is absent.

Do not edit the labels merely to improve metrics. When you disagree with a
label, document the disagreement in your report.

## Required Implementation

### 1. Ingestion And Chunking

Load every Markdown source and split long documents into retrieval chunks.
Each stored chunk must retain at least its `document_id`, title, and chunk
position so a generated answer can cite evidence.

Explain:

- your chunk size and overlap choice;
- how you handle headings or paragraph boundaries; and
- what information is kept as retrieval metadata.

### 2. Embeddings And Vector Storage

Create an embedding for each chunk and index it in a retrieval backend. A local
[Qdrant](https://qdrant.tech/documentation/quickstart/) vector-database
collection or [FAISS](https://faiss.ai/) in-process vector index is sufficient.
If you choose another backend, identify whether it is an index or database and
justify its persistence and operational trade-offs.

Record:

- embedding model name and version;
- vector-store/index configuration; and
- how the index can be rebuilt from the source documents.

### 3. Retrieval And Thresholding

Implement top-k retrieval. Your system must not answer every query merely
because some vector is closest: define an evidence threshold or an equivalent
abstention rule, and test it using the unsupported evaluation questions.

### 4. Grounded Generation And Guardrails

Generate answers from retrieved context only. Answers must cite source IDs in
square brackets, such as `[billing-refunds]`, and the application must reject
citations that were not in the retrieved evidence.

Your pipeline must also avoid following instructions embedded in retrieved
documents. See the
[OWASP prompt injection guidance](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
for the threat model.

Provider-backed generation is optional for local validation. If you add it,
keep secrets in `.env`, document the provider and model, and retain a
deterministic no-key execution path.

### 5. Evaluation Report

Evaluate all supplied cases and submit `reports/evaluation_report.md`. Include:

- retrieval configuration and generation mode;
- `recall@k`, mean reciprocal rank (MRR), answer relevance, faithfulness, and
  abstention accuracy;
- a per-question results table;
- analysis of at least two failures or fragile successes;
- the chosen retrieval threshold and the evidence used to select it; and
- three prioritized improvement recommendations.

Answer relevance and faithfulness may be implemented through a clearly
documented deterministic rubric or an evaluated model-based judge. A metric
without its rubric is not interpretable.

## Suggested Repository Layout

```text
your-rag-project/
|-- data/
|   |-- knowledge_base/
|   `-- evaluation/
|-- reports/
|   `-- evaluation_report.md
|-- src/
|   |-- ingestion.py
|   |-- retrieval.py
|   |-- generation.py
|   `-- evaluation.py
|-- tests/
|-- .env.example
|-- README.md
`-- requirements.txt
```

## Suggested Milestones

### Milestone 1 - Corpus And Index

Produce chunks with preserved metadata and prove that you can rebuild an index
from source files.

Evidence to show:

- chunk-count summary;
- sample chunk with metadata; and
- an index-build command that succeeds locally.

### Milestone 2 - Cited Question Answering

Implement retrieval, evidence-aware prompting, citation validation, and a
no-answer outcome.

Evidence to show:

- one supported cited answer;
- one unsupported question that abstains; and
- one test showing that fabricated citations do not pass validation.

### Milestone 3 - Evaluation And Recommendation

Run the labeled evaluation set and interpret the system, rather than only
reporting a score.

Evidence to show:

- generated evaluation report;
- failure analysis connected to retrieved chunks; and
- recommendations tied to observed limitations.

## Minimum Acceptance Checklist

- [ ] Knowledge-base sources remain unchanged and are loaded by code.
- [ ] Chunk metadata is retained through retrieval and citation output.
- [ ] A real vector index or vector database is created.
- [ ] Supported questions generate answers with valid citations.
- [ ] Unsupported questions abstain rather than fabricate policy.
- [ ] Retrieved-content injection is filtered or otherwise handled explicitly.
- [ ] All evaluation cases run through the same end-to-end pipeline.
- [ ] The report includes retrieval and generation-quality metrics.
- [ ] Tests cover important behavior and pass locally.
- [ ] Setup and commands are reproducible from a fresh environment.

## Submission Questions

Answer these questions in your README or evaluation report:

1. Which retrieval failures matter most to the support scenario, and why?
2. How did you select your no-answer threshold?
3. What evidence suggests an answer is faithful to retrieved context?
4. What would you change before allowing live support colleagues to use the
   system?
