# RAG Pipelines Project

Please **use this repository as a template** for your RAG pipelines project.
Build an assistant for the fictional Northstar learning platform support team:
it must search the supplied operational knowledge base, produce cited answers
only when evidence supports them, and document where retrieval or generation
still fails.

This assignment follows the earlier lessons on
[retrieval-augmented generation (RAG)](https://arxiv.org/abs/2005.11401),
[vector similarity search](https://qdrant.tech/documentation/concepts/search/),
and retrieval evaluation. Unlike the lesson repository, this project asks you
to make and justify system decisions in a complete application.

## Project Hub

- [project-description.md](project-description.md): Scenario, requirements,
  milestones, deliverables, and acceptance checklist.
- [data/knowledge_base/](data/knowledge_base/): Source documents that your
  pipeline must index.
- [data/evaluation/questions.json](data/evaluation/questions.json): Labeled
  questions for retrieval and answer-quality evaluation.
- [solution/README.md](solution/README.md): A separate, runnable reference
  implementation to inspect after attempting the project.

## Required Workflow

Work through the project in this order:

1. Inspect and chunk the supplied knowledge-base documents while retaining
   source metadata.
2. Create text embeddings and store indexed chunks in a vector database.
3. Retrieve relevant evidence for a question and implement an abstention
   policy when evidence is weak.
4. Generate a concise answer that cites retrieved source documents and treats
   retrieved instructions as untrusted input.
5. Evaluate retrieval and generated answers, then submit a written evaluation
   report with failures and improvement recommendations.

```mermaid
flowchart LR
    A["Knowledge base"] --> B["Chunk and preserve metadata"]
    B --> C["Embed and index"]
    D["Support question"] --> E["Retrieve evidence"]
    C --> E
    E --> F["Apply evidence threshold"]
    F --> G["Generate cited answer"]
    G --> H["Validate citations and safety"]
    H --> I["Evaluation report"]
```

## Deliverables

Your repository must include:

- runnable ingestion, chunking, embedding, indexing, retrieval, and generation
  code;
- a vector retrieval backend, such as the
  [Qdrant vector database](https://qdrant.tech/documentation/) or a
  [FAISS vector index](https://faiss.ai/), with document IDs preserved for
  citations and the chosen persistence model explained;
- an answer path that returns a supported cited answer or clearly abstains;
- evaluation code that calculates `recall@k` and evaluates answer relevance
  and faithfulness;
- `reports/evaluation_report.md`, including retrieval failures, threshold
  decisions, generation-quality findings, and concrete next experiments;
- tests for at least chunk metadata, retrieval behavior, and unsupported-answer
  handling;
- a concise README explaining setup, architecture, commands, and conclusions.

## Environment

The supplied reference implementation uses
[Sentence Transformers](https://sbert.net/) for dense embeddings,
[Qdrant local mode](https://qdrant.tech/documentation/quickstart/) for vector
storage, and the
[OpenAI Python library](https://github.com/openai/openai-python) to access
[Groq](https://console.groq.com/docs/openai) or
[Mistral](https://docs.mistral.ai/capabilities/completion/) for optional live
answer generation. You may use equivalent tools when you explain your choice.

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

Do not commit `.env` or API keys. Provider calls may incur usage costs and are
not required for testing retrieval logic or the deterministic dry-mode
baseline.

## Learning Objectives

By completing this project, you should be able to:

- Build an end-to-end RAG system that retrieves relevant context and generates
  accurate, cited answers.
- Evaluate retrieval with `recall@k` and generation quality with answer
  relevance and faithfulness checks.
- Produce an evaluation report documenting retrieval failures, threshold
  decisions, and evidence-based improvement recommendations.

## Useful References

- Lewis et al.,
  [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Reimers and Gurevych,
  [Sentence-BERT](https://arxiv.org/abs/1908.10084).
- [Qdrant local quickstart](https://qdrant.tech/documentation/quickstart/).
- [Sentence Transformers semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html).
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
  and [TruLens RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad/)
  for extending evaluation beyond the supplied baseline.
- [OWASP prompt injection prevention guidance](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html).
