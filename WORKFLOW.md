# Project Workflow

Step-by-step plan for building the Northstar RAG assistant. Tick each box when
done. Each phase is built on its own branch and merged with a pull request.

## Phase 0 — Setup ✅

- [x] Create repository from template and connect `origin` to GitHub
- [x] Add [CLAUDE.md](CLAUDE.md) and [CHALLENGES.md](CHALLENGES.md)
- [ ] `uv sync` and `cp .env.example .env`
- [ ] Run the reference solution once to see the expected behaviour

## Phase 1 — Explore the data

Branch: `explore-data`

- [ ] Read all 10 documents in `data/knowledge_base/`
- [ ] Study `calibration.json` and `questions.json` (supported vs. abstain cases)
- [ ] Note document lengths, headings, and the prompt-injection example
- [ ] Optional: exploration notebook in `notebooks/`

## Phase 2 — Corpus and index (Milestone 1)

Branch: `ingestion-and-index`

- [ ] `src/ingestion.py`: load Markdown, split into chunks
  - keep `document_id`, title, chunk position as metadata
  - decide chunk size, overlap, heading/paragraph handling
- [ ] `src/embeddings.py`: embed chunks (record model name + revision)
- [ ] `src/retrieval.py`: build vector index (Qdrant local or FAISS)
- [ ] Command to rebuild the index from source documents
- [ ] Print chunk-count summary and one sample chunk with metadata
- [ ] Tests: chunk metadata

## Phase 3 — Cited question answering (Milestone 2)

Branch: `retrieval-and-generation`

- [ ] Top-k retrieval with an evidence threshold / abstention rule
- [ ] Filter or neutralise instructions found in retrieved content
- [ ] `src/generation.py`: deterministic extractive answer (no API key)
- [ ] Optional: LLM provider via `.env` (Groq / Mistral / OpenAI …)
- [ ] Citations in `[document-id]` form; reject citations not in evidence
- [ ] CLI `ask` command: one supported answer, one abstention
- [ ] Tests: retrieval, abstention, fabricated-citation rejection, injection

## Phase 4 — Calibration

Branch: `calibration`

- [ ] Run `calibration.json` with several `top_k` / threshold values
- [ ] Choose settings, record the evidence for the choice
- [ ] **Freeze** settings in config before touching `questions.json`

## Phase 5 — Evaluation and report (Milestone 3)

Branch: `evaluation-report`

- [ ] `src/evaluation.py`: recall@k, MRR, answer relevance, faithfulness,
      decision accuracy — each with a written rubric
- [ ] Run all of `questions.json` through the same end-to-end pipeline
- [ ] Write `reports/evaluation_report.md`:
  - configuration and generation mode
  - metrics table and per-question table
  - analysis of ≥ 2 failures or fragile successes
  - chosen threshold and the calibration evidence
  - 3 prioritised improvement recommendations
- [ ] Answer the 4 submission questions (README or report)

## Phase 6 — Final check

- [ ] All tests pass (`uv run pytest`)
- [ ] Fresh clone → `uv sync` → documented commands work
- [ ] README updated with setup and run commands
- [ ] Final PR merged

## Open decisions to discuss

| Decision | Options | Choice |
|---|---|---|
| Chunking | fixed size vs. paragraph/heading aware; size and overlap | |
| Embedding model | `all-MiniLM-L6-v2` or other | |
| Vector backend | Qdrant local vs. FAISS | |
| Abstention rule | score threshold, margin, keyword/applicability check | |
| Generation | extractive only vs. + LLM provider | |
| Relevance / faithfulness | deterministic rubric vs. LLM judge | |
