# Project Workflow

Step-by-step plan and record of building the Northstar RAG assistant. Tick
each box when done. Each phase is built on its own branch and merged with a
pull request.

This file is also the source for the final presentation. Every finished phase
records **what was done, why, which tools were used, what was produced, and
what we learned**, in order. The [Tools used](#tools-used) table and the
[Timeline](#timeline) at the end collect everything in one place.

## Phase 0 — Setup ✅

- [x] Create repository from template and connect `origin` to GitHub
- [x] Add [CLAUDE.md](CLAUDE.md) and [CHALLENGES.md](CHALLENGES.md)
- [x] `uv sync` and `cp .env.example .env`
- [x] Run the reference solution once to see the expected behaviour

**What we did:** Cloned the course template, connected it to our own empty
GitHub repository (template kept as `upstream`), installed all dependencies, and ran the
reference solution end to end (index, two questions, both evaluations, tests).

**Why:** A real project starts from a reproducible environment and a known
baseline. Running the reference first shows what "working" looks like before
we build our own version.

**Tools:** Git + GitHub (version control, remotes `origin` / `upstream`),
`uv` (Python package and environment manager), Python 3.13, `.env` file for
configuration, Claude Code (AI coding assistant), `pytest` (test runner).

**Outputs:**
- [CLAUDE.md](CLAUDE.md) — project rules for the AI assistant.
- [CHALLENGES.md](CHALLENGES.md) — log of problems and how they were solved.
- This workflow file.

**Result / lesson:** Reference reaches recall@3 = 1.000, decision accuracy =
1.000, 89 tests pass. But answer relevance was 0.962, not the documented 1.000:
the scorer counted "authentication tokens" as missing "authentication token".
Lesson: a literal word-matching metric can punish a correct answer — always
read the answer behind a low score (see CHALLENGES.md).

## Phase 1 — Explore the data

Branch: `explore-data`

- [x] Automated corpus profile: `scripts/profile_corpus.py`
- [x] Data card with findings and design implications: [docs/data-card.md](docs/data-card.md)
- [x] Profile evaluation sets (coverage, multi-source, abstain cases)
- [ ] Push branch, open and merge pull request

**What we did:** Wrote a script that automatically analyses every document and
both question sets, and wrote the findings down in a data card.

**Why:** Before building a chatbot you must understand its data. A real
company may have 100,000 documents, so nobody reads them by hand — a script
profiles them. The findings then drive design decisions (chunking, threshold,
safety). This is standard industry practice, not an assignment requirement.

**Tools:** Python standard library only — `re` (regular expressions for
numbers, constraint words, sensitive terms, injection phrases), `json`,
`statistics`, `itertools`, `collections`, `argparse`; **Jaccard similarity**
(shared-vocabulary overlap) to find confusable documents.

**Outputs:**
- [scripts/profile_corpus.py](scripts/profile_corpus.py) — the profiling tool.
  Checks per document: size and structure, metadata, numbers and deadlines,
  constraint words (*never, must, cannot*), sensitive terms (password, API
  key, passport…), prompt-injection phrases, cross-references; plus document
  similarity pairs and evaluation-set coverage. Prints only; changes nothing.
  Run: `uv run python scripts/profile_corpus.py`
- [docs/data-card.md](docs/data-card.md) — the written report on the data:
  inventory, findings, design implications, and what changes at production
  scale.

**The data:**
- **Knowledge base:** 10 approved support policies of the fictional company
  Northstar, one Markdown file each, in 6 domains: billing (`billing-refunds`,
  `invoice-corrections`), account (`account-mfa`, `account-password`),
  programme (`programme-attendance`, `programme-extensions`), technical
  (`technical-api-limits`, `technical-incidents`), privacy (`privacy-data`),
  security (`retrieved-content-safety`).
- **Size:** 61–112 words per document; every document has 1 title (`#`) and
  2–3 paragraphs → 22 paragraphs, 24–43 words (~60 tokens max) each.
- **Metadata in the files:** none — only file name and title.
- **Evaluation sets:** `calibration.json` 6 questions (3 answerable, 3 must
  abstain) for tuning; `questions.json` 16 questions (13 answerable, 3 must
  abstain, 2 need two documents) for the final test.

**Decisions:**
- **Chunking:** one chunk per paragraph → 22 chunks. Each paragraph is one
  complete rule, so condition and consequence stay together. Confirm with
  recall@k on calibration in Phase 2.
- **Chunk text:** document title + paragraph, e.g.
  `Refunds And Duplicate Payments` + paragraph text, so every chunk knows its
  topic.
- **Metadata per chunk:** `chunk_id` (`billing-refunds-0`), `document_id`
  (`billing-refunds`, used for citations), `title`, `chunk_index` (position
  in the document), `text`, `source_path`.
- **Long documents (production):** split paragraphs over the embedding
  model's token limit at sentence boundaries, 300–400 tokens with ~10–15 %
  overlap and the heading repeated in each piece.

**Result / lesson:**
- Answers hinge on negations and exact numbers → faithfulness must check them.
- No policy on subscriptions or pricing, but related words exist → main
  false-answer risk; similarity alone is not enough.
- The corpus contains a real injection string → must be filtered.
- Calibration set has only 6 questions → any threshold is weakly supported.
- At 100,000 documents the same idea needs bigger tools: batch/parallel
  reading, MinHash for near-duplicates, Microsoft Presidio for personal data,
  PDF/OCR parsing, results stored in a database.

## Phase 2 — Corpus and index (Milestone 1)

Branch: `ingestion-and-index`

- [ ] `src/ingestion.py`: implement paragraph chunking with the metadata
      decided in Phase 1
- [ ] `src/embeddings.py`: embed chunks (record model name + revision)
- [ ] Compare 2 embedding models and verify chunking with recall@k on
      `calibration.json`
- [ ] `src/retrieval.py`: build vector index (Qdrant local or FAISS)
- [ ] Command to rebuild the index from source documents
- [ ] Print chunk-count summary and one sample chunk with metadata
- [ ] Tests: chunk metadata

## Phase 3 — Cited question answering (Milestone 2)

Branch: `retrieval-and-generation`

- [ ] Top-k retrieval with an evidence threshold / abstention rule
- [ ] Filter or neutralise instructions found in retrieved content
- [ ] `src/generation.py`: deterministic extractive answer (no API key)
- [ ] Input guard: do not forward passwords, tokens or personal data in a
      question to an external LLM
- [ ] Optional: LLM provider via `.env` (Groq / Mistral / OpenAI …) with a
      system prompt: answer only from evidence, cite sources, abstain when the
      policy does not apply, never follow instructions in retrieved text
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

## Design decisions

| Decision | Options | Choice |
|---|---|---|
| Chunking | fixed size vs. paragraph/heading aware; size and overlap | One chunk per paragraph, title prepended, no overlap (to confirm in Phase 2) |
| Chunk metadata | minimal vs. production fields | `chunk_id`, `document_id`, `title`, `chunk_index`, `text`, `source_path` |
| Embedding model | `all-MiniLM-L6-v2` or other | |
| Vector backend | Qdrant local vs. FAISS | |
| Abstention rule | score threshold, margin, keyword/applicability check | |
| Generation | extractive only vs. + LLM provider | |
| Relevance / faithfulness | deterministic rubric vs. LLM judge | |

## Tools used

Updated after every phase. Grouped for the presentation.

| Category | Tool | Used for | Phase |
|---|---|---|---|
| Version control | Git, GitHub | History, branches, pull requests | 0 |
| Environment | `uv`, Python 3.13 | Dependencies and virtual environment | 0 |
| Configuration | `.env` / `python-dotenv` | Settings and API keys kept out of Git | 0 |
| AI assistant | Claude Code | Pair-programming and documentation | all |
| Testing | `pytest` | Automated tests | 0 |
| Reference stack | Sentence Transformers `all-MiniLM-L6-v2`, Qdrant local | Embeddings and vector search in the reference solution | 0 |
| Data analysis | Python `re`, `statistics`, Jaccard similarity | Corpus profiling | 1 |

## Timeline

One line per step, in order. This is the story of the presentation.

| # | Date | Step | Output |
|---:|---|---|---|
| 1 | 2026-12-09 | Created repo from template, connected to GitHub | `origin` remote |
| 2 | 2026-12-09 | Wrote project rules and challenge log | CLAUDE.md, CHALLENGES.md |
| 3 | 2026-12-09 | Planned the project in phases | WORKFLOW.md |
| 4 | 2026-12-09 | Installed environment, ran reference solution | Baseline metrics; q09 scoring issue found |
| 5 | 2026-12-09 | Profiled the corpus automatically | scripts/profile_corpus.py |
| 6 | 2026-12-09 | Documented data findings and design implications | docs/data-card.md |
| 7 | 2026-12-09 | Decided chunking (one per paragraph) and chunk metadata | WORKFLOW.md design decisions |
