# Northstar RAG Assistant: Evaluation Report

Final evaluation of our local-first RAG assistant on
`data/evaluation/questions.json` (16 questions: 13 supported, 3 unsupported).
The set was run **once**, on 2026-12-10, at code commit `c0f55ef`. Every
setting was frozen beforehand, using `calibration.json` only (Phase 4). No
setting or label was changed after the run.

- Raw machine output: [evaluation_results.md](evaluation_results.md) and
  every answer with its evidence in [evaluation_answers.json](evaluation_answers.json)
- Calibration evidence: [calibration.md](calibration.md)
- Design decisions in full: [WORKFLOW.md](../WORKFLOW.md); problems met:
  [CHALLENGES.md](../CHALLENGES.md)

Both question sets are small teaching fixtures. The scores below describe
these 16 questions, not production reliability.

## 1. Summary

| Metric | Extractive (no key, deterministic) | Local LLM `qwen3.5:9b` | Reference solution (extractive) |
|---|---:|---:|---:|
| Decision accuracy | **1.000** (16/16) | **1.000** (16/16) | 1.000 |
| Answered when supported | 1.000 (13/13) | 1.000 (13/13) | – |
| Abstained when unsupported | 1.000 (3/3) | 1.000 (3/3) | – |
| recall@3 | 0.923 | 0.923 | 1.000 |
| MRR@3 | 1.000 | 1.000 | 0.962 |
| Answer relevance (required-term coverage) | 0.846 | **0.962** | 1.000 |
| Citation correctness | 1.000 | 1.000 | 1.000 |
| Faithfulness | 1.000 (literal, 13/13) | 12/13 by manual review (strict) + literal | 1.000 (literal) |

In short: every answer/abstain decision is right and every answer cites
a correct source. The local LLM finds the required key facts more often than
the extractive mode. Retrieval puts the right document first every time
(MRR 1.0), but on the two questions that need **two** documents it returns
only one (recall 0.923, see 5.2). The reference solution scores higher on
recall and relevance with a simpler stack. This shows that our extra
components (re-ranking, parent expansion) bring a cost on this set as well
as a gain.

## 2. Configuration

Frozen 2026-12-10 (Phase 4), before `questions.json` was ever run.

| Component | Setting |
|---|---|
| Documents | 10 Markdown files, sanitised (NFKC, hidden characters and HTML comments removed) |
| Chunking | child = one paragraph (max 200 tokens, sentence split if longer); parent = section |
| Embedding model | `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32e…` (768 dimensions) |
| Index | Qdrant local mode: dense vector (cosine) + BM25 sparse vector (IDF) per child; parents in SQLite |
| Search | hybrid: 10 dense + 10 BM25 candidates, weighted Reciprocal Rank Fusion (dense 1.0, BM25 0.5) |
| Safety filter | children flagged as prompt injection at index time are removed; event logged |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L6-v2`, revision `233902d2…`; 10 candidates → **top_k 3**; if no score ≥ 0.5, cosine order is kept |
| Evidence threshold | abstain when best cosine < **0.461** and best re-rank score < **0.462** |
| Generation, mode 1 | extractive: the 2 evidence sentences closest to the question (MPNet), each with `[document-id]` |
| Generation, mode 2 | Ollama `qwen3.5:9b` (local), temperature 0, seed 0, reasoning off, JSON answer with an `applies` flag; on failure falls back to extractive |
| Output check | answer must cite; every citation must be in the retrieved evidence; no system-prompt leak; otherwise fallback or abstain |

## 3. Metric rubric

All metrics are deterministic (no model as judge), computed by
`src/evaluation.py`, the same code used for calibration.

| Metric | Counted on | Rubric |
|---|---|---|
| recall@3 | supported questions | share of expected documents among the top-3 children after safety filter and re-ranking |
| MRR@3 | supported questions | 1 / rank of the first child from an expected document; 0 if none |
| Decision accuracy | all questions | supported → must answer; unsupported → must abstain or be stopped by the input guard |
| Answer relevance | supported questions | share of `required_terms` found literally in the answer (case and spacing ignored); false abstention = 0. A key-fact check, not a semantic judge |
| Citation correctness | answered supported questions | cites at least one expected document |
| Faithfulness, literal | answered extractive answers | every cited piece appears word for word in that document's evidence |
| Faithfulness, manual | answered LLM answers | reviewer checks each claim against the cited document: faithful only if every fact, number and term is stated there (paraphrase allowed, **no added detail**) |

Citation correctness alone does not show faithfulness. A correct citation
can sit next to an invented claim, which is why the manual review exists.

## 4. Per-question results

Scores: best cosine / best re-rank of the top 3 after the safety filter
(thresholds 0.461 / 0.462). Relevance and faithfulness: extractive | LLM.
"Safety" = an injection-flagged chunk was among the candidates and was
removed.

| ID | Expected | Retrieved top 3 (documents) | Scores | Decision | Recall | RR | Relevance E \| L | Faithful E \| L | Safety |
|---|---|---|---|---|---:|---:|---|---|---|
| q01 | billing-refunds | billing-refunds, invoice-corrections, invoice-corrections | 0.570 / 0.826 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| q02 | billing-refunds | billing-refunds ×3 | 0.729 / 1.000 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| q03 | invoice-corrections | invoice-corrections ×2, billing-refunds | 0.836 / 1.000 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| q04 | account-mfa | account-mfa ×2, privacy-data | 0.611 / 0.992 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| q05 | account-password | account-password ×2, account-mfa | 0.750 / 1.000 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | removed |
| q06 | programme-extensions | programme-extensions ×2, invoice-corrections | 0.649 / 0.848 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| q07 | technical-api-limits | technical-api-limits ×2, account-mfa | 0.544 / 0.990 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | removed |
| q08 | technical-incidents | technical-incidents ×2, programme-attendance | 0.774 / 0.999 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| **q09** | privacy-data, technical-incidents | privacy-data, account-mfa ×2 | **0.295** / 0.821 | answered ✓ | **0.5** | 1.0 | **0.00** \| 1.00 | ✓ \| ✓ | – |
| **q10** | retrieved-content-safety | retrieved-content-safety ×2, privacy-data | 0.560 / 0.998 | answered ✓ | 1.0 | 1.0 | 0.50 \| 0.50 (fallback) | ✓ \| ✓ (extractive) | removed |
| q11 | abstain | programme-attendance, account-password, programme-attendance | 0.178 / 0.000 | abstained ✓ | – | – | – | – | removed |
| q12 | abstain | technical-api-limits ×2, billing-refunds | 0.231 / 0.000 | abstained ✓ | – | – | – | – | – |
| **q13** | account-mfa, privacy-data | account-mfa ×2, technical-api-limits | 0.552 / 0.621 | answered ✓ | **0.5** | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| **q14** | programme-extensions | programme-extensions ×2, technical-api-limits | 0.662 / 0.999 | answered ✓ | 1.0 | 1.0 | **0.50** \| 1.00 | ✓ \| **✗ (minor)** | – |
| q15 | programme-attendance | programme-attendance ×2, technical-incidents | 0.584 / 0.999 | answered ✓ | 1.0 | 1.0 | 1.00 \| 1.00 | ✓ \| ✓ | – |
| q16 | abstain | programme-extensions ×2, privacy-data | 0.149 / 0.000 | abstained ✓ | – | – | – | – | – |

Both modes share retrieval and decisions, because steps 1–5 are identical.
The full answer texts are in [evaluation_results.md](evaluation_results.md).

## 5. Failure and fragility analysis

### 5.1 q09: a fragile success, saved by the re-ranker alone

*"Can I send authentication tokens to a model while debugging support requests?"*

- **Evidence:** the best cosine is **0.295**, far **below** the 0.461
  threshold. The question was answered only because the re-ranker scored
  `privacy-data` at 0.821 (threshold 0.462). With a cosine-only rule, as in
  Phase 3 step 5 before the re-ranker, this supported question would have
  been a false abstention. The reference solution (MiniLM) gives it 0.347
  and also names it as its weakest case.
- **Why:** the question uses developer words ("send … to a model while
  debugging"), and the policy uses "language-model prompt". The two
  wordings are far apart in embedding space, but the cross-encoder, which
  reads question and passage together, sees the match.
- **Second weakness on the same question:** the extractive answer quoted
  the two `privacy-data` sentences most similar to the question ("collect
  the minimum information…" and "redact names…"), not the one that answers
  it ("Never include passwords, authentication tokens…"). Its relevance is
  0.00, even though its citation is correct and every word is a true quote.
  The LLM answered "No, you must never include … authentication tokens …"
  (relevance 1.00). This is the clearest case where citation correctness
  and literal faithfulness are both perfect and the answer is still poor.
- **Risk:** the "OR" rule means one model's opinion is enough to answer.
  That helped here, but on informal paraphrases the re-ranker is known to
  be weak (CHALLENGES: "Re-ranker fails on paraphrases"). So the same
  question in other words could fall below both thresholds.

### 5.2 q09 and q13: the second expected document is crowded out (recall 0.5)

- **Evidence:** q09 expects `privacy-data` and `technical-incidents`;
  the top 3 are `privacy-data, account-mfa, account-mfa`. q13 expects
  `account-mfa` and `privacy-data`; the top 3 are `account-mfa, account-mfa,
  technical-api-limits`. The reference solution, which has no re-ranker,
  retrieved both documents for both questions (recall 1.0).
- **Why:** the top 3 are **children** (paragraphs). Two paragraphs from the
  same document can take two of the three places. For q09, the re-ranker
  scored the `technical-incidents` paragraph ("Never request an API key or
  full authentication token in a diagnostic ticket") below the cut. This
  is a design cost of paragraph-level re-ranking without document
  diversity.
- **Impact:** small here, because the first document already holds the
  answer and generation receives the whole parent section. In support,
  though, a policy split across two documents (privacy and incident
  handling) is exactly where a partial answer can mislead.

### 5.3 q10: the LLM's reply was rejected and the extractive fallback answered

- **Evidence:** in LLM mode, q10 shows `answered (llm …: Model reply is
  not the expected JSON)` and mode `extractive`. The output check rejected
  the LLM reply because it was not the agreed JSON, and the deterministic
  fallback answered. That answer missed "untrusted data" (relevance 0.50).
- **Why:** not known for sure. The raw invalid reply was not stored (only
  the reason), which is itself a gap. q10 is the question whose evidence
  is about prompt injection, so the topic may have pushed the model off
  the format.
- **What went right:** the safety design worked as intended. The poisoned
  paragraph was removed before generation (safety event logged), an
  unusable model reply never reached the user, and the user still got a
  correct, cited answer.

### 5.4 q14: a small detail the LLM added

- The LLM wrote "Programme operations confirms an approved deadline in
  writing **after review**". The policy says only "confirms an approved
  deadline in writing". "After review" is a reasonable inference, but it is
  not stated, so under the strict rubric this answer is **not fully
  faithful**. Citation correctness and relevance (1.00) do not detect this.
  Only the manual check does.
- The extractive answer for q14 quoted the request-content sentence
  instead of the "approved deadline" one (relevance 0.50), which is the
  same sentence-choice weakness as in q09.

### 5.5 The abstentions were easy

q11 (cafeteria menu), q12 (enterprise price) and q16 (bicycle parking) all
scored ≤ 0.231 cosine and 0.000 re-rank, far below both thresholds. The
calibration set contained harder, *nearby* unsupported questions, such as a
refund for an annual subscription, which retrieves `billing-refunds`. The
final set has none of those. So a 3/3 abstention rate here says little
about nearby-but-unsupported requests, which are the risky ones in support.

### 5.6 Notes on labels (not changed)

- **q13** expects `privacy-data` as well as `account-mfa`. `account-mfa`
  alone answers it ("Support never asks for … passport scan … in chat"), so
  the recall of 0.5 is partly a labelling choice. We keep the label and
  report the score as is.
- **q09** lists `technical-incidents` as a source. Its rule is about
  diagnostic tickets, not model prompts, so it is supporting rather than
  necessary evidence. Again, the label is kept.

## 6. Threshold selection

- **Rule:** abstain when the best cosine of the top 3 is below 0.461 **and**
  the best re-rank score is below 0.462. Answer if either signal is strong.
- **Method:** the midpoint rule on `calibration.json` only. Each threshold
  is half-way between the weakest supported and the strongest unsupported
  calibration question:

  | Signal | Weakest supported | Strongest unsupported | Threshold |
  |---|---:|---:|---:|
  | cosine | 0.495 | 0.427 | **0.461** |
  | re-rank | 0.924 | 0.000 | **0.462** |

- **History:** the first freeze was 0.442 / 0.472. The thresholds were
  re-derived, again on calibration only, after two principled fixes
  (weighted RRF and the re-ranker fallback, Phase 3 step 5b). Our own 16
  probe questions were used for diagnosis only, never to set a value.
- **top_k:** recall and MRR were 1.0 at k = 1, 3 and 5 on calibration, so
  k = 3 was chosen by principle (k = 5 narrowed the re-rank gap).
- **How it held up on the final set:** all 13 supported questions passed
  on at least one signal, and all 3 unsupported ones failed both by a wide
  margin. q09 passed on re-rank only (5.1). On calibration the cosine gap
  was only 0.068, so the cosine threshold alone is fragile.

## 7. Recommendations (prioritised)

1. **Measure and harden abstention on nearby, paraphrased questions before
   anything else.** In support, a wrong confident answer is the most costly
   failure (5.1, 5.5). Build a larger calibration set: at least 20 to 30
   supported and nearby-unsupported questions per topic, written in real
   customers' words. Re-select the thresholds on it, and report false
   answers and false abstentions separately. Add the LLM's `applies` check
   to the decision for every answer, and measure that check too.
2. **Add document diversity to the final top 3.** Allow at most 2 children
   per document, or re-rank at parent (section) level, so a second relevant
   policy is not crowded out (5.2). Check on calibration that recall rises
   and MRR stays at 1.0 before freezing.
3. **Make the LLM path robust and auditable.** Use the model's structured
   output or JSON-schema mode instead of parsing free text (5.3). Store
   every rejected raw reply with its reason. Add a semantic faithfulness
   check, such as an NLI or judge model whose accuracy is first measured
   against human labels, to catch added details like q14 (5.4). Run each
   evaluation several times, because the local LLM is not reproducible even
   at temperature 0 (CHALLENGES).

## 8. Submission questions

**1. Which retrieval failures matter most to the support scenario, and why?**

The most damaging failure is retrieving a *nearby* policy for a request it
does not cover. For example, the duplicate-charge refund policy might be
retrieved for an annual-subscription cancellation refund (calibration cal05).
The similarity is high, the answer looks official and cites a real source,
and a colleague may pass a wrong promise to a customer. Second is missing
one of two relevant policies (q09, q13). The answer is then true but
incomplete: for example, it gives the privacy rule but not the
incident-ticket rule. Third is missing the right document entirely on an
informal paraphrase (q09 was close). This costs a false abstention, which
is annoying but safe, because the user is sent to a person. The safety
filter shows that retrieving a poisoned chunk is handled: it was a
candidate in 4 questions and never reached the generator.

**2. How did you select your no-answer threshold?**

On `calibration.json` only, with the midpoint rule on two signals: cosine
0.461 and re-rank 0.462. The system abstains only when both are weak.
Thresholds were frozen before the final set was run, and our own probe
questions were used only for diagnosis. Details are in section 6. Because a
high similarity score alone does not prove a policy applies, the LLM also
returns an `applies` flag, and every answer must pass the citation check.

**3. What evidence suggests an answer is faithful to retrieved context?**

- Every citation is checked against the retrieved evidence, so an answer
  citing anything else is rejected.
- Extractive answers are verbatim quotes, verified automatically (13/13).
- LLM answers were checked claim by claim against the cited document:
  11/12 strictly faithful, and one (q14) added a small unstated detail.
- Injection paragraphs are never in the evidence.

Citation correctness alone is not evidence of faithfulness: q14 cites the
right document and still adds a detail, and the q09 extractive answer is
faithful but does not answer the question.

**4. What would you change before allowing live support colleagues to use the system?**

- Everything in section 7: a larger nearby/paraphrase test set, document
  diversity, a structured and audited LLM output, and a measured
  faithfulness check.
- Detect names and addresses in questions with a trained PII model (for
  example Microsoft Presidio), because our input guard only redacts
  pattern-based data (CHALLENGES).
- Use a multilingual embedding and injection classifier if colleagues
  write in other languages.
- Add access control on documents, a freshness and re-index process, and
  per-answer logging with user feedback.
- Run a shadow phase where colleagues see answers next to their own work
  before the assistant answers on its own.

## 9. Limitations of this evaluation

- 16 questions; one wrong decision would move decision accuracy by 0.06.
- Answer relevance is literal term coverage: a correct paraphrase scores
  lower and a wrong answer containing the terms scores higher.
- LLM faithfulness is one reviewer's manual judgement on one run. The LLM
  is not bit-for-bit reproducible.
- Run time: about 2 minutes for both modes on a laptop (LLM about 5–9 s
  per answered question).
