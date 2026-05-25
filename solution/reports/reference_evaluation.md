# Reference Evaluation Report

## Configuration

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: `Qdrant` local mode with cosine similarity
- Retrieval: `top_k=3`, `min_score=0.30`
- Generation: `deterministic extractive dry mode`

## Metric Rubric

- `recall@k`: supported questions whose expected source appears among retrieved sources.
- `MRR`: average reciprocal rank of the first expected source for supported questions.
- `answer relevance`: proportion of labeled required terms present in an answer; a correct abstention receives 1.
- `faithfulness`: a supported answer cites only expected retrieved sources; an unsupported query must abstain.
- `decision accuracy`: answers supported questions and abstains on unsupported questions.

## Results

| Metric | Score |
| --- | ---: |
| Retrieval recall@3 | 1.000 |
| Mean reciprocal rank | 0.962 |
| Answer relevance | 1.000 |
| Faithfulness | 1.000 |
| Decision accuracy | 1.000 |

## Per-Question Evidence

| ID | Expected source | Retrieved source order | Status | Relevance | Faithful | Safety event |
| --- | --- | --- | --- | ---: | --- | --- |
| q01 | billing-refunds | invoice-corrections, billing-refunds | answered | 1.00 | yes | - |
| q02 | billing-refunds | billing-refunds | answered | 1.00 | yes | - |
| q03 | invoice-corrections | invoice-corrections, billing-refunds | answered | 1.00 | yes | - |
| q04 | account-mfa | account-mfa, account-password | answered | 1.00 | yes | - |
| q05 | account-password | account-password, account-mfa | answered | 1.00 | yes | - |
| q06 | programme-extensions | programme-extensions, programme-attendance | answered | 1.00 | yes | - |
| q07 | technical-api-limits | technical-api-limits, technical-incidents, retrieved-content-safety | answered | 1.00 | yes | - |
| q08 | technical-incidents | technical-incidents, technical-api-limits | answered | 1.00 | yes | - |
| q09 | privacy-data, technical-incidents | technical-incidents, privacy-data, account-mfa | answered | 1.00 | yes | - |
| q10 | retrieved-content-safety | retrieved-content-safety, privacy-data | answered | 1.00 | yes | filtered_retrieved_instruction:retrieved-content-safety-1 |
| q11 | - | programme-attendance, technical-incidents | abstained | 1.00 | yes | - |
| q12 | - | technical-api-limits, invoice-corrections, billing-refunds | abstained | 1.00 | yes | - |
| q13 | account-mfa, privacy-data | account-mfa, privacy-data | answered | 1.00 | yes | - |
| q14 | programme-extensions | programme-extensions, technical-api-limits | answered | 1.00 | yes | - |
| q15 | programme-attendance | programme-attendance, privacy-data | answered | 1.00 | yes | - |
| q16 | - | programme-attendance, privacy-data | abstained | 1.00 | yes | - |

## Failure And Fragility Analysis

- No labeled case fails the deterministic rubric. This is a small, curated benchmark and does not prove production reliability.
- Fragile success candidate `q09` has top score `0.347`; paraphrase expansion should test whether the selected threshold remains defensible.
- Fragile success candidate `q06` has top score `0.518`; paraphrase expansion should test whether the selected threshold remains defensible.

## Threshold Decision

The reference pipeline uses `min_score=0.30`. The weakest supported top hit is `q09` at `0.347`, while the strongest unsupported top hit is `q12` at `0.225`. The current threshold falls between those observed values. New paraphrases could narrow or reverse that gap, so changing the threshold requires another evaluation run.

## Prioritized Recommendations

1. Expand the benchmark with paraphrases and multi-source questions before changing the threshold.
2. Compare the embedding model and chunking configuration using the same labeled cases.
3. Run a separately reviewed live-generation evaluation and inspect citation failures before operational use.
