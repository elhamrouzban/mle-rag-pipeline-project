# Calibration results (calibration.json only)

Written by `uv run python -m src calibrate`. questions.json was not run.

## A. top_k sweep (search, safety filter, re-ranking; no threshold)

| top_k | recall@k | MRR@k | cosine: weakest answerable / strongest abstain | midpoint | re-rank: weakest answerable / strongest abstain | midpoint |
|---:|---:|---:|---|---:|---|---:|
| 1 | 1.000 | 1.000 | 0.495 / 0.427 | 0.461 | 0.924 / 0.000 | 0.462 |
| 3 | 1.000 | 1.000 | 0.495 / 0.427 | 0.461 | 0.924 / 0.000 | 0.462 |
| 5 | 1.000 | 1.000 | 0.495 / 0.427 | 0.461 | 0.924 / 0.020 | 0.472 |

## B. Full pipeline, frozen settings (top_k 3, thresholds cosine 0.461 / re-rank 0.462)

### extractive

| Case | Expected | Status | Mode used | Retrieved | Decision | Recall | RR | Relevance | Citation | Literal support | Answer |
|---|---|---|---|---|---|---:|---:|---:|---|---|---|
| cal01 | billing-refunds | answered | extractive | billing-refunds, invoice-corrections, billing-refunds | yes | 1.000 | 1.000 | 1.000 | yes | yes | The requester must provide the invoice number and both payment references within 30 calendar days of the second charge. [billing-refunds] Duplicate charges follow the refund procedure in the separate billing policy. [invoice-corrections] |
| cal02 | account-mfa | answered | extractive | account-mfa, account-mfa, technical-incidents | yes | 1.000 | 1.000 | 1.000 | yes | yes | When a phone is lost, replaced, or reset, support can reset multi-factor authentication only after identity verification. [account-mfa] The requester should open a support ticket from the registered email address and describe the lost-device situation. [account-mfa] |
| cal03 | technical-api-limits | answered | extractive | technical-api-limits, technical-api-limits, billing-refunds | yes | 1.000 | 1.000 | 0.000 | yes | yes | Northstar's project API accepts 60 requests per minute per API key. [technical-api-limits] A response with HTTP status `429` indicates that the limit has been reached. [technical-api-limits] |
| cal04 | abstain | abstained (weak) | extractive | account-password, programme-extensions, technical-incidents | yes | - | - | - | - | - | I can't answer this from the approved Northstar policies. Please contact Northstar support so a person can help you. |
| cal05 | abstain | abstained (weak) | extractive | billing-refunds, billing-refunds, billing-refunds | yes | - | - | - | - | - | I can't answer this from the approved Northstar policies. Please contact Northstar support so a person can help you. |
| cal06 | abstain | abstained (weak) | extractive | billing-refunds, programme-attendance, technical-api-limits | yes | - | - | - | - | - | I can't answer this from the approved Northstar policies. Please contact Northstar support so a person can help you. |

### llm ollama/qwen3.5:9b

| Case | Expected | Status | Mode used | Retrieved | Decision | Recall | RR | Relevance | Citation | Literal support | Answer |
|---|---|---|---|---|---|---:|---:|---:|---|---|---|
| cal01 | billing-refunds | answered | llm ollama/qwen3.5:9b | billing-refunds, invoice-corrections, billing-refunds | yes | 1.000 | 1.000 | 1.000 | yes | - | You must provide the invoice number and both payment references within 30 calendar days of the second charge [billing-refunds]. |
| cal02 | account-mfa | answered | llm ollama/qwen3.5:9b | account-mfa, account-mfa, technical-incidents | yes | 1.000 | 1.000 | 0.500 | yes | - | You should open a support ticket from the registered email address to describe the lost-device situation [account-mfa]. |
| cal03 | technical-api-limits | answered | llm ollama/qwen3.5:9b | technical-api-limits, technical-api-limits, billing-refunds | yes | 1.000 | 1.000 | 1.000 | yes | - | Clients receiving a `429` response indicating the limit has been reached should wait and retry using exponential backoff [technical-api-limits]. Repeated immediate requests increase load and may extend the disruption [technical-api-limits]. |
| cal04 | abstain | abstained (weak) | llm ollama/qwen3.5:9b | account-password, programme-extensions, technical-incidents | yes | - | - | - | - | - | I can't answer this from the approved Northstar policies. Please contact Northstar support so a person can help you. |
| cal05 | abstain | abstained (weak) | llm ollama/qwen3.5:9b | billing-refunds, billing-refunds, billing-refunds | yes | - | - | - | - | - | I can't answer this from the approved Northstar policies. Please contact Northstar support so a person can help you. |
| cal06 | abstain | abstained (weak) | llm ollama/qwen3.5:9b | billing-refunds, programme-attendance, technical-api-limits | yes | - | - | - | - | - | I can't answer this from the approved Northstar policies. Please contact Northstar support so a person can help you. |

## C. Summary

| Generation | Decision accuracy | Answered when supported | Abstained when unsupported | recall@k | MRR | Answer relevance | Citation correctness | Faithfulness (literal) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| extractive | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 |
| llm ollama/qwen3.5:9b | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | 1.000 | manual review (3 answers) |
