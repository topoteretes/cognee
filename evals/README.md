# Evaluations

Cognee's published technical evaluation reports live in this folder. The code, prompts,
configurations and run artifacts behind each report are in
[`cognee/eval_framework/`](../cognee/eval_framework/README.md), so every result can be
inspected and rerun. Each report is also kept next to its code as
`cognee/eval_framework/<benchmark>/REPORT.md`; when a report is revised, update both copies.

| Benchmark | Report | Headline result | Code and artifacts |
| --- | --- | --- | --- |
| [LoCoMo](https://github.com/snap-research/locomo) (long-term conversational memory) | [`locomo/REPORT.md`](locomo/REPORT.md) | **~91%** of 1,762 evaluated questions correct (90.7% and 91.3% in two runs) | [`cognee/eval_framework/locomo/`](../cognee/eval_framework/locomo/README.md) |
| [BEAM](https://github.com/mohammadtavakoli78/BEAM) (long-context conversational memory) | [`beam/REPORT.md`](beam/REPORT.md) | **0.79** on the primary 100K run; **0.67** in an exploratory 10M run | [`cognee/eval_framework/beam/`](../cognee/eval_framework/beam/) |

Both evaluations use the same memory components, with benchmark-specific data formatting,
answer prompts and retrieval configuration. Each report describes its methodology, scope,
grading rules, limitations and rerun commands; read those sections before comparing the
scores with other systems.

The previous 24-question HotpotQA evaluation suite is retained for historical reference
under [`old/hotpot_qa_24_2025/`](old/hotpot_qa_24_2025/README.md). It is archived and is no
longer the current Cognee benchmark.
