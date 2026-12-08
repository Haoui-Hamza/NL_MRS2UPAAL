| LLM | generated | valid % | correct | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| xai::grok-4.20-0309-reasoning | 163 | 100.0 | 110 | 67.5 | 67.5 | 67.5 |
| aviary::qwen3.8-27b-aic | 163 | 100.0 | 109 | 66.9 | 66.9 | 66.9 |
| google::gemini-2.5-pro | 163 | 100.0 | 107 | 65.6 | 65.6 | 65.6 |
| deepseek::deepseek-reasoner | 163 | 99.4 | 106 | 65.0 | 65.0 | 65.0 |
| google::gemini-2.5-flash | 163 | 99.4 | 105 | 64.4 | 64.4 | 64.4 |
| anthropic::claude-sonnet-5-5 | 163 | 100.0 | 104 | 63.8 | 63.8 | 63.8 |
| xai::grok-3-mini | 163 | 99.4 | 103 | 63.2 | 63.2 | 63.2 |
| openai::gpt-5.1 | 163 | 99.4 | 99 | 60.7 | 60.7 | 60.7 |
| openai::gpt-5-mini | 163 | 97.5 | 99 | 60.7 | 60.7 | 60.7 |
| openai::gpt-4o | 163 | 97.5 | 95 | 58.3 | 58.3 | 58.3 |
| anthropic::claude-haiku-4-5-20251001 | 163 | 95.1 | 89 | 54.6 | 54.6 | 54.6 |
| openai::gpt-5-nano | 163 | 87.1 | 67 | 41.1 | 41.1 | 41.1 |
| **TOTAL** | 1956 | 97.9 | 1193 | 61.0 | 61.0 | 61.0 |

Labels decided per step:

| LLM | syntax → wrong | Z3 → correct | Claude review → correct | Claude review → wrong | sum |
|---|---:|---:|---:|---:|---:|
| xai::grok-4.20-0309-reasoning | 0 | 110 | 0 | 53 | 163 |
| aviary::qwen3.8-27b-aic | 0 | 109 | 0 | 54 | 163 |
| google::gemini-2.5-pro | 0 | 107 | 0 | 56 | 163 |
| deepseek::deepseek-reasoner | 1 | 106 | 0 | 56 | 163 |
| google::gemini-2.5-flash | 1 | 104 | 1 | 57 | 163 |
| anthropic::claude-sonnet-5-5 | 0 | 104 | 0 | 59 | 163 |
| xai::grok-3-mini | 1 | 102 | 1 | 59 | 163 |
| openai::gpt-5.1 | 1 | 98 | 1 | 63 | 163 |
| openai::gpt-5-mini | 4 | 99 | 0 | 60 | 163 |
| openai::gpt-4o | 4 | 95 | 0 | 64 | 163 |
| anthropic::claude-haiku-4-5-20251001 | 8 | 89 | 0 | 66 | 163 |
| openai::gpt-5-nano | 21 | 67 | 0 | 75 | 163 |
| TOTAL | 41 | 1190 | 3 | 722 | 1956 |
