#!/usr/bin/env bash
# Runs the generation for all 12 models in parallel (logs in pipeline_benchmarks_grounded/logs).
cd "$(dirname "$0")"
OUT=pipeline_benchmarks_grounded
mkdir -p $OUT/logs
while read -r prov model; do
  .venv/bin/python benchmark_pipeline_grounded.py --provider "$prov" --model "$model" --output $OUT \
    > "$OUT/logs/${prov}_${model}.log" 2>&1 &
done <<'LIST'
openai gpt-5.1
openai gpt-5-mini
openai gpt-5-nano
openai gpt-4o
anthropic claude-sonnet-5-5
anthropic claude-haiku-4-5-20251001
xai grok-4.20-0309-reasoning
xai grok-3-mini
deepseek deepseek-reasoner
google gemini-2.5-flash
google gemini-2.5-pro
aviary Qwen3.8-27B-AIC
LIST
wait
echo "ALL DONE"
