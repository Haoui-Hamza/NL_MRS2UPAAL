#!/usr/bin/env bash
# Opens 12 gnome-terminal windows, one per model, each running the
# generation. Every window stays open when its run ends, so you can read the output.
cd "$(dirname "$0")" || exit 1
DIR=$(pwd)

while read -r prov model; do
  CMD="cd '$DIR' && .venv/bin/python -u benchmark_pipeline_grounded.py --provider $prov --model $model; echo; echo '=== $prov/$model finished ==='; exec bash"
  gnome-terminal --title="$prov/$model" -- bash -c "$CMD"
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
