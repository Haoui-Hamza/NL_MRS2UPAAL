"""
generate_properties.py
-------------------------------------

Generate UPPAAL verification properties grounded in a given UPPAAL model.

Input:
    dataset/scenario_XXX.json   (prompt, robots, constraints, "uppaal_model")
    dataset/scenario_XXX.xml    (UPPAAL model; <queries> are stripped
                                 before sending so references don't leak)

Output:
    outputs/scenario_XXX_properties.json

Differences from ../multi_llm_property_generator.py:
    - same input (scenario + gold constraints), PLUS the UPPAAL model
    - the prompt asks for properties that use the model's real names
    - scenarios without a model are skipped

Same LLM clients, retries and resume behaviour as the original script.
"""

import os
import re
import sys
import json
import argparse
from typing import Dict, List, Any

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from multi_llm_property_generator import LLMClient, clean_lines  # noqa: E402

try:  # API keys from NL2UPPAAL/.env (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"), override=True)  # .env wins over shell
except ImportError:
    pass

# Prompts include the UPPAAL model (up to ~7k tokens): give local Ollama models
# a context large enough to hold prompt + reasoning, and time to produce it.
os.environ.setdefault("OLLAMA_NUM_CTX", "16384")
os.environ.setdefault("OLLAMA_TIMEOUT", "3600")


# ==========================================
# PROPERTY GENERATION PROMPT (GROUNDED)
# ==========================================
# Same rules as ../multi_llm_property_generator.py; rules 10-11 (robot names
# only) are replaced by grounding in the UPPAAL model, which is appended.
PROPERTY_PROMPT = """
You are a robotics formal verification expert.
Convert ONLY the constraints below into correct UPPAAL temporal logic properties
for the UPPAAL timed-automata model given below.

STRICT RULES (CRITICAL):
1. Allowed UPPAAL operators:
   - A[]      (invariant / safety)
   - E<>      (exists eventually)
   - A<>      (always eventually)
   - imply    (logical implication)
   - -->      (leads-to: “whenever p holds, q eventually becomes true”)
2. DO NOT use invalid patterns such as:
   - A[] (p imply <> q)
   - A[] (p imply E<> q)
   - A[] (<> p)
   - nested quantifiers inside another modality
   - ‘<>’ without a path quantifier (E<> or A<>)
3. If expressing a response / follow-up pattern (“whenever p happens, q must eventually happen”), use ONLY:
       p --> q
4. If expressing a precedence / prerequisite pattern (“q can only happen after p”, “q requires p first”, “q must not happen before p”), use:
       A[] (q imply p)
5. Use `p --> q` only when the intent is eventual follow-up from p to q, not just a prerequisite for q.
6. Use `A[] (q imply p)` only when the intent is that q is forbidden unless p already holds, not that q must eventually follow p.
7. If expressing an eventual condition independent from a trigger, use:
       A<> q     or     E<> q
8. Common keyword guidance:
    - use `p --> q` for: after, once, then, eventually, followed by, leads to
    - use `A[] (q imply p)` for: only after, cannot before, requires first, only once done
    - if wording is ambiguous, prefer the form that matches the literal constraint and do not strengthen it unnecessarily
9. Examples (names are illustrative; use the names from the model below):
     - Constraint: "Once RobotA.detected_fire, RobotB must eventually evacuate"
         Property: RobotA.detected_fire --> RobotB.evacuating
     - Constraint: "RobotB may enter Zone2 only after RobotA finished scanning"
         Property: A[] (RobotB.in_zone2 imply RobotA.scanning_done)
     - Constraint: "RobotC must eventually reach the charging station"
         Property: A<> RobotC.at_charging_station
     - Constraint: "RobotB must not pick up the package before RobotA unlocks storage"
         Property: A[] (RobotB.carrying_package imply RobotA.storage_unlocked)
10. GROUNDING IN THE MODEL (CRITICAL):
    - Refer to locations as Process.Location, exactly as named in the model (case-sensitive).
    - Refer to local variables and clocks as Process.variable, and to global variables/constants by their name.
    - Use ONLY processes, locations, variables, clocks and constants declared in the model.
    - Prefer named constants from the model over raw numbers when one exists.
    - DON’T invent states, clocks, variables, guards, or conditions not present in the model or the constraints.
11. Write one property per constraint.
12. Output ONLY plain UPPAAL properties, one per line.
13. NO markdown, NO bullets, NO comments, NO English explanations.

Robots:
{robots}

Scenario:
{scenario}

Constraints:
{constraints}

UPPAAL model:
{model}

Write ONLY valid UPPAAL properties below (one per line):

"""


# ==========================================
# LOAD MODEL (WITHOUT REFERENCE QUERIES)
# ==========================================
def load_model_text(path: str) -> str:
    xml = open(path, encoding="utf-8").read()
    return re.sub(r"\s*<queries>.*?</queries>", "", xml, flags=re.S)


# ==========================================
# PROCESS ONE SCENARIO
# ==========================================
def process_scenario(llm: LLMClient, scenario: Dict[str, Any], model_text: str):

    prompt = PROPERTY_PROMPT.format(
        robots=", ".join(scenario["robots"]),
        scenario=scenario["prompt"],
        constraints="\n".join(scenario["constraints"]),
        model=model_text
    )

    p_text, p_time, p_tokens, _ = llm.call(prompt)
    # reasoning models served by Ollama (deepseek-r1, qwen) prepend <think>...</think>
    p_text = re.sub(r"<think>.*?</think>", "", p_text or "", flags=re.S)

    return {
        "provider": llm.provider,
        "model": llm.model,
        "reasoning_effort": llm.reasoning_effort,
        "properties": clean_lines(p_text),
        "timing": p_time,
        "tokens": p_tokens
    }


# ==========================================
# MAIN EXECUTION LOOP
# ==========================================
def generate_properties(folder: str, models: List[Dict[str, str]],
                        output_folder="outputs", start=0, end=None):

    os.makedirs(output_folder, exist_ok=True)

    scenario_files = sorted([f for f in os.listdir(folder) if f.endswith(".json")])
    scenario_files = scenario_files[start:end]

    for file in scenario_files:
        scenario = json.load(open(os.path.join(folder, file)))

        if not scenario.get("uppaal_model"):
            print(f"\n=== Scenario {file} === SKIP (no UPPAAL model)")
            continue

        print(f"\n=== Scenario {file} ===")
        model_text = load_model_text(os.path.join(folder, scenario["uppaal_model"]))

        out_path = os.path.join(output_folder, f"{scenario['id']}_properties.json")

        # resume checkpoint
        if os.path.exists(out_path):
            scenario_result = json.load(open(out_path))
        else:
            scenario_result = {"id": scenario["id"], "results": []}

        done = {(r["provider"], r["model"]) for r in scenario_result["results"]}

        for config in models:
            key = (config["provider"], config["model"])

            if key in done:
                print(f"  → SKIP {config['provider']} / {config['model']}")
                continue

            print(f"  → RUN  {config['provider']} / {config['model']}")

            llm = LLMClient(config["provider"], config["model"],
                            reasoning_effort=config.get("reasoning_effort"))
            result = process_scenario(llm, scenario, model_text)

            # LLMClient.call returns "" after its retries fail (bad key, rate
            # limit, ...). Don't save it, or the resume check would skip this
            # LLM for this scenario on every later run.
            if not result["properties"]:
                print("    NOT saved (empty output / API failure); will retry on next run")
                continue

            scenario_result["results"].append(result)

            json.dump(scenario_result, open(out_path, "w"), indent=2)
            print(f"    Saved → {out_path}")


# ==========================================
# CLI
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="dataset")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--output_folder", type=str, default="outputs")
    parser.add_argument("--provider", type=str, default=None,
                        help="Run only models from this provider")
    parser.add_argument("--model", type=str, default=None,
                        help="Run only the specified model name")
    args = parser.parse_args()

    MODELS = [
        {"provider": "openai", "model": "gpt-5.1"},
        {"provider": "openai", "model": "gpt-5-mini"},
        {"provider": "openai", "model": "gpt-5-nano"},
        {"provider": "openai", "model": "gpt-4o"},

        {"provider": "anthropic", "model": "claude-sonnet-4-5-20250929"},
        {"provider": "anthropic", "model": "claude-haiku-4-5-20251001"},

        {"provider": "xai", "model": "grok-4.7",   # replaces grok-code-fast-1, retired by xAI
         "reasoning_effort": "low"},          # "none" is not accepted by grok-4.7
        {"provider": "xai", "model": "grok-3-mini"},

        {"provider": "deepseek", "model": "deepseek-reasoner"},

        {"provider": "google", "model": "gemini-2.5-flash"},  # replaces gemini-2.0-flash, retired by Google
        {"provider": "google", "model": "gemini-2.5-pro"},
        {"provider": "ollama", "model": "deepseek-r1:14b"},

        # TUNI Aviary server (AVIARY_API_KEY in ../.env)
        {"provider": "aviary", "model": "Qwen3.8-27B-AIC",
         "reasoning_effort": "none"},   # thinking off (on/off only on this server)
    ]

    if args.provider:
        MODELS = [m for m in MODELS if m["provider"] == args.provider]
    if args.model:
        MODELS = [m for m in MODELS if m["model"] == args.model]

    if not MODELS:
        raise ValueError("No models matched the provided --provider/--model filters.")

    generate_properties(
        folder=args.folder,
        models=MODELS,
        output_folder=args.output_folder,
        start=args.start,
        end=args.end
    )
