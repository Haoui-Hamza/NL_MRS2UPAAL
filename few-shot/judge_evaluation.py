"""
judge_evaluation.py
-------------------------------------

judge evaluation for the properties that semantic_check.py could not decide
automatically (items without a label in semantic-eval/label_overrides.json).

The gold `reference_properties` are treated as ground truth. For each pending
property the judge (claude-opus-5-5) receives the scenario's UPPAAL model,
constraints and gold properties, and decides whether the property is
equivalent to one of the gold properties.

Output:
    semantic-eval/judge_evaluation.json
        one verdict per (scenario, property): equivalent / not_equivalent,
        gold_index, confidence (high / low) and a short reason.

semantic_check.py then applies HIGH-confidence verdicts as labels; LOW-confidence
verdicts (and refusals / failures) stay unlabelled in label_overrides.json, with
the judge's suggestion attached. Manual labels always win over the judge.

Resumable: properties already judged are skipped.

Usage:
    python judge_evaluation.py                 # judge all pending items
    python judge_evaluation.py --limit 10      # try on a few first
    python semantic_check.py            # apply the verdicts
"""

import os
import re
import json
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import anthropic

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"), override=True)
except ImportError:
    pass

JUDGE_MODEL = "claude-opus-5-5"
EFFORT = "medium"

SYSTEM = """You are an expert in UPPAAL timed automata and its query language (TCTL subset).
You judge whether a generated UPPAAL property is semantically equivalent to one of the
gold reference properties of a scenario.

The gold properties are the ground truth: never question or correct them. Your only job is
to decide whether the generated property expresses exactly the same requirement as one of them.

STRICT EQUIVALENCE: the generated property is equivalent only if it has the same temporal
operator (A[], E<>, A<>, E[] and --> are not interchangeable) and its state conditions are
logically equivalent to the gold's AS FORMULAS. The model only tells you what the names
mean (which process a location belongs to, constant values, variable types and declared
ranges). Equivalence must NOT rely on how the model behaves: not on which values a variable
actually takes, which locations are reachable, which processes move together, or a flag or
counter that the model happens to set when entering a location. Different syntax for the same
logic (parentheses, &&/and, ||/or, !/not, imply, rewriting with negation, abs(), arithmetic
on constants) is equivalent.

NOT equivalent: a stronger or weaker property (extra or missing locations, conditions or
bounds, < instead of <=, == instead of <=, a different constant), a different operator, a
different location or variable even if it coincides in this model's behaviour, a property
that expresses a different requirement, or one that combines several gold properties.

Confidence: "high" when it is clear whether the formulas are logically equivalent; "low" when
you are unsure (e.g. you cannot tell what a name denotes from the model text)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["equivalent", "not_equivalent"]},
        "gold_index": {"type": "integer",
                       "description": "index of the equivalent gold property, or -1 if not equivalent"},
        "confidence": {"type": "string", "enum": ["high", "low"]},
        "reason": {"type": "string", "description": "one or two sentences"},
    },
    "required": ["verdict", "gold_index", "confidence", "reason"],
    "additionalProperties": False,
}


def norm(text):
    return " ".join(text.split())


def load_model_text(path):
    xml = open(path, encoding="utf-8").read()
    return re.sub(r"\s*<queries>.*?</queries>", "", xml, flags=re.S)


def scenario_block(item, model_text):
    gold = "\n".join(f"  [{g['index']}] {g['text']}" for g in item["gold_properties"])
    constraints = "\n".join(f"  - {c}" for c in item["constraints"])
    return (f"Scenario: {item['scenario_id']}\n\nConstraints:\n{constraints}\n\n"
            f"Gold properties (ground truth):\n{gold}\n\nUPPAAL model:\n{model_text}")


def judge(client, item, model_text):
    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=4000,
        system=SYSTEM,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{
            "role": "user",
            "content": [
                # same for every property of the scenario: cached
                {"type": "text", "text": scenario_block(item, model_text),
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": f"Generated property to judge:\n  {item['property']}"},
            ],
        }],
    )
    if response.stop_reason == "refusal":
        return {"verdict": None, "error": "refusal"}
    if response.stop_reason == "max_tokens":
        return {"verdict": None, "error": "max_tokens"}
    text = next(b.text for b in response.content if b.type == "text")
    out = json.loads(text)
    n_gold = len(item["gold_properties"])
    if out["verdict"] == "equivalent" and not (0 <= out["gold_index"] < n_gold):
        out["confidence"] = "low"  # inconsistent answer: send to a human
        out["reason"] += f" [judge returned invalid gold_index {out['gold_index']}]"
    if out["verdict"] == "not_equivalent":
        out["gold_index"] = -1
    u = response.usage
    out["usage"] = {"input": u.input_tokens, "output": u.output_tokens,
                    "cache_read": u.cache_read_input_tokens or 0,
                    "cache_write": u.cache_creation_input_tokens or 0}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--eval_folder", default="semantic-eval")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    review = json.load(open(os.path.join(args.eval_folder, "label_overrides.json")))
    out_path = os.path.join(args.eval_folder, "judge_evaluation.json")
    store = json.load(open(out_path)) if os.path.exists(out_path) else {
        "judge_model": JUDGE_MODEL, "effort": EFFORT, "system_prompt": SYSTEM, "verdicts": []}
    done = {(v["scenario_id"], v["property"]) for v in store["verdicts"] if v.get("verdict")}
    store["verdicts"] = [v for v in store["verdicts"] if v.get("verdict")]  # retry failures

    todo = [it for it in review["items"]
            if it["label"] not in ("correct", "wrong")
            and (it["scenario_id"], norm(it["property"])) not in done]
    # group by scenario so each scenario's prefix is cached once
    todo.sort(key=lambda it: it["scenario_id"])
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} item(s) to judge with {JUDGE_MODEL} (effort {EFFORT})")

    models = {}
    for it in todo:
        if it["scenario_id"] not in models:
            sc = json.load(open(os.path.join(args.dataset, f"{it['scenario_id']}.json")))
            models[it["scenario_id"]] = load_model_text(os.path.join(args.dataset, sc["uppaal_model"]))

    client = anthropic.Anthropic(max_retries=4)
    lock = threading.Lock()

    def save():
        store["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        json.dump(store, open(out_path, "w"), indent=2, ensure_ascii=False)

    def work(it):
        try:
            res = judge(client, it, models[it["scenario_id"]])
        except (anthropic.APIError, json.JSONDecodeError, StopIteration) as e:
            res = {"verdict": None, "error": f"{type(e).__name__}: {e}"[:300]}
        return it, res

    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(work, it) for it in todo]):
            it, res = fut.result()
            with lock:
                store["verdicts"].append({"scenario_id": it["scenario_id"],
                                          "property": norm(it["property"]), **res})
                n += 1
                if n % 20 == 0 or n == len(todo):
                    save()
                    print(f"  {n}/{len(todo)}")
    save()

    v = store["verdicts"]
    tot = {k: sum(1 for x in v if x.get("usage")) and sum(x["usage"][k] for x in v if x.get("usage"))
           for k in ("input", "output", "cache_read", "cache_write")}
    print(f"\nverdicts: {sum(x.get('verdict') == 'equivalent' for x in v)} equivalent, "
          f"{sum(x.get('verdict') == 'not_equivalent' for x in v)} not equivalent, "
          f"{sum(x.get('confidence') == 'low' for x in v)} low confidence, "
          f"{sum(not x.get('verdict') for x in v)} failed")
    print(f"tokens: {tot}")
    print(f"Saved → {out_path}\nNext: python semantic_check.py")


if __name__ == "__main__":
    main()
