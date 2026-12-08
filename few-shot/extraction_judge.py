"""
extraction_judge.py
-------------------------------------
Expert judge (claude-opus-5-5) for the CONSTRAINT EXTRACTION evaluation against
the current reference constraints (dataset/scenario_XXX.json, 163 in total).

The original extraction labels in ../human-eval-extraction-after-better-prompt/
were made against an earlier reference set (157 constraints). Six scenarios have
changed since (001, 002, 009, 011, 017, 025); their extracted constraints are
relabelled here. For the other 34 scenarios the reference constraints are
unchanged and the existing labels are kept.

For each (scenario, LLM) the judge receives the mission description, the
reference constraints (ground truth) and the LLM's extracted constraints, and
returns for every extracted constraint
    label: correct | inferred | hallucination
    reference_indices: the reference constraint(s) it expresses (correct only)
    confidence: high | low, and a short reason
plus the list of reference constraints fully covered by the extracted set
(missing = the others).

Output: extraction-eval/extraction_judge.json  (resumable)

Usage (from uppaal-grounded/):
    python extraction_judge.py --limit 10            # trial on the changed scenarios
    python extraction_judge.py                       # all changed scenarios
    python extraction_judge.py --validate 001 005 ...# judge UNCHANGED scenarios too,
                                                     # to measure agreement with the
                                                     # existing labels
"""
import os
import json
import glob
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

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS_DIR = os.path.join(HERE, "..", "human-eval-extraction-after-better-prompt")
OUT = os.path.join(HERE, "extraction-eval", "extraction_judge.json")
CHANGED = ["scenario_001", "scenario_002", "scenario_009", "scenario_011", "scenario_017", "scenario_025"]
EXCLUDE = {"deepseek-r1-14b"}

JUDGE_MODEL = "claude-opus-5-5"
EFFORT = "medium"

SYSTEM = """You are an expert in requirements engineering for multi-robot missions. You
evaluate the output of a constraint-extraction step: an LLM read a natural-language
mission description and listed the atomic constraints (requirements) it contains.

You receive the mission description, the REFERENCE constraints (the ground truth: never
question or correct them) and the LLM's extracted constraints. Label every extracted
constraint with exactly one of:

- correct: it expresses a reference constraint (or the share of a reference constraint
  that concerns one robot, when the reference covers several robots), with the same
  agents, condition, action and values. Wording may differ. List the reference
  constraint(s) it expresses in reference_indices.
- inferred: it is consistent with the mission description but is not one of the
  reference constraints, e.g. a restatement of the described workflow or behaviour,
  or a reasonable implicit requirement. It neither matches a reference constraint nor
  contradicts or distorts the description.
- hallucination: it is not supported by the description or distorts it: a wrong or
  invented agent, condition, value, timing or ordering, a dropped or added qualifier
  that changes the meaning (e.g. "after SampleRover1 finishes" when the description
  requires both rovers), or a requirement that contradicts the description.

Duplicates: if an extracted constraint repeats a reference constraint (or share) that an
EARLIER extracted constraint in the list already expresses, label the repeat "inferred"
(only the first occurrence is "correct"), and say so in the reason.

Then list in covered_references the indices of the reference constraints that are FULLY
expressed by the correct constraints (one constraint, or several together, e.g. one per
robot). A reference constraint that is only partly expressed is not covered.

Confidence: "high" when the label is clear, "low" when it is borderline."""

SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "label": {"type": "string", "enum": ["correct", "inferred", "hallucination"]},
                    "reference_indices": {"type": "array", "items": {"type": "integer"}},
                    "confidence": {"type": "string", "enum": ["high", "low"]},
                    "reason": {"type": "string"},
                },
                "required": ["index", "label", "reference_indices", "confidence", "reason"],
                "additionalProperties": False,
            },
        },
        "covered_references": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["labels", "covered_references"],
    "additionalProperties": False,
}


def items_for(scenarios):
    items = []
    for sid in scenarios:
        path = os.path.join(LABELS_DIR, f"{sid}_evaluation.json")
        old = json.load(open(path))["scenarios"][0]
        ref = json.load(open(os.path.join(HERE, "dataset", f"{sid}.json")))
        for me in old["model_evaluations"]:
            if me["model"]["model"] in EXCLUDE:
                continue
            items.append({
                "scenario_id": sid,
                "llm": f"{me['model']['provider']}::{me['model']['model']}",
                "description": ref["prompt"],
                "references": ref["constraints"],
                "extracted": [c["text"] for c in me["llm_output"]["constraints"]],
                "old_labels": [c.get("label") for c in me["llm_output"]["constraints"]],
            })
    return items


def judge(client, it):
    refs = "\n".join(f"  [{i}] {c}" for i, c in enumerate(it["references"]))
    ext = "\n".join(f"  [{i}] {c}" for i, c in enumerate(it["extracted"]))
    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "text", "text": f"Mission description:\n{it['description']}\n\n"
                                     f"Reference constraints (ground truth):\n{refs}",
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": f"Extracted constraints to label:\n{ext}"},
        ]}],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        return {"error": response.stop_reason}
    out = json.loads(next(b.text for b in response.content if b.type == "text"))
    n_ext, n_ref = len(it["extracted"]), len(it["references"])
    got = sorted(l["index"] for l in out["labels"])
    if got != list(range(n_ext)):
        return {"error": f"labels cover indices {got}, expected 0..{n_ext - 1}"}
    out["labels"].sort(key=lambda l: l["index"])
    for l in out["labels"]:
        l["reference_indices"] = [i for i in l["reference_indices"] if 0 <= i < n_ref] \
            if l["label"] == "correct" else []
    out["covered_references"] = sorted({i for i in out["covered_references"] if 0 <= i < n_ref})
    out["missing"] = [i for i in range(n_ref) if i not in out["covered_references"]]
    u = response.usage
    out["usage"] = {"input": u.input_tokens, "output": u.output_tokens,
                    "cache_read": u.cache_read_input_tokens or 0,
                    "cache_write": u.cache_creation_input_tokens or 0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--validate", nargs="*", default=[],
                    help="unchanged scenario numbers to judge as well (agreement check)")
    args = ap.parse_args()

    scenarios = CHANGED + [f"scenario_{n.zfill(3)}" for n in args.validate]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    store = json.load(open(OUT)) if os.path.exists(OUT) else {
        "judge_model": JUDGE_MODEL, "effort": EFFORT, "system_prompt": SYSTEM,
        "changed_scenarios": CHANGED, "results": []}
    store["results"] = [r for r in store["results"] if "labels" in r]  # retry failures
    done = {(r["scenario_id"], r["llm"]) for r in store["results"]}
    todo = [it for it in items_for(scenarios) if (it["scenario_id"], it["llm"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} (scenario, LLM) item(s) to judge with {JUDGE_MODEL}")

    client = anthropic.Anthropic(max_retries=4)
    lock = threading.Lock()

    def save():
        store["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        json.dump(store, open(OUT, "w"), indent=2, ensure_ascii=False)

    def work(it):
        try:
            return it, judge(client, it)
        except (anthropic.APIError, json.JSONDecodeError, StopIteration) as e:
            return it, {"error": f"{type(e).__name__}: {e}"[:300]}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, fut in enumerate(as_completed([pool.submit(work, it) for it in todo]), 1):
            it, res = fut.result()
            with lock:
                store["results"].append({k: it[k] for k in ("scenario_id", "llm", "references",
                                                            "extracted", "old_labels")} | res)
                if n % 10 == 0 or n == len(todo):
                    save()
                    print(f"  {n}/{len(todo)}")
    save()
    fails = [r for r in store["results"] if "labels" not in r]
    usage = {k: sum(r.get("usage", {}).get(k, 0) for r in store["results"])
             for k in ("input", "output", "cache_read", "cache_write")}
    print(f"judged {len(store['results']) - len(fails)}, failed {len(fails)}; tokens {usage}")
    print("Saved →", OUT)


if __name__ == "__main__":
    main()
