#!/usr/bin/env python3
"""
label_queries.py
-------------------------------------

Labels every generated UPPAAL query of the grounded benchmark
(pipeline_benchmarks_grounded/) as `correct` or `wrong` against the gold
`reference_properties`, with the procedure of the reference implementation in
/home/user/Desktop/Projects/NL2UPPAAL/uppaal-grounded/:

  Step 1  syntax   verifyta type-check through the UPPAAL MCP (check_syntax: compile,
                   accept at "Verifying formula", kill). Failure classes as in
                   check_properties.py: syntax / grounding / type.   -> wrong (syntax)
  Step 2  Z3       strict equivalence with the gold query of the query's own constraint; reuses
                   semantic_check.py (Vocabulary, parse_property, Translator, relation)
                   UNCHANGED.                                         -> correct (z3)
  Step 3  judge    llm_judge.py UNCHANGED (claude-opus-5-5, effort medium, SYSTEM
                   prompt verbatim, structured JSON), once per (scenario, query text).

Applying the judge (strict-equivalence rule):
  high `equivalent`, valid gold_index                     -> correct (judge)
  high `not_equivalent`                                   -> wrong   (judge)
  low confidence / refusal / failure / invalid gold_index -> wrong   (strict-equivalence rule)
  `equivalent` relying on model behaviour                 -> wrong   (strict-equivalence rule)
     * Z3 parsed both queries and proved the formulas are NOT equivalent: any
       equivalence must then come from the model's behaviour (in the reference
       labels, all 85 such verdicts were overridden to wrong by this rule);
     * Z3 could not parse the query: the judge's reason is checked for behaviour
       arguments (transitions/edges, a flag or variable being set, reachability,
       processes moving together, values a variable never takes, ...).

Outputs (labels/):
  label_eval_scenario_XXX.json   per scenario: constraints, gold, per LLM the labelled queries
  llm_judge.json                 judge verdicts (resumable cache)
  summary.json, summary.md       per-LLM metrics and step counts

Usage:
  python label_queries.py --judge-limit 10   # steps 1-2 + judge only 10 new items (preview)
  python label_queries.py                    # judge all remaining items, then label
  python label_queries.py --skip-judge       # steps 1-2 only (judge items left pending)
"""

import argparse
import json
import os
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = "/home/user/Desktop/Projects/NL2UPPAAL/uppaal-grounded"
sys.path.insert(0, REF_DIR)
sys.path.insert(0, HERE)

import z3  # noqa: E402
import anthropic  # noqa: E402
import semantic_check as sc  # noqa: E402  (reference: Z3 step)
import llm_judge as lj  # noqa: E402  (reference: judge; loads NL2UPPAAL/.env -> ANTHROPIC_API_KEY)
from uppaal_mcp_checker import UppaalMCPChecker, setup_workspace  # noqa: E402

DATASET = os.path.join(HERE, "dataset")
BENCH = os.path.join(HERE, "pipeline_benchmarks_grounded")
OUT = os.path.join(HERE, "labels")

SRC_SYNTAX, SRC_Z3, SRC_JUDGE, SRC_RULE = "syntax", "z3", "judge", "strict-equivalence rule"
SRC_REVIEW = "claude_review"  # step 3 done by the Claude Code agent (labels/claude_review.json)

# Behaviour arguments in a judge reason (used only when Z3 could not parse the query).
BEHAVIOUR = re.compile(
    r"transition|\bedges?\b|outgoing|incoming|\benter(s|ed|ing)?\b|on entry|"
    r"\b(is|are|gets?|being) (only )?(set|reset|assigned|updated|incremented|decremented)\b|"
    r"\bset (to|on|when|only)\b|\bupdate[sd]?\b|reachab|\breach(es|ed)?\b|never takes|only takes|"
    r"never (exceeds|reaches|becomes)|always (moves?|together|in sync)|move together|in lockstep|"
    r"synchroni[sz]|in this model|the model (ensures|guarantees)|by construction|initiali[sz]ed|"
    r"invariant of the model|coincide|happens to",
    re.I,
)


def norm(text):
    return " ".join((text or "").split())


# ==========================================
# STEP 1: SYNTAX THROUGH THE UPPAAL MCP
# ==========================================
def classify_mcp(res):
    """Map an MCP check_syntax result to (status, error) like check_properties.py."""
    if res.get("status") == "ok" and res.get("queries_ok") is True:
        return "valid", None
    errors = [e.get("message", "").strip() for e in res.get("errors", []) if e.get("severity", "error") == "error"]
    msg = "; ".join(e for e in errors if e) or res.get("message") or "verifyta produced no result"
    if res.get("model_ok") is False:
        return "type", "MODEL does not compile: " + msg
    if any(e.startswith("syntax error") for e in errors):
        return "syntax", msg
    if any(e.startswith("Unknown identifier") or e.startswith("has no member named") for e in errors):
        return "grounding", msg
    return "type", msg


class SyntaxStep:
    def __init__(self):
        self.chk = UppaalMCPChecker()
        self.cache = {}

    def check(self, model_name, text):
        key = (model_name, norm(text))
        if key not in self.cache:
            if not norm(text):
                self.cache[key] = ("syntax", "empty query (no query generated)")
            else:
                self.cache[key] = classify_mcp(self.chk.check_syntax(model_name, norm(text)))
        return self.cache[key]

    def close(self):
        self.chk.close()


# ==========================================
# INPUTS
# ==========================================
def load_inputs():
    """scenario_id -> {scenario, model_name, model_path, llms: {key: [(index, text)]}}"""
    data = {}
    for f in sorted(os.listdir(BENCH)):
        if not f.endswith("_pipeline.json"):
            continue
        bench = json.load(open(os.path.join(BENCH, f)))
        sid = bench["id"]
        scen = json.load(open(os.path.join(DATASET, f"{sid}.json")))
        llms = {}
        for e in bench["results"]:
            key = f"{e['provider']}::{e['model']}"
            qs = []
            for r in sorted(e["results"], key=lambda r: r.get("constraint_index", 0)):
                q = (r.get("validation") or {}).get("query")
                if q is None:
                    q = ((r.get("generation") or {}).get("uppaal_result") or {}).get("query", "")
                qs.append((r.get("constraint_index"), q or ""))
            llms[key] = qs
        data[sid] = {
            "scenario": scen,
            "model_name": os.path.splitext(scen["uppaal_model"])[0],
            "model_path": os.path.join(DATASET, scen["uppaal_model"]),
            "llms": llms,
        }
    return data


# ==========================================
# STEP 3: JUDGE (reference llm_judge.judge, resumable store)
# ==========================================
def run_judge(items, limit, workers):
    path = os.path.join(OUT, "llm_judge.json")
    store = json.load(open(path)) if os.path.exists(path) else {
        "judge_model": lj.JUDGE_MODEL, "effort": lj.EFFORT, "system_prompt": lj.SYSTEM, "verdicts": []}
    assert store["system_prompt"] == lj.SYSTEM, "judge cache was produced with a different SYSTEM prompt"
    store["verdicts"] = [v for v in store["verdicts"] if v.get("verdict")]  # retry failures
    done = {(v["scenario_id"], v["property"]) for v in store["verdicts"]}
    todo = sorted((it for it in items if (it["scenario_id"], it["property"]) not in done),
                  key=lambda it: (it["scenario_id"], it["property"]))
    if limit is not None:
        todo = todo[:limit]
    print(f"\n[judge] {len(items)} unique items need the judge, {len(done & {(i['scenario_id'], i['property']) for i in items})} "
          f"already judged, {len(todo)} to judge now with {lj.JUDGE_MODEL} (effort {lj.EFFORT})")
    if not todo:
        return store

    models = {}
    for it in todo:
        if it["scenario_id"] not in models:
            models[it["scenario_id"]] = lj.load_model_text(it["model_path"])

    client = anthropic.Anthropic(max_retries=4)
    lock = threading.Lock()
    new = []

    def save():
        store["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tmp = path + ".tmp"
        json.dump(store, open(tmp, "w"), indent=2, ensure_ascii=False)
        os.replace(tmp, path)

    def work(it):
        try:
            res = lj.judge(client, it, models[it["scenario_id"]])
        except (anthropic.APIError, json.JSONDecodeError, StopIteration) as e:
            res = {"verdict": None, "error": f"{type(e).__name__}: {e}"[:300]}
        return it, res

    n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(work, it) for it in todo]):
            it, res = fut.result()
            with lock:
                rec = {"scenario_id": it["scenario_id"], "property": it["property"], **res}
                store["verdicts"].append(rec)
                new.append(rec)
                n += 1
                if n % 10 == 0 or n == len(todo):
                    save()
                    print(f"  {n}/{len(todo)}")
    save()

    tok = {k: sum(v["usage"][k] for v in new if v.get("usage")) for k in ("input", "output", "cache_read", "cache_write")}
    print(f"[judge] this run: {sum(v.get('verdict') == 'equivalent' for v in new)} equivalent, "
          f"{sum(v.get('verdict') == 'not_equivalent' for v in new)} not equivalent, "
          f"{sum(v.get('confidence') == 'low' for v in new)} low confidence, {sum(not v.get('verdict') for v in new)} failed")
    print(f"[judge] tokens this run: {tok}")
    store["_last_run"] = new
    return store


# ==========================================
# MAIN
# ==========================================
def main():
    global BENCH, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-limit", type=int, default=None, help="judge at most N new items this run")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--input", default=BENCH, help="folder with *_pipeline.json (default pipeline_benchmarks_grounded)")
    ap.add_argument("--output", default=OUT, help="labels folder (default labels)")
    ap.add_argument("--reuse-review", action="append", default=[],
                    help="extra claude_review.json whose verdicts are reused for identical (scenario, query) items")
    ap.add_argument("--use-api-judge", action="store_true",
                    help="step 3 with the API judge even if <output>/claude_review.json exists")
    args = ap.parse_args()
    BENCH, OUT = os.path.abspath(args.input), os.path.abspath(args.output)
    os.makedirs(OUT, exist_ok=True)

    print(f"Prepared {setup_workspace(DATASET)} models (without <queries>) in the UPPAAL MCP workspace")
    data = load_inputs()
    syn = SyntaxStep()

    # ---------- gold must compile and parse (ground truth: report, never fix)
    bad = []
    for sid, d in data.items():
        for i, g in enumerate(d["scenario"]["reference_properties"]):
            st, err = syn.check(d["model_name"], g)
            if st != "valid":
                bad.append(f"{sid} gold[{i}] {g!r}: {st}: {err}")
    if bad:
        syn.close()
        print("STOP: gold queries that do not compile:\n  " + "\n  ".join(bad))
        sys.exit(2)
    print(f"Gold: all {sum(len(d['scenario']['reference_properties']) for d in data.values())} gold queries compile")

    # ---------- steps 1 + 2
    records = {}      # sid -> llm -> [rec]
    judge_items = {}  # (sid, norm text) -> item
    for sid, d in data.items():
        scen = d["scenario"]
        tr = sc.Translator(sc.Vocabulary(d["model_path"]))
        gold = []
        for g in scen["reference_properties"]:
            form, asts = sc.parse_property(g)  # gold must parse: raises otherwise
            gold.append((form, [tr.formula(a) for a in asts]))
        gold_list = [{"index": i, "text": g} for i, g in enumerate(scen["reference_properties"])]
        records[sid] = {}
        for llm, queries in d["llms"].items():
            recs = []
            for idx, text in queries:
                status, error = syn.check(d["model_name"], text)
                rec = {"index": idx, "text": text, "syntax_status": status, "syntax_error": error,
                       "relations": None, "label": "", "label_source": None, "gold_index": None}
                if status != "valid":
                    rec.update(label="wrong", label_source=SRC_SYNTAX)
                else:
                    try:
                        form, asts = sc.parse_property(text)
                        gen = (form, [tr.formula(a) for a in asts])
                        rec["relations"] = [sc.relation(tr, gen, g) for g in gold]
                    except (sc.ParseError, z3.Z3Exception, KeyError, ZeroDivisionError) as e:
                        rec["analysis_error"] = str(e)
                    rels = rec["relations"]
                    # strict pairing: a query is correct only if it is equivalent to the reference
                    # query of ITS OWN constraint (constraints[i] <-> reference_properties[i])
                    if rels and idx is not None and rels[idx] == "equivalent":
                        rec.update(label="correct", label_source=SRC_Z3, gold_index=idx)
                    else:
                        judge_items.setdefault((sid, norm(text)), {
                            "scenario_id": sid, "constraints": scen["constraints"],
                            "gold_properties": gold_list, "property": norm(text),
                            "model_path": d["model_path"]})
                recs.append(rec)
            records[sid][llm] = recs
    syn.close()
    n_gen = sum(len(r) for s in records.values() for r in s.values())
    print(f"Steps 1-2: {n_gen} generated queries; {len(judge_items)} unique (scenario, query) items need the judge")

    # ---------- step 3
    review_path = os.path.join(OUT, "claude_review.json")
    review = {}
    review_files = [f for f in args.reuse_review + [review_path] if os.path.exists(f)]
    if review_files and not args.use_api_judge:
        for f in review_files:  # later files win; this folder's own review last
            review.update({(v["scenario_id"], v["property"]): v for v in json.load(open(f))["verdicts"]})
        args.skip_judge = True
        missing = [k for k in judge_items if k not in review]
        print(f"Step 3: using {len(review)} Claude Code review verdicts from {review_files}; "
              f"{len(missing)} items have no verdict yet (left pending)")
        json.dump([judge_items[k] | {"model_path": None, "constraints": None} for k in missing],
                  open(os.path.join(OUT, "review_pending.json"), "w"), indent=1)
    if args.skip_judge:
        store = json.load(open(os.path.join(OUT, "llm_judge.json"))) if os.path.exists(os.path.join(OUT, "llm_judge.json")) else {"verdicts": []}
    else:
        store = run_judge(list(judge_items.values()), args.judge_limit, args.workers)
    last_run = store.pop("_last_run", [])
    verdicts = {(v["scenario_id"], v["property"]): v for v in store["verdicts"]}

    # ---------- apply verdicts
    for sid, per_llm in records.items():
        for llm, recs in per_llm.items():
            for rec in recs:
                if rec["label"]:
                    continue
                rv = review.get((sid, norm(rec["text"])))
                if rv is not None:
                    rec["claude_review"] = {k: rv.get(k) for k in ("verdict", "gold_index", "reason")}
                    if rv["verdict"] == "correct" and rv["gold_index"] == rec["index"]:
                        rec.update(label="correct", label_source=SRC_REVIEW, gold_index=rv["gold_index"])
                    else:
                        rec.update(label="wrong", label_source=SRC_REVIEW)
                    continue
                jv = verdicts.get((sid, norm(rec["text"])))
                if jv is None:
                    rec["label_source"] = "pending (not judged yet)"
                    continue
                rec["llm_judge"] = {k: jv.get(k) for k in ("verdict", "gold_index", "confidence", "reason")}
                if not jv.get("verdict"):
                    rec["llm_judge"]["error"] = jv.get("error")
                    rec.update(label="wrong", label_source=SRC_RULE, label_note="judge refusal / failure")
                elif jv["confidence"] != "high":
                    rec.update(label="wrong", label_source=SRC_RULE,
                               label_note="low-confidence verdict (or invalid gold_index)")
                elif jv["verdict"] == "not_equivalent":
                    rec.update(label="wrong", label_source=SRC_JUDGE)
                elif rec["relations"] is not None:
                    rec.update(label="wrong", label_source=SRC_RULE,
                               label_note="judge says equivalent, but Z3 proves the formulas are not equivalent: "
                                          "equivalence only through model behaviour")
                elif BEHAVIOUR.search(jv.get("reason") or ""):
                    rec.update(label="wrong", label_source=SRC_RULE,
                               label_note="judge's equivalence argument relies on model behaviour")
                else:
                    rec.update(label="correct", label_source=SRC_JUDGE, gold_index=jv["gold_index"])

    # ---------- outputs + metrics
    totals = defaultdict(lambda: defaultdict(int))
    for sid, per_llm in records.items():
        scen = data[sid]["scenario"]
        n_gold = len(scen["reference_properties"])
        evals = []
        for llm, recs in per_llm.items():
            covered = sorted({r["gold_index"] for r in recs if r["label"] == "correct"})
            t = totals[llm]
            t["generated"] += len(recs)
            t["valid"] += sum(r["syntax_status"] == "valid" for r in recs)
            t["correct"] += sum(r["label"] == "correct" for r in recs)
            t["wrong"] += sum(r["label"] == "wrong" for r in recs)
            t["pending"] += sum(r["label"] == "" for r in recs)
            t["syntax_wrong"] += sum(r["label_source"] == SRC_SYNTAX for r in recs)
            t["z3_correct"] += sum(r["label_source"] == SRC_Z3 for r in recs)
            t["judge_correct"] += sum(r["label_source"] == SRC_JUDGE and r["label"] == "correct" for r in recs)
            t["judge_wrong"] += sum(r["label_source"] == SRC_JUDGE and r["label"] == "wrong" for r in recs)
            t["rule_wrong"] += sum(r["label_source"] == SRC_RULE for r in recs)
            t["review_correct"] += sum(r["label_source"] == SRC_REVIEW and r["label"] == "correct" for r in recs)
            t["review_wrong"] += sum(r["label_source"] == SRC_REVIEW and r["label"] == "wrong" for r in recs)
            t["gold_total"] += n_gold
            t["gold_covered"] += len(covered)
            evals.append({"llm": llm, "queries": recs, "gold_covered": covered})
        json.dump({
            "evaluation": ("syntax (verifyta via UPPAAL MCP) + strict equivalence (Z3) + "
                           + ("review by the Claude Code agent (claude-opus-5-5) against the gold queries, strict equivalence"
                              if review else f"expert judge ({lj.JUDGE_MODEL}, effort {lj.EFFORT}) with the strict-equivalence rule")),
            "evaluation_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scenario_id": sid, "uppaal_model": scen["uppaal_model"],
            "constraints": scen["constraints"],
            "gold_queries": [{"index": i, "text": g} for i, g in enumerate(scen["reference_properties"])],
            "llm_evaluations": evals,
        }, open(os.path.join(OUT, f"label_eval_{sid}.json"), "w"), indent=2, ensure_ascii=False)

    def metrics(t):
        p = t["correct"] / t["generated"] if t["generated"] else 0.0
        r = t["gold_covered"] / t["gold_total"] if t["gold_total"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        steps = (t["syntax_wrong"] + t["z3_correct"] + t["judge_correct"] + t["judge_wrong"] + t["rule_wrong"]
                 + t["review_correct"] + t["review_wrong"])
        return {"validity": 100 * t["valid"] / t["generated"] if t["generated"] else 0.0,
                "precision": 100 * p, "recall": 100 * r, "f1": 100 * f1,
                "step_counts_sum": steps, "step_counts_complete": steps == t["generated"]}

    rows = sorted(({"llm": k, **dict(t), **metrics(t)} for k, t in totals.items()), key=lambda r: -r["f1"])
    tot = defaultdict(int)
    for t in totals.values():
        for k, v in t.items():
            tot[k] += v
    total_row = {"llm": "TOTAL", **dict(tot), **metrics(tot)}
    pending = tot["pending"]
    json.dump({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "complete": pending == 0,
        "judge": {"model": lj.JUDGE_MODEL, "effort": lj.EFFORT},
        "definitions": {
            "validity": "queries passing step 1 / generated",
            "precision": "correct / generated",
            "recall": "gold queries matched by the correct query of their own constraint / total gold (equals precision under strict pairing)",
            "f1": "harmonic mean of precision and recall",
            "step_counts": "syntax_wrong + z3_correct + judge_correct + judge_wrong + rule_wrong = generated",
        },
        "rankings": rows, "total": total_row,
    }, open(os.path.join(OUT, "summary.json"), "w"), indent=2)

    md = ["| LLM | generated | valid % | correct | precision | recall | F1 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows + [total_row]:
        name = f"**{r['llm']}**" if r["llm"] == "TOTAL" else r["llm"]
        md.append(f"| {name} | {r['generated']} | {r['validity']:.1f} | {r['correct']} | "
                  f"{r['precision']:.1f} | {r['recall']:.1f} | {r['f1']:.1f} |")
    md += ["", "Labels decided per step:", "",
           "| LLM | syntax → wrong | Z3 → correct | Claude review → correct | Claude review → wrong | sum |",
           "|---|---:|---:|---:|---:|---:|"]
    for r in rows + [total_row]:
        md.append(f"| {r['llm']} | {r['syntax_wrong']} | {r['z3_correct']} | "
                  f"{r['review_correct'] + r['judge_correct']} | {r['review_wrong'] + r['judge_wrong'] + r['rule_wrong']} | "
                  f"{r['step_counts_sum']} |")
    if pending:
        md += ["", f"**Incomplete:** {pending} queries are still waiting for the judge; metrics are provisional."]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(md) + "\n")

    print("\n" + "\n".join(md))
    if last_run:
        print("\n[judge] verdicts of this run:")
        for v in last_run:
            print(f"  - {v['scenario_id']} | {v['property']}\n      -> {v.get('verdict')} gold={v.get('gold_index')} "
                  f"conf={v.get('confidence')} | {(v.get('reason') or v.get('error') or '')[:220]}")


if __name__ == "__main__":
    main()
