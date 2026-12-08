"""
failure_modes.py
-------------------------------------
Finer analysis of WHY generated queries are wrong (input for a failure-mode
analysis). Reads the labels in semantic-eval/ (it does not change any label).

Each wrong query is first put in the same top-level category as Table tab:errors
(make_tables.py):
    invalid    fails the verifyta check (syntax / grounding / type)
    strength   same operator, logically stronger or weaker than a gold query
    operator   temporal operator used by no gold query of the scenario
    formula    same operator as some gold query, formula unrelated to all of them
    other      could not be parsed for Z3

and then into a sub-mode. For the sub-modes each wrong query is aligned with
the gold query it most likely targets: the gold it is stronger/weaker than, or
otherwise the gold sharing the most identifiers with it.

Writes exports/failure_modes.json and prints the tables.

Usage (from uppaal-grounded/):  python failure_modes.py
"""
import os
import re
import json
import glob
from collections import Counter, defaultdict

import z3

from semantic_check import Vocabulary, Translator, parse_property, ParseError

HERE = os.path.dirname(os.path.abspath(__file__))


def form(s):
    if "-->" in s:
        return "-->"
    m = re.match(r"\s*(A\s*\[\s*\]|E\s*<\s*>|A\s*<\s*>|E\s*\[\s*\])", s)
    return m.group(1).replace(" ", "") if m else "?"


def idents(ast, out=None):
    """identifiers in an AST (locations as Process.Location, variables, constants)."""
    out = set() if out is None else out
    if isinstance(ast, tuple):
        if ast[0] in ("id", "idx"):
            out.add(ast[1])
        for x in ast[1:]:
            idents(x, out)
    elif isinstance(ast, list):
        for x in ast:
            idents(x, out)
    return out


def is_location(name, vocab):
    if "." not in name:
        return False
    p, l = name.split(".", 1)
    return l in vocab.locations.get(p, [])


def is_constant(name, vocab):
    return name in getattr(vocab, "consts", {})


def top_imply(ast):
    """(a, b) if the formula is `a imply b` at top level, else None."""
    if isinstance(ast, tuple) and len(ast) == 4 and ast[1] == "imply":
        return ast[2], ast[3]
    return None


def equiv(tr, f, g):
    try:
        return tr.valid(f == g)
    except (ParseError, z3.Z3Exception):
        return False


def main():
    rows = []  # one per wrong query
    for f in sorted(glob.glob(os.path.join(HERE, "semantic-eval", "semantic_eval_scenario_*.json"))):
        d = json.load(open(f))
        sid = d["scenario_id"]
        sc = json.load(open(os.path.join(HERE, "dataset", f"{sid}.json")))
        vocab = Vocabulary(os.path.join(HERE, "dataset", sc["uppaal_model"]))
        tr = Translator(vocab)
        gold = []
        for g in d["gold_properties"]:
            op, asts = parse_property(g["text"])
            gold.append({"text": g["text"], "op": op, "asts": asts, "ids": idents(asts),
                         "z3": [tr.formula(a) for a in asts]})
        gold_ops = {g["op"] for g in gold}

        for me in d["model_evaluations"]:
            llm = f"{me['model']['provider']}::{me['model']['model']}"
            for p in me["properties"]:
                if p["label"] != "wrong":
                    continue
                r = {"scenario": sid, "llm": llm, "text": p["text"], "source": p["label_source"]}
                rows.append(r)
                if p["syntax_status"] != "valid":
                    r["category"], r["mode"] = "invalid", p["syntax_status"]
                    continue
                rels = p.get("relations")
                if not rels:
                    r["category"], r["mode"] = "other", "not parsed"
                    continue
                op, asts = parse_property(p["text"])
                ids = idents(asts)
                fz = [tr.formula(a) for a in asts]

                # align with a gold query
                sw = [i for i, x in enumerate(rels) if x in ("stronger", "weaker")]
                if sw:
                    gi = sw[0]
                else:
                    gi = max(range(len(gold)),
                             key=lambda i: (len(ids & gold[i]["ids"]) / max(1, len(ids | gold[i]["ids"])),
                                            gold[i]["op"] == op))
                g = gold[gi]
                r["gold"] = g["text"]
                overlap = len(ids & g["ids"]) / max(1, len(ids | g["ids"]))
                r["overlap"] = round(overlap, 2)

                if sw:
                    r["category"] = "strength"
                    rel = rels[gi]
                    if ids < g["ids"]:
                        r["mode"] = f"{rel}: omits elements of the gold"
                    elif ids > g["ids"]:
                        r["mode"] = f"{rel}: adds elements to the gold"
                    elif ids == g["ids"]:
                        r["mode"] = f"{rel}: same elements, different bound/connective"
                    else:
                        r["mode"] = f"{rel}: different elements"
                    continue

                if op not in gold_ops:
                    r["category"] = "operator"
                    r["mode"] = f"{g['op']} written as {op}"
                    continue

                r["category"] = "formula"
                # reversed direction: A[] (b imply a) for gold A[] (a imply b), or q --> p for p --> q
                reversed_ = False
                if op == g["op"] == "-->":
                    reversed_ = equiv(tr, fz[0], g["z3"][1]) and equiv(tr, fz[1], g["z3"][0])
                elif op == g["op"] and top_imply(g["asts"][0]):
                    a, b = top_imply(g["asts"][0])
                    reversed_ = equiv(tr, fz[0], z3.Implies(tr.formula(b), tr.formula(a)))
                only_gen = {i for i in ids - g["ids"] if not is_constant(i, vocab)}
                only_gold = {i for i in g["ids"] - ids if not is_constant(i, vocab)}
                loc = lambda xs: xs and all(is_location(i, vocab) for i in xs)
                var = lambda xs: xs and not any(is_location(i, vocab) for i in xs)
                if reversed_:
                    r["mode"] = "reversed direction (converse of the gold)"
                elif op != g["op"]:
                    r["mode"] = f"{g['op']} written as {op}"
                elif (loc(only_gen) and var(only_gold)) or (var(only_gen) and loc(only_gold)):
                    r["mode"] = "variable/flag instead of location (or vice versa)"
                elif not (ids & g["ids"]):
                    r["mode"] = "no element in common with the gold"
                elif ids == g["ids"]:
                    r["mode"] = "same elements, different logic"
                else:
                    r["mode"] = "partly different elements (wrong location/variable)"

    # ---------------- failure modes relative to the targeted gold query
    for r in rows:
        c, m = r["category"], r["mode"]
        if c == "invalid":
            r["failure"] = {"syntax": "F1 syntax error", "grounding": "F2 grounding error",
                            "type": "F3 type error"}[m]
        elif c == "operator" or " written as " in m:
            r["failure"] = "F4 wrong temporal operator"
        elif c == "strength":
            r["failure"] = "F5 stronger or weaker than the requirement"
        elif c == "formula":
            r["failure"] = "F6 wrong state formula"
        else:
            r["failure"] = "F7 not analysed"
    by_fail = Counter(r["failure"] for r in rows)
    fail_modes = defaultdict(Counter)
    for r in rows:
        fail_modes[r["failure"]][r["mode"]] += 1
    fail_llm = defaultdict(Counter)
    for r in rows:
        fail_llm[r["llm"]][r["failure"]] += 1

    # ---------------- report
    by_cat = Counter(r["category"] for r in rows)
    by_mode = defaultdict(Counter)
    for r in rows:
        by_mode[r["category"]][r["mode"]] += 1
    rule = Counter(r["category"] for r in rows if r["source"].startswith("policy"))

    total = len(rows)
    print(f"wrong queries: {total}\n")
    for cat in ("invalid", "operator", "strength", "formula", "other"):
        n = by_cat[cat]
        print(f"{cat:<10} {n:>4}  ({100 * n / total:.1f}% of wrong)")
        for m, k in by_mode[cat].most_common():
            print(f"    {k:>4}  {100 * k / n:5.1f}%  {m}")
    print("\nlabelled wrong by the strict-equivalence rule, per category:", dict(rule))
    print("\n=== failure modes (relative to the targeted gold query) ===")
    for fm in sorted(by_fail):
        n = by_fail[fm]
        print(f"{fm:<45} {n:>4}  ({100 * n / total:.1f}%)")
        for m, k in fail_modes[fm].most_common():
            print(f"    {k:>4}  {100 * k / n:5.1f}%  {m}")

    examples = defaultdict(list)
    for r in rows:
        key = f"{r['failure']} | {r['mode']}"
        if len(examples[key]) < 3:
            examples[key].append({k: r[k] for k in ("scenario", "llm", "text", "gold") if k in r})

    out = {"total_wrong": total,
           "categories": {c: {"count": by_cat[c], "modes": dict(by_mode[c].most_common())}
                          for c in ("invalid", "operator", "strength", "formula", "other")},
           "strict_rule_by_category": dict(rule),
           "failure_modes": {fm: {"count": by_fail[fm], "modes": dict(fail_modes[fm].most_common())}
                             for fm in sorted(by_fail)},
           "failure_modes_per_llm": {k: dict(v) for k, v in sorted(fail_llm.items())},
           "per_llm": {llm: dict(Counter(r["category"] for r in rows if r["llm"] == llm))
                       for llm in sorted({r["llm"] for r in rows})},
           "examples": examples,
           "queries": rows}
    path = os.path.join(HERE, "exports", "failure_modes.json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print("\nSaved →", path)


if __name__ == "__main__":
    main()
