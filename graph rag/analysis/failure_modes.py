"""Failure-mode counts for the queries labelled wrong (labels/label_eval_*.json).

F1 invalid      : failed step 1 (verifyta via MCP), split by the checker's status
                  grounding (undeclared name; split: local name without process prefix / other) | syntax | type
F2 wrong operator: valid, but the temporal operator (A[], E<>, A<>, E[], -->) differs from the
                   constraint's gold query
F3 stronger/weaker: same operator, Z3 proves gen => gold or gold => gen (not both); split by the
                   elements (process.location, variables, constants, literals) of gen vs gold:
                   omit (gen elements subset of gold, or fewer comparisons on the same elements),
                   add (superset), partly different (neither); same elements are split into
                   bound changed (comparison operator), connective changed (&& vs ||),
                   condition moved across -->, operator precedence (UPPAAL `not` binds weaker than &&)
F4 wrong state formula: same operator, Z3: no implication either way
(one query that Z3 cannot parse (abs()) is placed in F3 from the manual review)
"""
import glob, json, re, collections, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KW = {"A", "E", "imply", "not", "and", "or", "deadlock", "true", "false"}

def op(q):
    q = q.strip()
    if "-->" in q: return "-->"
    m = re.match(r"(A\[\]|A<>|E<>|E\[\])", q)
    return m.group(1) if m else "?"

def elems(q):
    q = re.sub(r"^(A\[\]|A<>|E<>|E\[\])", "", q.strip())
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*|\d+", q)
    return {t for t in toks if t not in KW}

CMP = re.compile(r"==|!=|<=|>=|<|>")

def conns(q):
    q = re.sub(r"\band\b", "&&", re.sub(r"\bor\b", "||", q))
    return sorted(re.findall(r"&&|\|\|", q))

def same_elements_kind(g, t):
    cg, ct = CMP.findall(g), CMP.findall(t)
    if len(ct) < len(cg): return "omit part"
    if sorted(cg) != sorted(ct): return "bound changed (comparison operator)"
    if conns(g) != conns(t): return "connective changed (&& vs ||)"
    if "-->" in g: return "condition moved across -->"
    return "operator precedence (not vs &&)"

# query Z3 could not parse (abs); reviewed by hand: adds a location antecedent -> weaker
MANUAL_F3 = {"A[] ((SubDroneA.Inspecting || SubDroneA.WaitingForPartner || SubDroneA.AllSectionsDone) || "
             "(SubDroneB.Inspecting || SubDroneB.WaitingForPartner || SubDroneB.AllSectionsDone)) imply "
             "(abs(posA - posB) <= MAX_RANGE)": ("add conditions/elements", "weaker")}

def local_names(model_path):
    xml = open(model_path).read()
    names = set()
    for tpl in re.findall(r"<template>(.*?)</template>", xml, re.S):
        decl = re.search(r"<declaration>(.*?)</declaration>", tpl, re.S)
        if decl:
            names |= set(re.findall(r"\b(?:int|bool|clock|double)(?:\[[^\]]*\])?\s+([A-Za-z_]\w*)", decl.group(1)))
            names |= set(re.findall(r",\s*([A-Za-z_]\w*)\s*(?:=|;|,)", decl.group(1)))
    return names

cnt = collections.Counter(); per_llm = collections.defaultdict(collections.Counter); ex = collections.defaultdict(list)
total_wrong = 0
for f in sorted(glob.glob(os.path.join(HERE, "labels", "label_eval_*.json"))):
    d = json.load(open(f)); gold = [g["text"] for g in d["gold_queries"]]
    loc = local_names(os.path.join(HERE, "dataset", d["uppaal_model"]))
    for e in d["llm_evaluations"]:
        for q in e["queries"]:
            if q["label"] == "correct": continue
            total_wrong += 1
            g, t = gold[q["index"]], q["text"]
            if q["syntax_status"] != "valid":
                st = q["syntax_status"]
                if st == "grounding":
                    unk = re.findall(r"Unknown identifier: (\w+)", q["syntax_error"] or "")
                    st = "grounding: local name without process prefix" if unk and all(u in loc for u in unk) \
                        else "grounding: other undeclared / wrong member"
                c = ("F1", st)
            elif op(t) != op(g):
                c = ("F2", f"gold {op(g)} -> gen {op(t)}")
            else:
                rels = q.get("relations")
                r = rels[q["index"]] if rels else None
                if " ".join(t.split()) in MANUAL_F3:
                    sub, r = MANUAL_F3[" ".join(t.split())]
                    c = ("F3", f"{sub} ({r})")
                elif r in ("stronger", "weaker"):
                    eg, et = elems(g), elems(t)
                    sub = ("omit part" if et < eg else "add conditions/elements" if et > eg
                           else same_elements_kind(g, t) if et == eg else "partly different elements")
                    c = ("F3", f"{sub} ({r})")
                else:
                    c = ("F4", "no implication either way")
            cnt[c] += 1; per_llm[e["llm"].split("::")[1]][c[0]] += 1
            ex[c].append((d["scenario_id"], g, t))

print("wrong queries:", total_wrong)
for fm in ("F1", "F2", "F3", "F4"):
    sub = {k: v for k, v in cnt.items() if k[0] == fm}
    print(f"\n{fm}: {sum(sub.values())} ({100*sum(sub.values())/total_wrong:.1f}%)")
    for k, v in sorted(sub.items(), key=lambda x: -x[1]):
        print(f"   {v:4}  {k[1]}")
        if "-v" in sys.argv:
            for s, g, t in ex[k][:3]: print(f"          {s}  gold: {g}\n                       gen:  {t}")
print("\nper model:")
for m, c in sorted(per_llm.items(), key=lambda x: sum(x[1].values())):
    print(f"   {m:28} " + "  ".join(f"{k}={c[k]:3}" for k in ("F1","F2","F3","F4")) + f"  total={sum(c.values())}")
