"""
semantic_check.py
-------------------------------------

Semantic evaluation of the generated properties against the gold
`reference_properties` of each scenario.

Each property is split into its temporal form (A[], E<>, A<>, E[], -->) and its
state formula(s). A generated property is compared with each gold property of
the same form by checking, with the Z3 SMT solver, whether the state formulas
imply each other. The UPPAAL model is used only as the vocabulary:

    - each process is in exactly one of its locations
    - int variables keep their declared range (default int16), bools are bools,
      clocks are non-negative reals, constants are replaced by their values
    - `deadlock` is an opaque boolean

This is logical equivalence over the model's names, NOT equivalence over the
states the model reaches (that would make any two A[] properties that both
hold look equivalent).

Relation of a generated property to a gold property:

    equivalent  same form, formulas equivalent         → auto label "correct"
    stronger    same form, generated implies gold       → LLM judge
    weaker      same form, gold implies generated       → LLM judge
    different   other form, or unrelated formulas       → LLM judge

Properties that failed the syntax check (syntax-eval/) are labelled "wrong"
automatically. Properties that Z3 does not decide are labelled by the LLM judge
(llm_judge.py, high-confidence verdicts only), unless a label for them exists in

    semantic-eval/label_overrides.json

which always wins over the judge. Overrides carry a "label_note" saying where
they come from (currently: the strict-equivalence policy). Properties with
neither a judge verdict nor an override are written to the same file with an
empty "label", grouped by (scenario, text) so each is labelled once; fill in
"label" ("correct" / "wrong") and, for correct ones, "gold_index", then re-run.

Outputs:
    semantic-eval/semantic_eval_scenario_XXX.json   per-property results
    semantic-eval/label_overrides.json              overrides of the judge + unlabelled items
    exports/semantic_summary.json                   per-LLM precision / recall / F1

Usage:
    python semantic_check.py
"""

import os
import re
import json
import html
import argparse
from collections import defaultdict
from datetime import datetime, timezone

import z3

SOLVER_TIMEOUT_MS = 5000
INT16 = (-32768, 32767)


# ==========================================
# MODEL VOCABULARY
# ==========================================
class Vocabulary:
    """Names declared in an UPPAAL model."""

    def __init__(self, xml_path: str):
        xml = html.unescape(open(xml_path, encoding="utf-8").read())
        xml = re.sub(r"<queries>.*?</queries>", "", xml, flags=re.S)

        self.consts = {}     # name -> python int/bool
        self.vars = {}       # full name -> ("int", lo, hi) | ("bool",) | ("clock",) | ("array", elem, size)
        self.locations = {}  # process -> [location names]

        global_decl = re.search(r"<nta>\s*(?:<imports>.*?</imports>\s*)?<declaration>(.*?)</declaration>", xml, re.S)
        self._parse_decl(global_decl.group(1) if global_decl else "", prefix="")

        templates = {}
        for t in re.findall(r"<template>(.*?)</template>", xml, re.S):
            name = re.search(r"<name[^>]*>\s*([^<]*?)\s*</name>", t).group(1)
            decl = re.search(r"<declaration>(.*?)</declaration>", t, re.S)
            locs = re.findall(r"<location[^>]*>\s*<name[^>]*>\s*([^<]*?)\s*</name>", t, re.S)
            templates[name] = (decl.group(1) if decl else "", locs)

        system = re.search(r"<system>(.*?)</system>", xml, re.S).group(1)
        system = re.sub(r"//.*", "", system)
        aliases = dict(re.findall(r"([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\(", system))
        listed = re.search(r"\bsystem\s+([^;]*);", system)
        procs = [p.strip() for p in listed.group(1).split(",")] if listed else list(templates)
        for p in procs:
            tmpl = aliases.get(p, p)
            if tmpl not in templates:
                continue
            decl, locs = templates[tmpl]
            self.locations[p] = locs
            self._parse_decl(decl, prefix=p + ".")

    # -------------------------------------------------------------
    def _parse_decl(self, text: str, prefix: str):
        text = re.sub(r"//.*", "", text)
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for stmt in text.split(";"):
            stmt = " ".join(stmt.split())
            if not stmt or "(" in stmt:
                continue  # empty or function
            m = re.match(r"(const\s+)?(?:broadcast\s+|urgent\s+|meta\s+)*"
                         r"(int|bool|clock|chan)\s*(\[\s*([^\],]+)\s*,\s*([^\]]+)\])?\s+(.*)$", stmt)
            if not m:
                continue
            is_const, typ, _, lo, hi, rest = m.groups()
            if typ == "chan":
                continue
            for part in self._split_top(rest):
                dm = re.match(r"([A-Za-z_]\w*)\s*(\[\s*([^\]]+)\])?\s*(=\s*(.*))?$", part.strip())
                if not dm:
                    continue
                name, _, size, _, init = dm.groups()
                full = prefix + name
                if is_const:
                    self.consts[full] = self._eval(init, prefix)
                    if prefix:  # local constants are also visible by bare name inside a property
                        self.consts.setdefault(name, self.consts[full])
                elif size:
                    elem = ("bool",) if typ == "bool" else ("int", *self._range(lo, hi, prefix))
                    self.vars[full] = ("array", elem, self._eval(size, prefix))
                elif typ == "int":
                    self.vars[full] = ("int", *self._range(lo, hi, prefix))
                else:
                    self.vars[full] = (typ,)

    @staticmethod
    def _split_top(s):
        parts, depth, cur = [], 0, ""
        for ch in s:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        parts.append(cur)
        return parts

    def _range(self, lo, hi, prefix):
        if lo is None:
            return INT16
        return self._eval(lo, prefix), self._eval(hi, prefix)

    def _eval(self, expr, prefix):
        """Evaluate a constant expression (initialisers, ranges, sizes)."""
        expr = (expr or "0").strip()
        env = {}
        for k, v in self.consts.items():
            env[k.replace(".", "__")] = v
        for k, v in list(self.consts.items()):
            if prefix and k.startswith(prefix):
                env[k[len(prefix):]] = v
        py = expr.replace("&&", " and ").replace("||", " or ").replace("!", " not ").replace("not =", "!=")
        py = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", py))
        py = py.replace("/", "//")
        return eval(py, {"__builtins__": {}}, env)


# ==========================================
# PROPERTY PARSER
# ==========================================
TOKEN = re.compile(r"\s*(-->|&&|\|\||==|!=|<=|>=|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?|\d+|[()<>!+\-*/%\[\],])")

# binding powers (UPPAAL: textual operators bind weaker than the C ones)
INFIX = {
    "imply": 1, "or": 2, "and": 3,
    "||": 5, "&&": 6,
    "==": 7, "!=": 7,
    "<": 8, "<=": 8, ">": 8, ">=": 8,
    "+": 9, "-": 9,
    "*": 10, "/": 10, "%": 10,
}
PREFIX = {"not": 4, "!": 11, "-": 11}


class ParseError(Exception):
    pass


def tokenize(s):
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise ParseError(f"unexpected text: {s[pos:pos + 15]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


class Parser:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, tok):
        if self.next() != tok:
            raise ParseError(f"expected {tok!r}")

    def expr(self, rbp=0):
        tok = self.next()
        if tok is None:
            raise ParseError("unexpected end")
        if tok in PREFIX:
            left = ("un", tok, self.expr(PREFIX[tok]))
        elif tok == "(":
            left = self.expr()
            self.expect(")")
        elif tok.isdigit():
            left = ("num", int(tok))
        elif re.match(r"[A-Za-z_]", tok):
            left = ("id", tok)
            if self.peek() == "[":
                self.next()
                idx = self.expr()
                self.expect("]")
                left = ("idx", tok, idx)
        else:
            raise ParseError(f"unexpected {tok!r}")
        while True:
            op = self.peek()
            if op not in INFIX or INFIX[op] <= rbp:
                return left
            self.next()
            # imply is right-associative, the rest left-associative
            left = ("bin", op, left, self.expr(INFIX[op] - (1 if op == "imply" else 0)))


def parse_property(text):
    """Return (form, [state formula ASTs])."""
    s = " ".join(text.split())
    m = re.match(r"(A\s*\[\s*\]|E\s*<\s*>|A\s*<\s*>|E\s*\[\s*\])\s*(.*)$", s)
    if m:
        form = re.sub(r"\s", "", m.group(1))
        p = Parser(tokenize(m.group(2)))
        ast = p.expr()
        if p.peek() is not None:
            raise ParseError(f"trailing {p.peek()!r}")
        return form, [ast]
    toks = tokenize(s)
    depth = 0
    for i, tok in enumerate(toks):
        depth += tok in "([" if len(tok) == 1 else 0
        depth -= tok in ")]" if len(tok) == 1 else 0
        if tok == "-->" and depth == 0:
            left, right = Parser(toks[:i]), Parser(toks[i + 1:])
            a, b = left.expr(), right.expr()
            if left.peek() is not None or right.peek() is not None:
                raise ParseError("trailing tokens around -->")
            return "-->", [a, b]
    raise ParseError("no temporal operator")


# ==========================================
# TRANSLATION TO Z3
# ==========================================
class Translator:
    def __init__(self, vocab: Vocabulary):
        self.v = vocab
        self.symbols = {}
        self.domain = []
        self.deadlock = z3.Bool("deadlock")
        for p, locs in vocab.locations.items():
            loc = z3.Int(f"loc__{p}")
            self.symbols[f"loc__{p}"] = loc
            self.domain += [loc >= 0, loc < max(1, len(locs))]

    def var(self, name):
        if name in self.symbols:
            return self.symbols[name]
        kind = self.v.vars[name]
        if kind[0] == "int":
            s = z3.Int(name)
            self.domain += [s >= kind[1], s <= kind[2]]
        elif kind[0] == "bool":
            s = z3.Bool(name)
        elif kind[0] == "clock":
            s = z3.Real(name)
            self.domain.append(s >= 0)
        else:  # array
            elem = z3.BoolSort() if kind[1][0] == "bool" else z3.IntSort()
            s = z3.Array(name, z3.IntSort(), elem)
        self.symbols[name] = s
        return s

    def ident(self, name):
        if name == "deadlock":
            return self.deadlock
        if name in ("true", "false"):
            return z3.BoolVal(name == "true")
        if "." in name:
            proc, member = name.split(".", 1)
            if proc in self.v.locations and member in self.v.locations[proc]:
                return self.symbols[f"loc__{proc}"] == self.v.locations[proc].index(member)
        if name in self.v.consts:
            c = self.v.consts[name]
            return z3.BoolVal(c) if isinstance(c, bool) else z3.IntVal(c)
        if name in self.v.vars:
            return self.var(name)
        raise ParseError(f"unknown name {name!r}")

    @staticmethod
    def as_bool(e):
        return e if z3.is_bool(e) else e != 0

    @staticmethod
    def as_num(e):
        return z3.If(e, 1, 0) if z3.is_bool(e) else e

    def tr(self, ast):
        kind = ast[0]
        if kind == "num":
            return z3.IntVal(ast[1])
        if kind == "id":
            return self.ident(ast[1])
        if kind == "idx":
            arr = self.ident(ast[1])
            return z3.Select(arr, self.as_num(self.tr(ast[2])))
        if kind == "un":
            op, e = ast[1], self.tr(ast[2])
            return -self.as_num(e) if op == "-" else z3.Not(self.as_bool(e))
        op, a, b = ast[1], self.tr(ast[2]), self.tr(ast[3])
        if op in ("imply",):
            return z3.Implies(self.as_bool(a), self.as_bool(b))
        if op in ("or", "||"):
            return z3.Or(self.as_bool(a), self.as_bool(b))
        if op in ("and", "&&"):
            return z3.And(self.as_bool(a), self.as_bool(b))
        if op in ("==", "!="):
            if z3.is_bool(a) and z3.is_bool(b):
                r = a == b
            else:
                r = self.as_num(a) == self.as_num(b)
            return r if op == "==" else z3.Not(r)
        a, b = self.as_num(a), self.as_num(b)
        return {"<": lambda: a < b, "<=": lambda: a <= b, ">": lambda: a > b, ">=": lambda: a >= b,
                "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "/": lambda: a / b, "%": lambda: a % b}[op]()

    def formula(self, ast):
        return self.as_bool(self.tr(ast))

    def valid(self, f):
        """True if f holds for every assignment allowed by the vocabulary."""
        s = z3.Solver()
        s.set("timeout", SOLVER_TIMEOUT_MS)
        s.add(*self.domain)
        s.add(z3.Not(f))
        r = s.check()
        if r == z3.unknown:
            raise ParseError("solver timeout")
        return r == z3.unsat


# ==========================================
# RELATION BETWEEN TWO PROPERTIES
# ==========================================
def relation(tr: Translator, gen, gold):
    """gen, gold: (form, [z3 formulas]). Returns equivalent/stronger/weaker/different."""
    if gen[0] != gold[0]:
        return "different"
    if gen[0] == "-->":
        (p, q), (pg, qg) = gen[1], gold[1]
        # p --> q is stronger than p' --> q' if p' => p and q => q'
        stronger = tr.valid(z3.Implies(pg, p)) and tr.valid(z3.Implies(q, qg))
        weaker = tr.valid(z3.Implies(p, pg)) and tr.valid(z3.Implies(qg, q))
    else:
        (f,), (fg,) = gen[1], gold[1]
        stronger = tr.valid(z3.Implies(f, fg))
        weaker = tr.valid(z3.Implies(fg, f))
    if stronger and weaker:
        return "equivalent"
    return "stronger" if stronger else "weaker" if weaker else "different"


def norm(text):
    return " ".join(text.split())


# ==========================================
# MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--syntax_eval", default="syntax-eval")
    parser.add_argument("--eval_folder", default="semantic-eval")
    parser.add_argument("--exports", default="exports")
    args = parser.parse_args()

    os.makedirs(args.eval_folder, exist_ok=True)
    os.makedirs(args.exports, exist_ok=True)
    review_path = os.path.join(args.eval_folder, "label_overrides.json")

    # override labels: (scenario, text) -> (label, gold_index, label_note)
    manual = {}
    if os.path.exists(review_path):
        for item in json.load(open(review_path))["items"]:
            if item.get("label") in ("correct", "wrong"):
                manual[(item["scenario_id"], norm(item["property"]))] = (
                    item["label"], item.get("gold_index"), item.get("label_note"))

    # LLM-judge verdicts (llm_judge.py): (scenario, text) -> verdict
    judged, judge_model = {}, None
    judge_path = os.path.join(args.eval_folder, "llm_judge.json")
    if os.path.exists(judge_path):
        jd = json.load(open(judge_path))
        judge_model = jd.get("judge_model")
        for v in jd["verdicts"]:
            if v.get("verdict"):
                judged[(v["scenario_id"], norm(v["property"]))] = v

    review_items = {}  # (scenario, text) -> item
    totals = defaultdict(lambda: defaultdict(int))

    for file in sorted(os.listdir(args.syntax_eval)):
        if not file.startswith("syntax_eval_scenario_"):
            continue
        syn = json.load(open(os.path.join(args.syntax_eval, file)))
        sid = syn["scenario_id"]
        scenario = json.load(open(os.path.join(args.dataset, f"{sid}.json")))
        vocab = Vocabulary(os.path.join(args.dataset, scenario["uppaal_model"]))
        tr = Translator(vocab)

        gold = []
        for g in scenario["reference_properties"]:
            form, asts = parse_property(g)
            gold.append((form, [tr.formula(a) for a in asts]))
        gold_list = [{"index": i, "text": g} for i, g in enumerate(scenario["reference_properties"])]

        model_evals = []
        for me in syn["model_evaluations"]:
            key = f"{me['model']['provider']}::{me['model']['model']}"
            props = []
            for p in me["properties"]:
                text = p["text"]
                rec = {"index": p["index"], "text": text, "syntax_status": p["syntax_status"],
                       "relations": None, "label": "", "label_source": None, "gold_index": None}

                if p["syntax_status"] != "valid":
                    rec.update(label="wrong", label_source="auto: fails syntax check")
                else:
                    try:
                        form, asts = parse_property(text)
                        gen = (form, [tr.formula(a) for a in asts])
                        rels = [relation(tr, gen, g) for g in gold]
                        rec["relations"] = rels
                    except (ParseError, z3.Z3Exception, KeyError, ZeroDivisionError) as e:
                        rels = None
                        rec["analysis_error"] = str(e)

                    if rels and "equivalent" in rels:
                        rec.update(label="correct", label_source="auto: equivalent to gold",
                                   gold_index=rels.index("equivalent"))
                    else:
                        k = (sid, norm(text))
                        jv = judged.get(k)
                        if jv:
                            rec["llm_judge"] = {kk: jv[kk] for kk in ("verdict", "gold_index", "confidence", "reason")}
                        if k in manual:
                            rec.update(label=manual[k][0], label_source=manual[k][2] or "manual",
                                       gold_index=manual[k][1])
                        elif jv and jv["confidence"] == "high":
                            eq = jv["verdict"] == "equivalent"
                            rec.update(label="correct" if eq else "wrong",
                                       label_source=f"llm judge ({judge_model})",
                                       gold_index=jv["gold_index"] if eq else None)
                        else:
                            rec["label_source"] = "unlabelled"
                        # build / extend the review item
                        if rels:
                            hint = "; ".join(f"{r} than gold {i}" if r in ("stronger", "weaker")
                                             else f"{r} from gold {i}"
                                             for i, r in enumerate(rels))
                            guess = next((i for i, r in enumerate(rels) if r in ("stronger", "weaker")), None)
                        else:
                            hint = f"could not be analysed automatically ({rec.get('analysis_error')})"
                            guess = None
                        if rec["label_source"].startswith("llm judge"):
                            props.append(rec)
                            continue
                        item = review_items.setdefault(k, {
                            "scenario_id": sid,
                            "constraints": scenario["constraints"],
                            "gold_properties": gold_list,
                            "property": norm(text),
                            "produced_by": [],
                            "automatic_comparison": hint,
                            "label": manual.get(k, ("", None))[0],
                            "gold_index": manual[k][1] if k in manual else guess,
                            "label_note": manual[k][2] if k in manual else None,
                            "llm_judge_suggestion": (f"{jv['verdict']} (gold {jv['gold_index']}, "
                                                     f"{jv['confidence']} confidence): {jv['reason']}")
                                                    if jv else None,
                        })
                        item["produced_by"].append(key)
                props.append(rec)

            # recall: gold properties covered by a correct generated property
            covered = {r["gold_index"] for r in props
                       if r["label"] == "correct" and isinstance(r["gold_index"], int)}
            t = totals[key]
            t["scenarios"] += 1
            t["generated"] += len(props)
            t["correct"] += sum(r["label"] == "correct" for r in props)
            t["wrong"] += sum(r["label"] == "wrong" for r in props)
            t["pending"] += sum(r["label"] == "" for r in props)
            t["auto_correct"] += sum(r["label_source"] == "auto: equivalent to gold" for r in props)
            t["auto_wrong_syntax"] += sum(r["label_source"] == "auto: fails syntax check" for r in props)
            t["judge_correct"] += sum(r["label"] == "correct" and (r["label_source"] or "").startswith("llm judge")
                                      for r in props)
            t["judge_wrong"] += sum(r["label"] == "wrong" and (r["label_source"] or "").startswith("llm judge")
                                    for r in props)
            t["manual"] += sum(r["label_source"] == "manual" for r in props)
            t["policy_wrong"] += sum((r["label_source"] or "").startswith("policy") for r in props)
            t["gold_total"] += len(gold)
            t["gold_covered"] += len(covered)
            model_evals.append({"model": me["model"], "properties": props,
                                "gold_covered": sorted(covered)})

        json.dump({
            "evaluation": "semantics (Z3 equivalence with gold over the model vocabulary + LLM judge + label overrides)",
            "evaluation_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scenario_id": sid,
            "constraints": scenario["constraints"],
            "gold_properties": gold_list,
            "model_evaluations": model_evals,
        }, open(os.path.join(args.eval_folder, f"semantic_eval_{sid}.json"), "w"), indent=2, ensure_ascii=False)

    # ---- label overrides file
    items = sorted(review_items.values(), key=lambda it: (it["scenario_id"], it["property"]))
    for n, it in enumerate(items):
        it["id"] = n
        it["produced_by"] = sorted(set(it["produced_by"]))
    pending = sum(1 for it in items if it["label"] not in ("correct", "wrong"))
    json.dump({
        "instructions": ("Labels here override the LLM judge; \"label_note\" says where each comes from. "
                         "Items with an empty \"label\" are unlabelled: set it to \"correct\" or \"wrong\" "
                         "(and \"gold_index\" for correct ones), then re-run semantic_check.py."),
        "pending": pending,
        "items": [{k: it[k] for k in ("id", "scenario_id", "property", "produced_by", "automatic_comparison",
                                      "llm_judge_suggestion", "label", "gold_index", "label_note",
                                      "gold_properties", "constraints")} for it in items],
    }, open(review_path, "w"), indent=2, ensure_ascii=False)

    # ---- summary
    summary = []
    for key, t in totals.items():
        labelled = t["correct"] + t["wrong"]
        precision = t["correct"] / labelled if labelled else 0.0
        recall = t["gold_covered"] / t["gold_total"] if t["gold_total"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summary.append({"model": key, **t, "precision": 100 * precision,
                        "recall": 100 * recall, "f1": 100 * f1})
    summary.sort(key=lambda r: -r["f1"])
    json.dump({"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "complete": pending == 0, "rankings": summary},
              open(os.path.join(args.exports, "semantic_summary.json"), "w"), indent=2)

    print(f"{'model':42s} {'Z3✓':>4s} {'syn✗':>5s} {'judge✓':>7s} {'judge✗':>7s} {'policy✗':>8s} {'manual':>7s} {'pending':>8s} "
          f"{'prec%':>6s} {'recall%':>8s} {'F1':>5s}")
    for r in summary:
        print(f"{r['model']:42s} {r['auto_correct']:4d} {r['auto_wrong_syntax']:5d} {r['judge_correct']:7d} "
              f"{r['judge_wrong']:7d} {r['policy_wrong']:8d} {r['manual']:7d} {r['pending']:8d} "
              f"{r['precision']:6.1f} {r['recall']:8.1f} {r['f1']:5.1f}")
    print(f"\nUnlabelled: {pending} item(s) → {review_path}")
    if pending:
        print("(precision/recall above are provisional until the review is done)")


if __name__ == "__main__":
    main()
