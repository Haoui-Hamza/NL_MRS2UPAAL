"""
check_dataset.py
-------------------------------------

Sanity-check the UPPAAL-grounded dataset.

For every dataset/scenario_XXX.json that has an "uppaal_model":
    - the XML file exists and parses
    - every Template.name used in reference_properties refers to a
      template in the model and to a location / local variable / clock
      of that template
    - every bare identifier refers to a global declaration (or keyword)

Scenarios without a model are listed as pending.

Usage:
    python check_dataset.py [--folder dataset]
"""

import os
import re
import json
import argparse
import xml.etree.ElementTree as ET
from typing import Dict, Set

KEYWORDS = {"A", "E", "imply", "not", "and", "or", "deadlock", "true", "false"}
DECL_NAME = re.compile(r"\b(?:int|bool|clock|chan|const|double)\b[^;]*?;", re.S)


# ==========================================
# PARSE MODEL
# ==========================================
def declared_names(decl: str) -> Set[str]:
    names = set()
    decl = re.sub(r"//.*", "", decl or "")
    for stmt in DECL_NAME.findall(decl):
        stmt = re.sub(r"\[[^\]]*\]", "", stmt)  # drop int[0,10] ranges
        stmt = re.sub(r"=[^,;]*", "", stmt)     # drop initialisers
        for part in stmt.rstrip(";").split(","):
            tokens = re.findall(r"[A-Za-z_]\w*", part)
            if tokens:
                names.add(tokens[-1])
    return names


def load_model(path: str) -> Dict[str, Set[str]]:
    root = ET.parse(path).getroot()
    model = {"": declared_names(root.findtext("declaration"))}
    for t in root.iter("template"):
        name = t.findtext("name").strip()
        members = declared_names(t.findtext("declaration"))
        members |= {l.findtext("name").strip() for l in t.iter("location") if l.findtext("name")}
        model[name] = members
    return model


# ==========================================
# CHECK ONE PROPERTY
# ==========================================
def check_property(prop: str, model: Dict[str, Set[str]]):
    errors = []
    for tmpl, member in re.findall(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)", prop):
        if tmpl not in model:
            errors.append(f"unknown template '{tmpl}'")
        elif member not in model[tmpl]:
            errors.append(f"'{tmpl}' has no location/variable '{member}'")

    bare = re.sub(r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*", "", prop)
    for ident in re.findall(r"\b[A-Za-z_]\w*\b", bare):
        if ident not in KEYWORDS and ident not in model[""]:
            errors.append(f"unknown global '{ident}'")
    return errors


# ==========================================
# MAIN
# ==========================================
def check_folder(folder: str) -> int:
    pending, failures = [], 0

    for file in sorted(f for f in os.listdir(folder) if f.endswith(".json")):
        scenario = json.load(open(os.path.join(folder, file)))
        model_file = scenario.get("uppaal_model")
        if not model_file:
            pending.append(scenario["id"])
            continue

        path = os.path.join(folder, model_file)
        try:
            model = load_model(path)
        except (OSError, ET.ParseError) as e:
            print(f"[FAIL] {file}: cannot load {model_file}: {e}")
            failures += 1
            continue

        problems = [(p, check_property(p, model)) for p in scenario["reference_properties"]]
        problems = [(p, e) for p, e in problems if e]
        if problems:
            failures += 1
            print(f"[FAIL] {file}")
            for p, errs in problems:
                print(f"    {p}")
                for e in errs:
                    print(f"        - {e}")
        else:
            print(f"[ OK ] {file} ({len(scenario['reference_properties'])} properties)")

    print(f"\nPending (no UPPAAL model yet): {len(pending)}")
    if pending:
        print("    " + ", ".join(pending))
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="dataset")
    args = parser.parse_args()
    raise SystemExit(1 if check_folder(args.folder) else 0)
