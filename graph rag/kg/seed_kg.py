#!/usr/bin/env python3
"""
Seed the knowledge graph into Neo4j from kg/kg.json.

Writes the labels Pattern / Operator / Example (relationships USES_OPERATOR, INSTANCE_OF),
replacing whatever is there. kg.json is the full content: 8 patterns, 5 operators, 42 examples.

Main decision rules encoded in the patterns / operators / examples:
  safety_immediate_response  same-state invariant `A[] (condition imply required_state)`:
                             precedence ("B starts only after A finishes" -> A[] B.Active imply A.Done),
                             immediate stop/pause/halt reactions, immediate mode switches
                             (ongoing OR completed location), "maintains X while operating".
  conditional_response       condition --> response, for responses that take time
                             (resumes, returns, lands, climbs, notifies, moves to ...).
  sequential_workflow        A_done --> B, for "B (eventually) happens after A" obligations,
                             not for start preconditions.
  forbidden_state            "never / must not / avoid / cannot ... while ..." -> A[] not(...).
  eventual_completion /      "eventually", "has to", "always possible to reach" -> A<>.
  universal_reachability
  existential_reachability   only "can / possible / might" -> E<>.
  time_bounded_constraint    A[] (State imply Proc.clock <= LIMIT) with the model's clock and named constants.
Examples use invented names (not the dataset's), so no gold query is leaked.

Usage (from uppaal-ground/):  .venv/bin/python kg/seed_kg.py
"""

import json
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
load_dotenv(os.path.join(ROOT, ".env"), override=True)

P, O, E = "Pattern", "Operator", "Example"


def seed(s, kg):
    s.run(f"MATCH (n) WHERE n:{P} OR n:{O} OR n:{E} DETACH DELETE n")
    for p in kg["patterns"]:
        s.run(f"CREATE (p:{P}) SET p = $props, p.updatedAt = datetime()", props=p)
    for o in kg["operators"]:
        s.run(f"CREATE (o:{O}) SET o = $props, o.updatedAt = datetime()", props=o)
    for pn, on in kg["uses_operator"]:
        s.run(f"MATCH (p:{P} {{name:$p}}), (o:{O} {{name:$o}}) CREATE (p)-[:USES_OPERATOR]->(o)", p=pn, o=on)
    for e in kg["examples"]:
        props = {k: v for k, v in e.items() if k != "pattern"}
        s.run(f"MATCH (p:{P} {{name:$p}}) CREATE (e:{E})-[:INSTANCE_OF]->(p) SET e = $props, e.updatedAt = datetime()",
              p=e["pattern"], props=props)


def main():
    kg = json.load(open(os.path.join(HERE, "kg.json")))
    drv = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                               auth=(os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME", "neo4j"),
                                     os.getenv("NEO4J_PASSWORD")))
    with drv.session() as s:
        seed(s, kg)
        c = s.run(f"MATCH (p:{P}) WITH count(p) AS p MATCH (o:{O}) WITH p, count(o) AS o "
                  f"MATCH (e:{E}) RETURN p, o, count(e) AS e").single()
    drv.close()
    print(f"KG seeded: {c['p']} patterns, {c['o']} operators, {c['e']} examples")


if __name__ == "__main__":
    main()
