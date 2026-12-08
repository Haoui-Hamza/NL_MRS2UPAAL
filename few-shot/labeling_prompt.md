You are labelling LLM-generated UPPAAL queries (formalizations of natural-language
constraints) against gold reference queries. The labels must be produced with exactly
the procedure below, so that they are comparable with an existing benchmark. Do not
improvise a different method, and do not relax any rule.

## Inputs (find them in this repo, ask me if anything is missing)
For each scenario: the UPPAAL XML model, the constraints, the gold reference queries,
and for each LLM the list of generated queries.

The gold queries are GROUND TRUTH. Never change or question them. If a gold query does
not compile, stop and report it instead of fixing it yourself.

## Reference implementation
The original pipeline is in /home/user/Desktop/Projects/NL2UPPAAL/uppaal-grounded/:
- check_properties.py: step 1 (syntax)
- semantic_check.py: step 2 (Z3) and label assembly
- llm_judge.py: step 3 (expert judge)

Reuse or adapt these scripts rather than rewriting them; only the input/output loading
should need to change. verifyta is at /home/user/Desktop/uppaal-5.0.0-linux64/bin/verifyta.
The API key for the judge is ANTHROPIC_API_KEY in /home/user/Desktop/Projects/NL2UPPAAL/.env.

## Labels
Every generated query gets exactly one label, `correct` or `wrong`, assigned by the
FIRST step below that decides it. Record which step decided it (`label_source`). A
correct query also records the index of the gold query it matches (`gold_index`).

### Step 1: syntax (verifyta through mcp)
Remove the `<queries>` block from the model, then type-check the query against the model
with verifyta without verifying it. Whether the query holds in the model is irrelevant.
The query is accepted as soon as verifyta prints "Verifying formula"; kill the process
at that point. Classify a failure as `syntax` (not a well-formed query), `grounding`
(an undeclared process, location, variable or constant) or `type`.
Invalid → `wrong` (label_source: syntax).

### Step 2: strict equivalence with Z3
A query is correct only if it is STRICTLY EQUIVALENT to one gold query of the same
scenario. That means:
- it has the same temporal operator (A[], E<>, A<>, E[], --> are not interchangeable), and
- its state formulas are logically equivalent to the gold's AS FORMULAS.

Check this as follows:
- Parse the query into its operator and state formula(s): φ for A[]/E<>/A<>/E[]; p and q
  for `p --> q`. Use UPPAAL operator precedence:
  imply < or < and < not < || < && < ==,!= < relational < +,- < *,/,% < unary !,-.
- Encode each process as an Int ranging over its locations, so a process is in exactly
  one location. Bound int variables by their declared range (int16 by default:
  -32768..32767). Clocks are Real >= 0. Substitute constants by their values. `deadlock`
  is a free Bool, and bool arrays are Z3 arrays.
- The generated query g and gold query r are equivalent if ⊨ φg ↔ φr, or for leads-to if
  ⊨ (pg ↔ pr) ∧ (qg ↔ qr), checked under these domain constraints only.
- Compare each query against ALL gold queries of its scenario, not a fixed one.
- Equivalent → `correct` (label_source: z3), with that gold_index.
- Also record the relation to each gold query: equivalent / stronger / weaker / different.

Do NOT use equivalence over the model's reachable states. Any two A[] queries that both
hold would look equivalent.

### Step 3: expert judge (LLM)
Every query that is valid but not proven equivalent goes to the judge:
- Model claude-opus-5-5, effort medium, structured JSON output. The schema has `verdict`
  (equivalent | not_equivalent), `gold_index` (-1 if not equivalent), `confidence`
  (high | low) and `reason`.
- Input: the scenario's constraints, its gold queries with indices marked as ground
  truth, the model XML with `<queries>` removed, and the generated query.
- Judge identical queries of the same scenario only once (normalise whitespace).
- Use the system prompt from llm_judge.py VERBATIM (the SYSTEM constant). It includes the
  strict-equivalence definition.

Applying the verdicts:
- high-confidence `equivalent` with a valid gold_index → `correct`
- high-confidence `not_equivalent` → `wrong`
- low confidence, a refusal, a failure, or an invalid gold_index → `wrong`
  (label_source: strict-equivalence rule)
- an `equivalent` verdict whose reason relies on how the model BEHAVES rather than on
  the formulas → `wrong` (label_source: strict-equivalence rule)

  Behaviour here means things like: values a variable never takes, processes that always
  move together, a flag set on entering a location, or reachability.

What counts:
- Equivalent: different syntax for the same logic, such as parentheses, &&/and, ||/or,
  !/not, imply, rewriting with negation, abs(), or arithmetic on constants.
- NOT equivalent (wrong):
  - stronger or weaker queries (extra or missing locations, conditions or processes,
    < vs <=, == vs <=, a different constant),
  - a different operator,
  - a different location or variable even if it coincides in this model's behaviour,
  - a query that combines several gold queries,
  - one of several queries that together split a single gold query (e.g. one query per
    process where the gold covers both).

No item is reviewed by hand. Do not describe any label as human or manual.

## Metrics (per LLM, over all scenarios)
- validity = queries passing step 1 / generated
- precision = correct / generated
- recall = distinct gold queries matched by at least one correct query / total gold
- F1 = harmonic mean of precision and recall

Also report how many labels each step decided:
- syntax → wrong
- Z3 → correct
- judge → correct
- judge → wrong
- strict-equivalence rule → wrong

The step counts must add up to the total number of generated queries.

## Output
- One JSON file per scenario, holding the constraints, the gold queries, and per LLM the
  queries. Each query has: index, text, syntax_status, syntax_error, relations (one per
  gold query), label, label_source, gold_index, and llm_judge (verdict, gold_index,
  confidence, reason) when step 3 was used.
- A summary JSON with the per-LLM metrics and the step counts.
- A markdown table: LLM | generated | valid % | correct | precision | recall | F1,
  sorted by F1, with a totals row.

Before running the judge on everything, run it on about 10 items and show me the
verdicts and token usage. Then run the rest; make it resumable so items already judged
are skipped.
