# UPPAAL-grounded property generation

Variant of the property-generation (formalization) benchmark where the LLM also
receives the scenario's **UPPAAL model**. The prompt is the same as in
`../multi_llm_property_generator.py` (scenario + gold constraints, same rules),
plus the model, and the LLM must use the model's real process / location /
variable names. The constraint-extraction task and its evaluation are unchanged.

## Layout

```
dataset/
  scenario_XXX.json   # prompt, robots, constraints, reference_properties, "uppaal_model"
  scenario_XXX.xml    # UPPAAL model; reference properties are also stored as <queries>
generate_properties.py  # runs the LLMs (reuses LLMClient from ../multi_llm_property_generator.py)
check_properties.py     # syntax evaluation: verifyta type-check of each property
semantic_check.py       # semantic evaluation against the gold reference_properties
llm_judge.py            # LLM judge (claude-opus-5-5) for what semantic_check cannot decide
check_dataset.py        # checks reference properties only use names that exist in the model
outputs/                # generated properties (created on first run)
syntax-eval/            # syntax_eval_scenario_XXX.json: syntax status of every property
semantic-eval/          # semantic_eval_scenario_XXX.json, llm_judge.json, label_overrides.json
exports/                # syntax_summary.json, semantic_summary.json
```

The `<queries>` block is stripped from the XML before it is sent to the LLM,
so reference properties don't leak into the prompt.

## Run

API keys go in `../.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`,
`XAI_API_KEY`, `DEEPSEEK_API_KEY`); Ollama models need a local Ollama server.

```bash
cd uppaal-grounded
source ../myenv/bin/activate

# 1. generate (resumable; skips LLMs already done for a scenario)
python generate_properties.py                      # all LLMs
python generate_properties.py --provider anthropic # one provider

# 2. syntax evaluation: type-check each property against its model with verifyta
python check_properties.py                         # → syntax-eval/, exports/syntax_summary.json
```

```bash
# 3. semantic evaluation against the gold reference_properties
python semantic_check.py     # Z3 equivalence; lists what it cannot decide in semantic-eval/label_overrides.json
python llm_judge.py          # judges the undecided properties (needs ANTHROPIC_API_KEY)
python semantic_check.py     # applies the verdicts → exports/semantic_summary.json
```

### Semantic evaluation

The gold `reference_properties` are ground truth. A generated property is
**correct** only if it is *strictly* equivalent to one gold property: same
temporal operator, and state conditions that are logically equivalent as
formulas. The model only gives the names their meaning (locations, constants,
types, declared ranges); equivalence that holds only because of how the model
behaves (values a variable never takes, processes that always move together, a
flag set on entering a location) does not count.

Each property is labelled by the first step that decides it:

| step | decides | label source |
|------|---------|--------------|
| syntax check | fails `check_properties.py` → wrong | `auto: fails syntax check` |
| Z3 (`semantic_check.py`) | logically equivalent to a gold property → correct | `auto: equivalent to gold` |
| label overrides | labels in `semantic-eval/label_overrides.json` (always win over the judge); currently the strict-equivalence policy | `policy: ...` |
| LLM judge (`llm_judge.py`) | high-confidence verdicts; low-confidence ones stay unlabelled until an override decides them | `llm judge (claude-opus-5-5)` |

Per LLM: **precision** = correct / generated, **recall** = gold properties covered
by a correct property, **F1**. Identical properties (same scenario and text) are
judged once, whichever LLMs produced them.

`check_properties.py` evaluates syntax only. It does not verify the properties
(whether they hold does not matter) and does not judge whether they are the right
properties; it classifies each one as:

| status      | meaning                                                          |
|-------------|------------------------------------------------------------------|
| `valid`     | compiles against the scenario's model                            |
| `syntax`    | not a valid UPPAAL query, e.g. `A[] (p imply <> q)`               |
| `grounding` | uses a name the model does not have (`Unknown identifier`, `has no member named`) |
| `type`      | other type error                                                 |

Re-run it after new generations. Set `VERIFYTA` if verifyta is not at
`/home/user/Desktop/uppaal-5.0.0-linux64/bin/verifyta`.
