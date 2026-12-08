#!/usr/bin/env python3
"""
Model-grounded variant of ../benchmark_pipeline.py.

Same pipeline (classify -> GraphRAG retrieval -> generate -> validate),
but the generation prompt also receives the scenario's UPPAAL model (XML), so the
LLM can use the real process, location, variable and channel names.

Validation: the query is syntax/type-checked against the scenario's model through the
UPPAAL MCP server (check_syntax / verifyta), see uppaal_mcp_checker.py. ANTLR is not used.

The <queries> section of every model is ALWAYS removed before prompting, because
it contains (some of) the reference properties and would leak the answers.

Run from the uppaal-ground folder:
  python benchmark_pipeline_grounded.py --folder dataset --start 0 --end 10
  python benchmark_pipeline_grounded.py --folder dataset --provider ollama --model deepseek-r1:14b
  python benchmark_pipeline_grounded.py --show-model dataset/scenario_001.xml   # inspect prompt XML
"""

import argparse
import fcntl
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

# Reuse the shared pipeline components from the project root.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"), override=True)  # .env wins over keys already set in the shell

from benchmark_pipeline import (  # noqa: E402
    PATTERN_ENUM,
    Classification,
    GraphContext,
    GraphRAG,
    LLMClient,
    classify_constraint,
    extract_json,
)
from uppaal_mcp_checker import UppaalMCPChecker, setup_workspace  # noqa: E402

import requests  # noqa: E402


# ==========================================
#  EXTRA PROVIDER: AVIARY (TUNI Open WebUI, OpenAI-compatible under /api)
# ==========================================
class GroundedLLMClient(LLMClient):
    """LLMClient from ../benchmark_pipeline.py plus the `aviary` provider.

    Aviary is an Open WebUI instance: OpenAI-compatible chat completions at
    {AVIARY_BASE_URL}/api/chat/completions, auth with AVIARY_API_KEY.
    """

    def __init__(self, provider: str, model: str):
        if provider.lower() != "aviary":
            super().__init__(provider, model)
            return
        self.provider = "aviary"
        self.model_id = model                 # Aviary model ids are case-sensitive
        self.model = model.lower()            # lower-case key, like the other providers
        self.client = None
        self.api_key = os.getenv("AVIARY_API_KEY")
        self.base_url = (os.getenv("AVIARY_BASE_URL") or "").rstrip("/")
        if not self.api_key or not self.base_url:
            raise ValueError("Missing AVIARY_API_KEY / AVIARY_BASE_URL environment variables")

    def _anthropic_call(self, prompt: str) -> Tuple[str, float, int]:
        """Newer Claude models may return thinking blocks before the answer; the base
        client only read content[0]. Join all text blocks and skip thinking blocks."""
        start = time.time()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        if not text.strip():
            raise RuntimeError(f"No text in Claude response (stop_reason={resp.stop_reason})")
        usage = getattr(resp, "usage", None)
        tokens = (usage.input_tokens + usage.output_tokens) if usage else 0
        return text.strip(), time.time() - start, tokens

    def _single_call(self, prompt: str, json_schema: Optional[Dict] = None) -> Tuple[str, float, int]:
        if self.provider == "anthropic":
            return self._anthropic_call(prompt)
        if self.provider != "aviary":
            return super()._single_call(prompt, json_schema)
        start = time.time()
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "temperature": 0,
        }
        if json_schema:
            payload["response_format"] = {"type": "json_object"}
        resp = requests.post(
            f"{self.base_url}/api/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=600,
        )
        resp.raise_for_status()  # raising lets LLMClient.call() retry
        data = resp.json()
        text = data["choices"][0]["message"].get("content") or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # drop reasoning, if any
        tokens = (data.get("usage") or {}).get("total_tokens", 0) or 0
        return text.strip(), time.time() - start, tokens


# ==========================================
#  UPPAAL MODEL LOADING / SANITISING
# ==========================================
LAYOUT_ATTRS = {"x", "y"}


def load_model_xml(xml_path: str, mode: str = "compact") -> str:
    """
    Load a UPPAAL model and return the XML text to put in the prompt.

    mode="compact": drop <queries>, layout coordinates (x/y), the unused default
                    'Template' template, and the DOCTYPE. Semantics are unchanged.
    mode="raw":     only drop <queries>.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for q in root.findall("queries"):
        root.remove(q)

    if mode == "compact":
        system_txt = root.findtext("system") or ""
        for tpl in list(root.findall("template")):
            name = (tpl.findtext("name") or "").strip()
            # Default empty template UPPAAL creates; drop it if it is never instantiated.
            if name == "Template" and not re.search(r"\bTemplate\b", system_txt):
                root.remove(tpl)
        for el in root.iter():
            for a in LAYOUT_ATTRS & set(el.attrib):
                del el.attrib[a]
        ET.indent(tree, space="  ")

    return ET.tostring(root, encoding="unicode")


def resolve_model_path(scenario: Dict[str, Any], scenario_path: str) -> Optional[str]:
    folder = os.path.dirname(scenario_path)
    name = scenario.get("uppaal_model") or os.path.splitext(os.path.basename(scenario_path))[0] + ".xml"
    path = os.path.join(folder, name)
    return path if os.path.exists(path) else None


# ==========================================
#  KNOWLEDGE GRAPH (kg/kg.json seeded by kg/seed_kg.py into Pattern / Operator / Example)
# ==========================================


class KnowledgeGraph(GraphRAG):
    """Same retrieval as GraphRAG, plus the pattern catalogue for the classifier."""

    def _run(self, cypher: str, **kw):
        with self.driver.session() as session:
            return session.run(cypher, **kw).single()

    def get_pattern(self, pattern_name: str):
        from benchmark_pipeline import PatternNode
        rec = self._run("""MATCH (p:Pattern {name:$pattern})
            RETURN p.name AS name, p.description AS description, p.template AS template,
                   p.when_to_use AS when_to_use, coalesce(p.decision_rules, []) AS decision_rules""",
                        pattern=pattern_name)
        if not rec:
            raise ValueError(f"Pattern not found in KG: {pattern_name}")
        return PatternNode(name=rec["name"], description=rec["description"] or "", template=rec["template"] or "",
                           when_to_use=rec["when_to_use"] or "", decision_rules=list(rec["decision_rules"] or []))

    def get_operators_for_pattern(self, pattern_name: str):
        rec = self._run("""MATCH (p:Pattern {name:$pattern})-[:USES_OPERATOR]->(o:Operator)
            RETURN collect(DISTINCT {name: o.name, description: o.description, semantics: o.semantics,
                   when_to_use: o.when_to_use, when_not_to_use: o.when_not_to_use,
                   examples: coalesce(o.examples, [])}) AS ops""", pattern=pattern_name)
        return [o for o in ((rec and rec["ops"]) or []) if o.get("name")]

    def get_examples(self, pattern_name: str, keywords: List[str], k: int = 5):
        kws = [w.lower() for w in keywords]
        rec = self._run("""MATCH (e:Example)-[:INSTANCE_OF]->(p:Pattern {name:$pattern})
            WITH e, size([kw IN coalesce(e.keywords, []) WHERE toLower(kw) IN $keywords]) AS overlap
            ORDER BY overlap DESC
            RETURN collect({id: e.id, nl: e.nl, uppaal: e.uppaal, overlap: overlap})[..$k] AS examples""",
                        pattern=pattern_name, keywords=kws, k=k)
        return (rec and rec["examples"]) or []

    def catalogue(self) -> str:
        with self.driver.session() as session:
            rows = session.run("""MATCH (p:Pattern) RETURN p.name AS name, p.description AS d,
                p.template AS t, p.when_to_use AS w, coalesce(p.decision_rules, []) AS r ORDER BY p.name""").data()
        return "\n\n".join(
            f"- {r['name']}\n  description: {r['d']}\n  template: {r['t']}\n  when to use: {r['w']}\n"
            + "".join(f"  rule: {x}\n" for x in r["r"]) for r in rows)


def classify_constraint_kg(llm: LLMClient, kg: KnowledgeGraph, constraint: str):
    """Classifier that sees the KG pattern catalogue (descriptions, templates, decision rules)."""
    schema = {
        "name": "ConstraintClass",
        "schema": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "pattern": {"type": "string", "enum": PATTERN_ENUM},
                "keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "cues": {"type": "array", "items": {"type": "string"}},
                "trigger_text": {"type": ["string", "null"]},
                "response_text": {"type": ["string", "null"]},
            },
            "required": ["pattern", "keywords", "cues", "trigger_text", "response_text"],
        },
        "strict": True,
    }
    prompt = f"""
Classify this natural-language constraint into ONE pattern of the knowledge graph.

Patterns (from the knowledge graph):
{kg.catalogue()}

Return:
- pattern (one of {PATTERN_ENUM})
- keywords (for example retrieval)
- cues: tokens like ["only after","before","when","after","then","eventually","never","must","can","<",">"]
- trigger_text/response_text if obvious (optional)

Output ONLY valid JSON matching this schema.

Constraint:
{constraint}
""".strip()
    text, elapsed, tokens = llm.call(prompt, json_schema=schema)
    meta = {"step": "classification", "timing": elapsed, "tokens": tokens, "raw_text": text}
    data = extract_json(text)
    if not data:
        meta["error"] = "Failed to parse JSON"
        return None, meta
    try:
        return Classification(pattern=data["pattern"], keywords=data["keywords"], cues=data.get("cues", []),
                              trigger_text=data.get("trigger_text"), response_text=data.get("response_text")), meta
    except Exception as e:
        meta["error"] = f"Invalid classification structure: {e}"
        return None, meta


# ==========================================
#  GENERATION (GROUNDED IN THE MODEL)
# ==========================================
OUT_SCHEMA = {
    "name": "UppaalOut",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {"type": "string"},
            "explanation": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "pattern_used": {"type": "string", "enum": PATTERN_ENUM},
            "operator_used": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["query", "explanation", "confidence", "pattern_used", "operator_used"],
    },
    "strict": True,
}


def build_generation_prompt(
    constraint: str,
    cls: Classification,
    ctx: GraphContext,
    model_xml: Optional[str],
    robot_names: Optional[List[str]] = None,
) -> str:
    pattern_txt = f"""
Pattern: {ctx.pattern.name}
Description: {ctx.pattern.description}
Template: {ctx.pattern.template}
When to use: {ctx.pattern.when_to_use}
Decision rules: {ctx.pattern.decision_rules}
""".strip()

    ops_txt = "\n".join(
        f"- {o['name']}: when_to_use={o.get('when_to_use')} | when_not_to_use={o.get('when_not_to_use')}"
        for o in ctx.operators
    ) or "- (no operators linked; rely on pattern template)"

    ex_txt = "\n".join(
        f"- ex[{e.get('id')}]: NL={e.get('nl')} | UPPAAL={e.get('uppaal')}"
        for e in ctx.examples
    ) or "- (no examples)"

    robot_context = ""
    if robot_names:
        robot_context = f"\n- robots mentioned in the scenario text: {', '.join(robot_names)}"

    model_context = ""
    model_rules = ""
    if model_xml:
        model_context = f"""

UPPAAL model of the system (XML). The query will be model-checked against THIS model:
<uppaal_model>
{model_xml}
</uppaal_model>
"""
        model_rules = """
- Ground every identifier in the model above:
  * Process names come from the `system` declaration (e.g. `Ugv`, not `UGV`); they are case-sensitive.
  * Location references must be `Process.Location` where Location is a named <location> of that process's template.
  * Variables, clocks and constants must be declared in the global or the template's local declarations.
- Do NOT invent locations, variables or processes that are not in the model.
- If the constraint mentions a state that has no exact location, pick the location in the model that best represents it.
"""

    rules_txt = """- Follow the pattern template shape and its decision rules from the knowledge graph.
- Same-state requirements use A[] (condition imply required_state):
  * precedence "B starts (only) after A finishes" / "A before B" / "B only when A": A[] B_doing_state imply A_done_state
(B's working location on the left, A's completed location or flag on the right; never the reverse);
  * "X stops / pauses / halts <activity> when C": A[] C imply !X.ActivityLocation;
  * "X maintains <condition>" while operating: A[] (X's operating locations) imply condition.
- Use "p --> q" for responses that take time (resumes, returns, lands, climbs, notifies, uploads, "B after A" obligations).
- Use A<> for "eventually / has to / always possible to reach"; E<> only for "can / possible" without always/must/eventually.
- Use A[] not(...) for "never / must not".
- UPPAAL does not allow nested temporal operators: --> is top-level only; never write A[] (p --> q) or A[] ... E<> ...
- Use the model's named constants (e.g. MAX_SPEED) instead of literal numbers, and the model's clocks/variables;
  template-local variables and clocks are written Process.name.
- Express only what the constraint says: do not add extra conjuncts or guards."""
    op_example = '["the operators you used"]'

    return f"""
Translate ONE natural-language constraint into ONE UPPAAL query.

Classifier output:
- pattern={cls.pattern}
- cues={cls.cues}
- keywords={cls.keywords}
- trigger_text={cls.trigger_text}
- response_text={cls.response_text}{robot_context}
{model_context}
GraphRAG pattern context:
{pattern_txt}

Operators for this pattern:
{ops_txt}

Similar examples (identifiers in examples are illustrative only; use the model's identifiers):
{ex_txt}

Constraint:
{constraint}

Rules:
{rules_txt}{model_rules}
CRITICAL: Return ONLY valid JSON with these EXACT fields:
{{
  "query": "the UPPAAL query string",
  "explanation": "why this query matches the constraint",
  "confidence": 0.85,
  "pattern_used": "{cls.pattern}",
  "operator_used": {op_example}
}}

Do NOT use field names like "uppaal_query", "reasoning", or any other variations.
Use EXACTLY: query, explanation, confidence, pattern_used, operator_used
""".strip()


def normalize_output(result: Dict[str, Any], cls: Classification) -> Dict[str, Any]:
    query = ""
    for key in ("query", "uppaal_query", "UPPAAL_query", "translated_query", "translation"):
        if key in result:
            query = result[key]
            break
    return {
        "query": query,
        "explanation": result.get("explanation", result.get("reasoning", "")),
        "confidence": result.get("confidence", 0.0),
        "pattern_used": result.get("pattern_used", result.get("pattern", cls.pattern)),
        "operator_used": result.get("operator_used", []),
    }


def generate_uppaal_grounded(
    llm: LLMClient,
    constraint: str,
    cls: Classification,
    ctx: GraphContext,
    model_xml: Optional[str],
    robot_names: Optional[List[str]] = None,
) -> Tuple[Optional[Dict], Dict[str, Any]]:
    prompt = build_generation_prompt(constraint, cls, ctx, model_xml, robot_names)
    text, elapsed, tokens = llm.call(prompt, json_schema=OUT_SCHEMA)
    meta = {
        "step": "generation",
        "timing": elapsed,
        "tokens": tokens,
        "prompt_chars": len(prompt),
        "raw_text": text,
    }
    result = extract_json(text)
    if not result:
        meta["error"] = "Failed to parse JSON"
        return None, meta
    return normalize_output(result, cls), meta


# ==========================================
#  PIPELINE FOR ONE CONSTRAINT
# ==========================================
def run_pipeline(
    llm: LLMClient,
    kg: GraphRAG,
    checker: UppaalMCPChecker,
    model_name: Optional[str],
    constraint: str,
    model_xml: Optional[str],
    robot_names: Optional[List[str]] = None,
    k_examples: int = 5,
) -> Dict[str, Any]:
    start = time.time()
    result: Dict[str, Any] = {
        "constraint": constraint,
        "model_grounded": model_xml is not None,
        "classification": None,
        "graph_context": None,
        "generation": None,
        "validation": None,
        "total_time": 0,
        "success": False,
        "error": None,
    }
    try:
        # Step 1: classification (unchanged, NL only -> isolates the effect of grounding)
        cls, cls_meta = classify_constraint_kg(llm, kg, constraint)
        result["classification"] = cls_meta
        if not cls:
            result["error"] = "Classification failed"
            return result

        # Step 2: GraphRAG retrieval
        try:
            ctx = kg.retrieve(cls, k_examples=k_examples)
            result["graph_context"] = {
                "pattern": ctx.pattern.name,
                "operators_count": len(ctx.operators),
                "examples_count": len(ctx.examples),
            }
        except Exception as e:
            result["error"] = f"GraphRAG retrieval failed: {e}"
            return result

        # Step 3: generation grounded in the UPPAAL model
        out, gen_meta = generate_uppaal_grounded(llm, constraint, cls, ctx, model_xml, robot_names)
        result["generation"] = gen_meta
        if not out:
            result["error"] = "UPPAAL generation failed"
            return result

        # Step 4: syntax/type check against the scenario model via the UPPAAL MCP
        if model_name:
            valid, error, _ = checker.validate(model_name, out["query"])
        else:
            valid, error = False, "No UPPAAL model available for validation"
        result["validation"] = {"checker": "uppaal-mcp", "valid": valid, "error": error, "query": out["query"]}
        result["generation"]["uppaal_result"] = out
        result["success"] = True
    except Exception as e:
        result["error"] = str(e)
    finally:
        result["total_time"] = time.time() - start
    return result


# ==========================================
#  CONCURRENCY-SAFE SAVE
# ==========================================
def save_model_entry(out_path: str, scenario_result: Dict[str, Any], entry: Dict[str, Any]) -> None:
    """
    Merge this model's entry into the scenario file on disk, so several benchmark
    processes (different models) can safely write the same scenario file in parallel:
    lock -> re-read -> replace only this provider/model entry -> atomic write.
    """
    with open(out_path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            on_disk = scenario_result
            if os.path.exists(out_path):
                with open(out_path) as f:
                    on_disk = json.load(f)
            key = (entry["provider"], entry["model"])
            on_disk["results"] = [
                e for e in on_disk.get("results", []) if (e.get("provider"), e.get("model")) != key
            ] + [entry]
            tmp = f"{out_path}.tmp.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(on_disk, f, indent=2)
            os.replace(tmp, out_path)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


# ==========================================
#  BENCHMARK DATASET FOLDER
# ==========================================
def benchmark_folder(
    folder: str,
    models: List[Dict[str, str]],
    kg: GraphRAG,
    checker: UppaalMCPChecker,
    start: int = 0,
    end: Optional[int] = None,
    output_dir: str = "pipeline_benchmarks_grounded",
    k_examples: int = 3,
    max_attempts: int = 3,
    model_mode: str = "compact",
    no_model: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(folder) if f.endswith(".json"))[start:end]

    print(f"\n{'=' * 80}\nBENCHMARKING MODEL-GROUNDED PIPELINE")
    print(f"Scenarios: {start} -> {start + len(files)} | Models: {len(models)}")
    print(f"Dataset: {folder} | Output: {output_dir} | Model XML: {'off' if no_model else model_mode}")
    print(f"{'=' * 80}\n")

    for file in files:
        scenario_path = os.path.join(folder, file)
        with open(scenario_path) as f:
            scenario = json.load(f)
        scenario_id = scenario.get("id", os.path.splitext(file)[0])
        out_path = os.path.join(output_dir, f"{scenario_id}_pipeline.json")

        model_xml = None
        model_name = None
        model_path = resolve_model_path(scenario, scenario_path)
        if model_path:
            # Validation always uses the model, also in the --no-model ablation.
            model_name = os.path.splitext(os.path.basename(model_path))[0]
        if not no_model:
            if model_path is None:
                print(f"[WARNING] No UPPAAL model for {scenario_id}; running ungrounded")
            else:
                model_xml = load_model_xml(model_path, mode=model_mode)

        print(f"\n{'=' * 80}\nScenario: {file} ({scenario_id}) | model: {model_path}\n{'=' * 80}")

        if os.path.exists(out_path):
            with open(out_path) as f:
                scenario_result = json.load(f)
        else:
            scenario_result = {
                "id": scenario_id,
                "domain": scenario.get("domain", ""),
                "prompt": scenario.get("prompt", ""),
                "robots": scenario.get("robots", []),
                "constraints": scenario.get("constraints", []),
                "reference_properties": scenario.get("reference_properties", []),
                "uppaal_model": os.path.basename(model_path) if model_path else None,
                "model_mode": None if no_model else model_mode,
                "results": [],
            }

        constraints = scenario.get("constraints", [])
        robot_names = scenario.get("robots", [])

        for cfg in models:
            provider, model = cfg["provider"].lower(), cfg["model"].lower()
            print(f"\n{'-' * 80}\nMODEL: {provider}/{model}\n{'-' * 80}")

            entry = next(
                (e for e in scenario_result["results"] if e.get("provider") == provider and e.get("model") == model),
                None,
            )
            if entry is None:
                entry = {"provider": provider, "model": model, "results": []}
                scenario_result["results"].append(entry)

            llm = GroundedLLMClient(cfg["provider"], cfg["model"])

            for idx, constraint in enumerate(constraints):
                print(f"\n  Constraint {idx}: {constraint[:70]}")
                prev = next((r for r in entry["results"] if r.get("constraint_index") == idx), None)
                if prev is not None:
                    if prev.get("success") is True:
                        print("    -> SKIP (already successful)")
                        continue
                    print("    -> RETRY (previous attempt failed)")
                    entry["results"] = [r for r in entry["results"] if r.get("constraint_index") != idx]

                final = None
                for attempt in range(1, max_attempts + 1):
                    print(f"    -> RUN (attempt {attempt}/{max_attempts})")
                    try:
                        final = run_pipeline(llm, kg, checker, model_name, constraint, model_xml, robot_names, k_examples)
                    except Exception as e:
                        final = {"constraint": constraint, "error": str(e), "success": False}
                    final["constraint_index"] = idx
                    final["attempt"] = attempt
                    if final.get("success"):
                        break

                entry["results"].append(final)
                save_model_entry(out_path, scenario_result, entry)

                status = "OK" if final.get("success") else "FAILED"
                q = (final.get("validation") or {}).get("query", "")
                print(f"    {status} ({final.get('total_time', 0):.2f}s) {q}")

    print(f"\n{'=' * 80}\nBENCHMARK COMPLETE\n{'=' * 80}\n")


# ==========================================
#  CLI
# ==========================================
MODELS = [
    {"provider": "openai", "model": "gpt-5.1"},
    {"provider": "openai", "model": "gpt-5-mini"},
    {"provider": "openai", "model": "gpt-5-nano"},
    {"provider": "openai", "model": "gpt-4o"},
    {"provider": "anthropic", "model": "claude-sonnet-5-5"},  # claude-sonnet-4-5-20250929 retired 2026-11-30
    {"provider": "anthropic", "model": "claude-haiku-4-5-20251001"},
    {"provider": "xai", "model": "grok-4.20-0309-reasoning"},  # grok-code-fast-1 no longer available
    {"provider": "xai", "model": "grok-3-mini"},
    {"provider": "deepseek", "model": "deepseek-reasoner"},
    {"provider": "google", "model": "gemini-2.5-flash"},  # gemini-2.0-flash retired (404)
    {"provider": "google", "model": "gemini-2.5-pro"},
    # Local deepseek-r1:14b (ollama) is not part of this benchmark.
    {"provider": "aviary", "model": "Qwen3.8-27B-AIC"},
]


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Benchmark the model-grounded pipeline (NL + UPPAAL XML -> query)")
    parser.add_argument("--folder", default=os.path.join(here, "dataset"), help="Folder with scenario JSON + XML")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--output", default=None,
                        help="default: pipeline_benchmarks_grounded")
    parser.add_argument("--k", type=int, default=3, help="Number of GraphRAG examples")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-mode", choices=["compact", "raw"], default="compact",
                        help="compact: strip layout coords/unused Template; raw: only strip <queries>")
    parser.add_argument("--no-model", action="store_true", help="Ablation: do not include the XML")
    parser.add_argument("--show-model", metavar="XML", help="Print the sanitised XML for one model and exit")
    args = parser.parse_args()

    if args.show_model:
        print(load_model_xml(args.show_model, mode=args.model_mode))
        sys.exit(0)

    selected = MODELS
    if args.provider or args.model:
        if not (args.provider and args.model):
            sys.exit("ERROR: --provider and --model must be provided together")
        selected = [m for m in MODELS
                    if m["provider"].lower() == args.provider.lower() and m["model"].lower() == args.model.lower()]
        if not selected:
            sys.exit(f"ERROR: Model not found in MODELS list: {args.provider}/{args.model}")

    uri, user, pwd = os.getenv("NEO4J_URI"), os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")
    if not all([uri, user, pwd]):
        sys.exit("ERROR: Missing NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD")

    print(f"Prepared {setup_workspace(args.folder)} models in the UPPAAL MCP workspace")
    checker = UppaalMCPChecker()
    if args.output is None:
        args.output = os.path.join(here, "pipeline_benchmarks_grounded")
    kg = KnowledgeGraph(uri, user, pwd)
    print(f"Knowledge graph: {args.kg}")
    try:
        benchmark_folder(
            folder=args.folder, models=selected, kg=kg, checker=checker, start=args.start, end=args.end,
            output_dir=args.output, k_examples=args.k,
            model_mode=args.model_mode, no_model=args.no_model,
        )
    finally:
        kg.close()
        checker.close()
