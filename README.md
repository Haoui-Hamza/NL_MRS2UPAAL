# NL_MRS2UPAAL

A workspace for generating, evaluating, and analyzing UPPAAL properties from natural-language scenarios.

## Repository structure

```text
NL_MRS2UPAAL/
├── dataset/                         # Primary 40-scenario benchmark dataset
│   ├── scenario_001.json            # Scenario, robots, constraints, and reference properties
│   ├── scenario_001.xml             # UPPAAL model
│   ├── ...
│   └── scenario_040.json/xml        # Remaining benchmark scenarios
│
├── few-shot/                        # Property-generation benchmark and evaluation pipeline
│   ├── dataset/                     # Few-shot benchmark scenario JSON/XML files
│   ├── models/                      # Model-related configuration or artifacts
│   ├── outputs/                     # Generated properties
│   ├── syntax-eval/                 # UPPAAL syntax and grounding evaluation results
│   ├── semantic-eval/               # Semantic evaluation results
│   ├── exports/                     # Summarized JSON/CSV-style export files
│
└── graph rag/                       # Graph-RAG benchmark and UPPAAL checking pipeline
    ├── analysis/                    # Benchmark analysis and reports
    ├── kg/                          # Knowledge graph data and construction artifacts
    ├── labels/                      # Query or scenario labels
    ├── mcp_workspace/               # MCP checker workspace
    ├── pipeline_benchmarks_grounded/# Grounded benchmark pipeline data


```

## Dataset convention

Each numbered benchmark scenario has paired files:

- `scenario_NNN.json`: natural-language prompt and reference data.
- `scenario_NNN.xml`: corresponding UPPAAL model and, when present, reference queries.

The main benchmark is stored in `dataset/`. A second copy and pipeline-specific variants are available under `few-shot/dataset/`.
