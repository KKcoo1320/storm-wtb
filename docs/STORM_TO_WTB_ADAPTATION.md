# STORM To WTB

This repository includes a WTB-oriented adaptation of the official STORM project:

- Official upstream: [STORM](https://github.com/stanford-oval/storm)
- Official package used for structure inspection: `knowledge-storm==1.1.1`

Important boundary:

- The goal here is **not** to reproduce the full upstream runtime.
- The goal is to preserve the official STORM workflow shape and localize it into explicit WTB nodes.
- This matches the purpose of WTB: workflow testing, checkpointing, rollback, and node-level evolution.

## What was extracted from official STORM

The official `storm_wiki` pipeline is organized as:

1. `knowledge_curation`
2. `outline_generation`
3. `article_generation`
4. `article_polish`

Relevant inspected upstream files:

- `/Users/wangbozhi/Documents/New project/storm_official_attempt/.venv310/lib/python3.10/site-packages/knowledge_storm/storm_wiki/engine.py`
- `/Users/wangbozhi/Documents/New project/storm_official_attempt/.venv310/lib/python3.10/site-packages/knowledge_storm/storm_wiki/modules/knowledge_curation.py`
- `/Users/wangbozhi/Documents/New project/storm_official_attempt/.venv310/lib/python3.10/site-packages/knowledge_storm/storm_wiki/modules/outline_generation.py`
- `/Users/wangbozhi/Documents/New project/storm_official_attempt/.venv310/lib/python3.10/site-packages/knowledge_storm/storm_wiki/modules/article_generation.py`

This is different from a simplistic "leader agent plus workers" summary. The official pipeline is more accurately a staged editorial workflow:

- research and evidence collection
- outline drafting and refinement
- section writing
- article polishing

## What was localized for WTB

The upstream web/wiki generation workflow was converted into a benchmark-style MedQA-compatible workflow with node-level state transitions.

WTB node mapping:

1. `knowledge_curation`
2. `outline_generation`
3. `article_generation`
4. `article_polish`
5. `evaluate_prediction`

Current implementation:

- `/Users/wangbozhi/Documents/New project/WTB-AgenticWorkflowTestBench/scripts/run_storm_wiki_shape_benchmark.py`

## Localization decisions

- Upstream search and web retrieval were replaced with deterministic local retrieval over the MedQA textbook corpus.
- Upstream article text generation was reduced to candidate-evidence scoring for multiple-choice QA.
- Upstream polished article output was reduced to final answer selection and confidence scoring.
- The graph was kept explicit so WTB can checkpoint, rollback, and fork at each stage.

## Why this fits WTB

WTB is a workflow test bench, not a full application clone platform.

The adaptation therefore prioritizes:

- explicit node boundaries
- reproducible local execution
- checkpointable intermediate state
- future node replacement with stronger retrieval or LLM-based judges

## How to run

Use the project virtual environment and run:

```bash
./.venv/bin/python scripts/run_storm_wiki_shape_benchmark.py --sample-size 5
```

Outputs are written to:

- `/Users/wangbozhi/Documents/New project/WTB-AgenticWorkflowTestBench/benchmark_outputs/storm_wiki_shape_medqa`

## Current limitation

The present implementation preserves the official STORM pipeline shape, but uses lightweight lexical retrieval and rule-based synthesis.

That means:

- the workflow shape is faithful enough for WTB adaptation
- the benchmark logic is runnable
- the answering quality is not yet representative of the full upstream STORM system

The next upgrade path is to improve node internals without changing the workflow shape.
