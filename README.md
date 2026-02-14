# Custom GoT Use Case Integration

> Integrate any new problem domain into the [Graph of Thoughts](https://github.com/spcl/graph-of-thoughts) framework by implementing custom Prompters, Parsers, graph topologies, and scoring functions.

## Overview

### What is this?

This repository provides a structured workflow for adding new use cases to the Graph of Thoughts (GoT) framework. GoT is a reasoning framework that lets large language models solve complex problems by decomposing them into sub-tasks, processing branches in parallel, and aggregating results — going beyond linear chain-of-thought reasoning.

### Why use this?

The GoT framework separates concerns into four components (language model, graph topology, prompt generation, and response parsing), but building a new use case from scratch requires understanding how all these pieces fit together. This repository provides:

- **Base classes** with utility methods for writing Prompters and Parsers
- **Reusable graph topologies** (IO, CoT, ToT, GoT) parameterized for any domain
- **A scaffolding tool** that generates boilerplate for new use cases
- **A complete working example** (text summarization) demonstrating the full integration

### When to use this?

Use this when you want to apply GoT reasoning to a problem domain not already covered by the built-in examples (sorting, keyword counting, document merging, set intersection). Your problem should either be decomposable into independent sub-problems or benefit from generating and evaluating multiple solution candidates.

**Example use cases:**
- Text summarization with decompose-summarize-merge strategy
- Question answering with multi-perspective reasoning
- Code generation with parallel candidate evaluation
- Data extraction with validation and refinement loops

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for running the example with ChatGPT)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-spcl-graph-of-thoughts-custom-got-use-case-integration.git
cd workflow-spcl-graph-of-thoughts-custom-got-use-case-integration
pip install -r requirements.txt
```

### Configure your API key

Edit `config/model_config.json` and add your OpenAI API key, or set it as an environment variable:

```bash
export OPENAI_API_KEY="sk-..."
```

### Run the example

```bash
# Run the summarization example with all methods
python scripts/run_example.py --config config/default.yaml

# Run specific methods on specific samples
python scripts/run_example.py --methods io got --samples 0 1

# Plot results after a run
python scripts/plot_results.py --results-dir results/summarization/chatgpt/<timestamp>
```

### Scaffold a new use case

```bash
# Generate boilerplate for a new problem domain
python scripts/create_use_case.py --name sentiment_analysis
```

---

## Project Structure

```
workflow-spcl-graph-of-thoughts-custom-got-use-case-integration/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml              # Main configuration file
│   └── model_config.json         # LLM backend settings (API keys, models)
├── src/
│   ├── __init__.py
│   ├── prompters/
│   │   ├── __init__.py
│   │   └── base_prompter.py      # Extended Prompter base with utilities
│   ├── parsers/
│   │   ├── __init__.py
│   │   └── base_parser.py        # Extended Parser base with extraction helpers
│   ├── operations/
│   │   ├── __init__.py
│   │   └── topologies.py         # Reusable IO/CoT/ToT/GoT graph builders
│   ├── scoring/
│   │   ├── __init__.py
│   │   └── scoring.py            # Example scoring functions (ROUGE-L, length)
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       ├── data.py               # CSV/JSON dataset loading
│       └── results.py            # Result directory management
├── examples/
│   └── summarization/            # Complete working example
│       ├── __init__.py
│       ├── prompter.py           # SummarizationPrompter (5 methods)
│       ├── parser.py             # SummarizationParser (5 methods)
│       ├── scoring.py            # ROUGE-L scoring + ground truth
│       ├── graphs.py             # IO/CoT/ToT/GoT topologies for summarization
│       └── data/
│           └── samples.csv       # Sample texts with reference summaries
├── scripts/
│   ├── run_example.py            # Run the summarization benchmark
│   ├── plot_results.py           # Generate comparison plots
│   └── create_use_case.py        # Scaffold a new use case
└── tests/
    ├── test_scoring.py           # Tests for scoring utilities
    ├── test_parser.py            # Tests for parser extraction helpers
    └── test_data.py              # Tests for data loading
```

**Why this structure?** The GoT framework is a toolkit for building LLM reasoning workflows. This repository mirrors that modular design: `src/` contains reusable base classes and utilities, `examples/` holds complete domain implementations, and `scripts/` provides entry points. Each concern (prompting, parsing, graph topology, scoring) lives in its own module, matching the four components a user must implement for any new use case.

---

## Configuration

### Main config (`config/default.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `language_model.backend` | LLM backend type | `"chatgpt"` |
| `language_model.model_name` | Model config key | `"chatgpt"` |
| `language_model.config_path` | Path to model config JSON | `"config/model_config.json"` |
| `problem.name` | Use case name (for output dirs) | `"summarization"` |
| `problem.methods` | Reasoning approaches to benchmark | `["io", "cot", "tot", "got"]` |
| `problem.budget` | Max LLM spend in USD per sample | `5.0` |
| `data.path` | Path to dataset file | `"examples/summarization/data/samples.csv"` |
| `data.input_field` | Column/key for input text | `"text"` |
| `data.ground_truth_field` | Column/key for reference output | `"summary"` |
| `scoring.higher_is_better` | Score direction for KeepBestN | `false` |

### Model config (`config/model_config.json`)

Contains per-model settings: `model_id`, token costs, `temperature`, `max_tokens`, and `api_key`. See the [GoT config template](https://github.com/spcl/graph-of-thoughts/blob/main/graph_of_thoughts/language_models/config_template.json) for all options.

---

## Detailed Usage

### Step-by-Step Guide: Adding a New Use Case

This follows the 7-step workflow defined in the GoT framework:

#### Step 1: Define the Problem Interface

Determine your input format, output format, and evaluation criteria:

```python
# Your thought state dict must include at minimum:
problem_parameters = {
    "original": "the input text",    # original problem input
    "current": "",                    # current solution (updated by operations)
    "method": "got",                 # reasoning approach name
}
```

#### Step 2: Implement a Custom Prompter

Subclass `BaseCustomPrompter` and implement 5 methods:

```python
from src.prompters.base_prompter import BaseCustomPrompter

class MyPrompter(BaseCustomPrompter):
    def generate_prompt(self, num_branches, **kwargs):
        return f"Solve this: {kwargs['current']}"

    def aggregation_prompt(self, state_dicts, **kwargs):
        parts = [s["current"] for s in state_dicts]
        return f"Merge these solutions: {parts}"

    def improve_prompt(self, **kwargs):
        return f"Improve this: {kwargs['current']}"

    def validation_prompt(self, **kwargs):
        return f"Is this correct? {kwargs['current']}"

    def score_prompt(self, state_dicts, **kwargs):
        return "Rate each solution 1-10."
```

#### Step 3: Implement a Custom Parser

Subclass `BaseCustomParser` and implement 5 methods. Use the built-in extraction helpers:

```python
from src.parsers.base_parser import BaseCustomParser

class MyParser(BaseCustomParser):
    def parse_generate_answer(self, state, texts):
        results = []
        for text in texts:
            answer = self._extract_tag(text, "Answer") or text.strip()
            results.append({**state, "current": answer})
        return results

    # ... implement remaining 4 methods
```

#### Step 4: Design Graph Topologies

Use the reusable builders or create custom DAGs:

```python
from src.operations.topologies import build_got_graph

# Reusable builder with your scoring function
graph = build_got_graph(
    num_splits=3,
    scoring_fn=my_scoring_function,
    ground_truth_fn=my_ground_truth_fn,
)

# Or build a custom topology from scratch
from graph_of_thoughts.operations import GraphOfOperations, operations

graph = GraphOfOperations()
graph.append_operation(operations.Generate(1, 1))
# ... add more operations
```

#### Step 5: Create a Scoring Function

```python
def my_score(state: dict) -> float:
    """Lower is better (GoT convention)."""
    current = state["current"]
    ground_truth = state.get("ground_truth", "")
    errors = count_errors(current, ground_truth)
    return float(errors)
```

#### Step 6: Wire into the Controller

```python
from graph_of_thoughts.controller import Controller
from graph_of_thoughts.language_models import ChatGPT

lm = ChatGPT("config/model_config.json", model_name="chatgpt")
controller = Controller(lm, graph, prompter, parser, problem_parameters)
controller.run()
controller.output_graph("results/output.json")
```

#### Step 7: Add Benchmarking

Use the `run_example.py` pattern or adapt it for your dataset.

### The 9 Operation Types

| Operation | Purpose | Key Parameters |
|-----------|---------|----------------|
| `Generate` | Create new thoughts via LLM | `num_branches_prompt`, `num_branches_response` |
| `Score` | Evaluate thought quality | `scoring_function` (local) or uses Prompter |
| `KeepBestN` | Filter to top N by score | `n`, `higher_is_better` |
| `Aggregate` | Merge multiple thoughts | `num_responses` |
| `Improve` | Refine a thought via LLM | — |
| `ValidateAndImprove` | Validate + iterative improvement | `num_tries`, `validate_function` |
| `KeepValid` | Filter to valid thoughts only | — |
| `GroundTruth` | Compare to correct answer | `ground_truth_evaluator` |
| `Selector` | Custom thought filtering | `selector` callable |

### Graph Building: `append_operation` vs `add_operation`

- **`append_operation(op)`**: Chains `op` after ALL current leaf operations. Use for linear sequences.
- **`add_operation(op)`**: Adds `op` with manually set predecessors. Use for branching/merging DAGs.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows PEP 8 conventions.

---

## References

- [Graph of Thoughts: Solving Elaborate Problems with Large Language Models](https://arxiv.org/abs/2308.09687) — the original paper
- [spcl/graph-of-thoughts](https://github.com/spcl/graph-of-thoughts) — the reference implementation
- [GoT Operations README](https://github.com/spcl/graph-of-thoughts/blob/main/graph_of_thoughts/operations/README.md) — operation type details
- [GoT Controller README](https://github.com/spcl/graph-of-thoughts/blob/main/graph_of_thoughts/controller/README.md) — execution engine internals

---

## License

MIT
