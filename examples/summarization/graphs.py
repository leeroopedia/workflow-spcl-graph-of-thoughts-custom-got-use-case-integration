"""
Graph topology builders for the summarization example.

Defines IO, CoT, ToT, and GoT reasoning topologies customized for
text summarization. These wrap the generic topology builders from
src.operations with summarization-specific parameters.
"""

from graph_of_thoughts.operations import GraphOfOperations
from graph_of_thoughts.operations import operations

from examples.summarization.scoring import (
    summarization_ground_truth,
    summarization_score,
)


def io() -> GraphOfOperations:
    """Input-Output: single-shot summarization.

    Topology: Generate → GroundTruth
    """
    graph = GraphOfOperations()
    graph.append_operation(operations.Generate(1, 1))
    graph.append_operation(operations.GroundTruth(summarization_ground_truth))
    return graph


def cot() -> GraphOfOperations:
    """Chain-of-Thought: step-by-step summarization with scoring.

    Topology: Generate → Score → GroundTruth
    """
    graph = GraphOfOperations()
    graph.append_operation(operations.Generate(1, 1))
    graph.append_operation(operations.Score(1, False, summarization_score))
    graph.append_operation(operations.GroundTruth(summarization_ground_truth))
    return graph


def tot() -> GraphOfOperations:
    """Tree-of-Thoughts: generate multiple summaries, keep best.

    Topology: Generate(5) → Score → KeepBest(1) → Generate(5) → Score → KeepBest(1) → GroundTruth
    """
    graph = GraphOfOperations()

    # Level 1: generate 5 candidates
    graph.append_operation(operations.Generate(1, 5))
    graph.append_operation(operations.Score(1, False, summarization_score))
    graph.append_operation(operations.KeepBestN(1, False))

    # Level 2: refine the best candidate
    graph.append_operation(operations.Generate(1, 5))
    graph.append_operation(operations.Score(1, False, summarization_score))
    graph.append_operation(operations.KeepBestN(1, False))

    graph.append_operation(operations.GroundTruth(summarization_ground_truth))
    return graph


def got() -> GraphOfOperations:
    """Graph-of-Thoughts: decompose, parallel summarize, aggregate, refine.

    Topology:
        Generate(decompose)
        ├─ Selector(Part 1) → Generate(5) → Score → KeepBest
        └─ Selector(Part 2) → Generate(5) → Score → KeepBest
        Aggregate → Score → KeepBest → Generate(refine, 5) → Score → KeepBest
        → GroundTruth
    """
    graph = GraphOfOperations()

    # Stage 1: Decompose into sub-sections
    decompose = operations.Generate(1, 1)
    graph.append_operation(decompose)

    # Stage 2: Parallel branches for each sub-section
    for i in range(1, 3):
        selector = operations.Selector(
            lambda thoughts, part_id=f"Part {i}": [
                t for t in thoughts if t.state.get("part") == part_id
            ]
        )
        selector.add_predecessor(decompose)
        graph.add_operation(selector)

        gen = operations.Generate(1, 5)
        gen.add_predecessor(selector)
        graph.add_operation(gen)

        score = operations.Score(1, False, summarization_score)
        score.add_predecessor(gen)
        graph.add_operation(score)

        keep = operations.KeepBestN(1, False)
        keep.add_predecessor(score)
        graph.add_operation(keep)

    # Stage 3: Aggregate partial summaries
    aggregate = operations.Aggregate(5)
    graph.append_operation(aggregate)

    # Stage 4: Score and keep best aggregation
    graph.append_operation(operations.Score(1, False, summarization_score))
    keep_agg = operations.KeepBestN(1, False)
    graph.append_operation(keep_agg)

    # Stage 5: Refine
    graph.append_operation(operations.Generate(1, 5))
    score_refine = operations.Score(1, False, summarization_score)
    score_refine.add_predecessor(keep_agg)
    graph.append_operation(score_refine)
    graph.append_operation(operations.KeepBestN(1, False))

    # Stage 6: Ground truth evaluation
    graph.append_operation(operations.GroundTruth(summarization_ground_truth))

    return graph
