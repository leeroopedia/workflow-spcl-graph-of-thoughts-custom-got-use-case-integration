"""
Reusable graph topology builders for common reasoning patterns.

Each function returns a configured GraphOfOperations instance implementing
a specific reasoning strategy. These serve as templates — adapt them to
your problem by changing parameters like num_branches or the scoring function.

Available topologies:
    - IO (Input-Output): Single-shot generation.
    - CoT (Chain-of-Thought): Generate then score.
    - ToT (Tree of Thoughts): Generate multiple, score, keep best, repeat.
    - GoT (Graph of Thoughts): Decompose, parallel branch, aggregate, refine.

Reference: https://arxiv.org/abs/2308.09687
"""

import logging
from typing import Callable, Dict, List, Optional, Union

from graph_of_thoughts.operations import GraphOfOperations, Thought
from graph_of_thoughts.operations import operations

logger = logging.getLogger(__name__)


def build_io_graph(
    ground_truth_fn: Optional[Callable[[Dict], bool]] = None,
) -> GraphOfOperations:
    """Build an Input-Output (single-shot) graph.

    Topology: Generate → GroundTruth (optional)

    This is the simplest approach — one prompt, one response.
    Use as a baseline for comparison.

    Args:
        ground_truth_fn: Optional callable (state_dict -> bool) for
            ground truth evaluation at the end.

    Returns:
        Configured GraphOfOperations.
    """
    graph = GraphOfOperations()
    graph.append_operation(operations.Generate(1, 1))
    if ground_truth_fn is not None:
        graph.append_operation(operations.GroundTruth(ground_truth_fn))
    return graph


def build_cot_graph(
    scoring_fn: Optional[Callable[[Union[List[Dict], Dict]], Union[List[float], float]]] = None,
    ground_truth_fn: Optional[Callable[[Dict], bool]] = None,
) -> GraphOfOperations:
    """Build a Chain-of-Thought graph.

    Topology: Generate → Score → GroundTruth (optional)

    Single generation with scoring. The prompt should request
    step-by-step reasoning.

    Args:
        scoring_fn: Optional local scoring function. If None, the Score
            operation will use LLM-based scoring via the Prompter.
        ground_truth_fn: Optional ground truth evaluator.

    Returns:
        Configured GraphOfOperations.
    """
    graph = GraphOfOperations()
    graph.append_operation(operations.Generate(1, 1))
    graph.append_operation(operations.Score(1, False, scoring_fn))
    if ground_truth_fn is not None:
        graph.append_operation(operations.GroundTruth(ground_truth_fn))
    return graph


def build_tot_graph(
    num_branches: int = 5,
    num_levels: int = 1,
    keep_n: int = 1,
    higher_is_better: bool = False,
    scoring_fn: Optional[Callable] = None,
    ground_truth_fn: Optional[Callable[[Dict], bool]] = None,
) -> GraphOfOperations:
    """Build a Tree-of-Thoughts graph.

    Topology: Generate(N) → Score → KeepBestN → [repeat levels] → GroundTruth

    Generates multiple candidates, scores them, keeps the best, and
    optionally repeats for deeper exploration.

    Args:
        num_branches: Number of candidate responses to generate.
        num_levels: Number of generate-score-keep cycles.
        keep_n: Number of best candidates to retain per cycle.
        higher_is_better: Score direction for KeepBestN.
        scoring_fn: Optional local scoring function.
        ground_truth_fn: Optional ground truth evaluator.

    Returns:
        Configured GraphOfOperations.
    """
    graph = GraphOfOperations()

    for _ in range(num_levels):
        graph.append_operation(operations.Generate(1, num_branches))
        graph.append_operation(operations.Score(1, False, scoring_fn))
        graph.append_operation(operations.KeepBestN(keep_n, higher_is_better))

    if ground_truth_fn is not None:
        graph.append_operation(operations.GroundTruth(ground_truth_fn))
    return graph


def build_got_graph(
    num_splits: int = 2,
    branches_per_split: int = 5,
    keep_n: int = 1,
    num_aggregate_responses: int = 5,
    higher_is_better: bool = False,
    scoring_fn: Optional[Callable] = None,
    split_selector_fn: Optional[Callable[[int, List[Thought]], List[Thought]]] = None,
    ground_truth_fn: Optional[Callable[[Dict], bool]] = None,
) -> GraphOfOperations:
    """Build a Graph-of-Thoughts graph with decompose-branch-aggregate pattern.

    Topology:
        Generate(decompose)
        ├─ Selector(split 1) → Generate(N) → Score → KeepBest
        ├─ Selector(split 2) → Generate(N) → Score → KeepBest
        └─ ...
        Aggregate → Score → KeepBest → Generate(refine) → Score → KeepBest
        → GroundTruth

    This is the full GoT approach: decompose the problem into sub-parts,
    solve each independently, aggregate results, and refine.

    Args:
        num_splits: Number of sub-problems to decompose into.
        branches_per_split: Candidates to generate per sub-problem.
        keep_n: Best candidates to keep at each scoring step.
        num_aggregate_responses: Candidates for the aggregation step.
        higher_is_better: Score direction for KeepBestN.
        scoring_fn: Optional local scoring function.
        split_selector_fn: Callable(split_index, thoughts) -> filtered thoughts.
            Defaults to selecting by state["part"] == f"Part {i}".
        ground_truth_fn: Optional ground truth evaluator.

    Returns:
        Configured GraphOfOperations.
    """
    graph = GraphOfOperations()

    # Stage 1: Decompose into sub-problems
    decompose = operations.Generate(1, 1)
    graph.append_operation(decompose)

    # Stage 2: Parallel branches for each sub-problem
    for i in range(1, num_splits + 1):
        if split_selector_fn is not None:
            selector = operations.Selector(
                lambda thoughts, idx=i: split_selector_fn(idx, thoughts)
            )
        else:
            selector = operations.Selector(
                lambda thoughts, part_id=f"Part {i}": [
                    t for t in thoughts if t.state.get("part") == part_id
                ]
            )
        selector.add_predecessor(decompose)
        graph.add_operation(selector)

        gen = operations.Generate(1, branches_per_split)
        gen.add_predecessor(selector)
        graph.add_operation(gen)

        score = operations.Score(1, False, scoring_fn)
        score.add_predecessor(gen)
        graph.add_operation(score)

        keep = operations.KeepBestN(keep_n, higher_is_better)
        keep.add_predecessor(score)
        graph.add_operation(keep)

    # Stage 3: Aggregate sub-solutions
    aggregate = operations.Aggregate(num_aggregate_responses)
    graph.append_operation(aggregate)

    # Stage 4: Score aggregation
    graph.append_operation(operations.Score(1, False, scoring_fn))
    keep_agg = operations.KeepBestN(keep_n, higher_is_better)
    graph.append_operation(keep_agg)

    # Stage 5: Refine the best aggregation
    graph.append_operation(operations.Generate(1, branches_per_split))
    score_refine = operations.Score(1, False, scoring_fn)
    score_refine.add_predecessor(keep_agg)
    graph.append_operation(score_refine)
    graph.append_operation(operations.KeepBestN(keep_n, higher_is_better))

    # Stage 6: Ground truth evaluation
    if ground_truth_fn is not None:
        graph.append_operation(operations.GroundTruth(ground_truth_fn))

    return graph
