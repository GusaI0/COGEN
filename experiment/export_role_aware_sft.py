import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiment.preference_utils import (
    communication_bucket_from_cost,
    compute_graph_communication_cost,
    load_communication_cost_thresholds,
    summarize_numeric_values,
)
from experiment.role_prior import is_meta_role


BUDGET_ORDER = {"sparse": 0, "medium": 1, "dense": 2, "unknown": 3}
LABEL_CONTEXT = {
    "budget_label_mode": "legacy",
    "communication_cost_thresholds": None,
    "communication_cost_config": None,
}
ROLE_POLICY_PRIORITY = {
    "llm_type_biased_sample": 0,
    "llm_by_config": 0,
    "llm_sample": 1,
    "llm_by_size": 2,
    "llm_top1": 2,
    "llm_top2": 3,
    "llm_top3": 4,
    "llm_top4": 5,
    "generic_template": 6,
    "embedding_top": 7,
    "random_no_repeat": 8,
    "random_original": 8,
    "random_repeat": 9,
}

# Populated at runtime via init_role_function_type_fallback(role_description)
ROLE_FUNCTION_TYPE_FALLBACK: Dict[str, str] = {}


def build_role_function_type_fallback(role_description: Dict[str, str]) -> Dict[str, str]:
    """Derive role → function_type mapping from role_description using name heuristics."""
    fallback = {}
    for role_name in role_description:
        lower = role_name.lower()
        if is_meta_role(role_name):
            # covers: critic, inspector, tester, test analyst, bug fixer, reviewer, analyst
            fallback[role_name] = "verifier"
        elif any(k in lower for k in ("math", "solver", "calculator", "algorithm", "designer")):
            fallback[role_name] = "formal_reasoner"
        elif any(k in lower for k in ("programm", "code", "engineer", "developer")):
            fallback[role_name] = "formal_reasoner"
        elif any(k in lower for k in ("psycholog", "histor", "doctor", "medic", "legal", "law", "clinician")):
            fallback[role_name] = "domain_specialist"
        elif any(k in lower for k in ("manager", "project", "coordinator")):
            fallback[role_name] = "context_specialist"
        else:
            fallback[role_name] = "general_solver"
    return fallback


def init_role_function_type_fallback(role_description: Dict[str, str]):
    global ROLE_FUNCTION_TYPE_FALLBACK
    ROLE_FUNCTION_TYPE_FALLBACK = build_role_function_type_fallback(role_description)


def parse_args():
    parser = argparse.ArgumentParser(description="Distill a wide role-aware candidate pool into narrow SFT data.")
    parser.add_argument("--domain", type=str, required=True,
                        help="Dataset domain: mmlu, mmlu_pro, gsm8k, aqua, humaneval, math")
    parser.add_argument("--pool_dir", type=str, nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--task_split_file", type=str, default=None)
    parser.add_argument(
        "--split_name",
        type=str,
        default=None,
        choices=["base_tasks", "finetune_tasks", "base_and_finetune", "all_tasks"],
        help="Optional split used only for coverage reporting.",
    )
    parser.add_argument(
        "--required_task_indices",
        type=str,
        default=None,
        help="Optional comma-separated dataset indices used for coverage reporting.",
    )
    parser.add_argument("--max_agents", type=int, default=0,
                        help="drop any pool graph whose node count exceeds this value before selection (0 = no filter).")
    parser.add_argument("--max_graphs_per_task", type=int, default=9)
    parser.add_argument("--export_all_reliable", action="store_true",
                        help="Export every graph whose correct_count is at least --reliable_min_correct_count.")
    parser.add_argument("--reliable_min_correct_count", type=int, default=2,
                        help="Minimum correct_count used by --export_all_reliable.")
    parser.add_argument("--selection_strategy", type=str, default="reliable_diverse_coreset",
                        choices=["reliable_diverse_coreset"],
                        help="Coreset selection of reliable, diverse successful graphs for SFT.")
    parser.add_argument("--target_budget_ratio", type=str, default="sparse:3,medium:2,dense:1",
                        help="Per-task target budget mix for --selection_strategy target_budget_ratio, "
                             "for example sparse:3,medium:2,dense:1.")
    parser.add_argument("--target_size_ratio", type=str, default="sparse:2,medium:3,dense:1",
                        help="Per-task size-only target mix for --selection_strategy target_size_ratio.")
    parser.add_argument("--medium_delta_quantile", type=float, default=0.75,
                        help="Pool-derived quantile for accepting medium support graphs in adaptive_cost_gated.")
    parser.add_argument("--dense_delta_quantile", type=float, default=0.75,
                        help="Pool-derived quantile for accepting dense support graphs in adaptive_cost_gated.")
    parser.add_argument("--sparse_backup_quantile", type=float, default=0.50,
                        help="Pool-derived quantile for accepting a second sparse graph in adaptive_cost_gated.")
    parser.add_argument("--middle_cost_quantile", type=float, default=0.50,
                        help="Target per-task cost quantile for --selection_strategy middle_cost_quantile.")
    parser.add_argument("--middle_cost_diversity_weight", type=float, default=0.08,
                        help="Greedy topology/role diversity bonus for --selection_strategy middle_cost_quantile.")
    parser.add_argument("--middle_cost_no_stable_first",
                        dest="middle_cost_stable_first",
                        action="store_false",
                        help="Disable lexicographic preference for stable 3/3 graphs in middle_cost_quantile.")
    parser.set_defaults(middle_cost_stable_first=True)
    parser.add_argument("--posterior_reliable_min_correct_count", type=int, default=2,
                        help="Minimum correct_count a graph must have to be selected by posterior_*_coreset.")
    parser.add_argument("--posterior_cost_quantile", type=float, default=0.50,
                        help="Weighted reliable-cost quantile used as the per-task target cost for "
                             "posterior_*_coreset.")
    parser.add_argument("--posterior_min_temperature", type=float, default=0.05,
                        help="Minimum softmax temperature for posterior_soft_bucket_coreset bucket weights.")
    parser.add_argument("--reliable_diverse_min_correct_count", type=int, default=2,
                        help="Minimum correct_count selected by reliable_diverse_coreset.")
    parser.add_argument("--reliable_diverse_diversity_strength", type=float, default=1.0,
                        help="High-level multiplier for automatically derived coverage, workflow, and cost-center weights.")
    parser.add_argument("--reliable_diverse_role_anchor_strength", type=float, default=1.0,
                        help="High-level multiplier for the automatically derived role-distribution "
                             "anchor penalty.")
    parser.add_argument("--reliable_diverse_weight_derivation", type=str, default="legacy_gap",
                        choices=["legacy_gap", "pool_adaptive", "legacy_centered_adaptive"],
                        help="How reliable-diverse weights are derived.")
    parser.add_argument("--reliable_diverse_adaptive_min_scale", type=float, default=0.25,
                        help="Lower bound for pool_adaptive weight scaling.")
    parser.add_argument("--reliable_diverse_adaptive_max_scale", type=float, default=1.25,
                        help="Upper bound for pool_adaptive weight scaling.")
    parser.add_argument("--reliable_diverse_centered_adaptive_min_scale", type=float, default=0.75,
                        help="Lower bound for legacy_centered_adaptive scaling around the legacy weights.")
    parser.add_argument("--reliable_diverse_centered_adaptive_max_scale", type=float, default=1.25,
                        help="Upper bound for legacy_centered_adaptive scaling around the legacy weights.")
    parser.add_argument("--reliable_diverse_centered_adaptive_strength", type=float, default=0.35,
                        help="Blend strength for legacy_centered_adaptive.")
    parser.add_argument("--reliable_diverse_bucket_weight", type=float, default=None,
                        help="Optional override for bucket coverage weight.")
    parser.add_argument("--reliable_diverse_topology_weight", type=float, default=None,
                        help="Optional override for topology diversity weight.")
    parser.add_argument("--reliable_diverse_role_sequence_weight", type=float, default=None,
                        help="Optional override for role-function sequence diversity weight.")
    parser.add_argument("--reliable_diverse_size_weight", type=float, default=None,
                        help="Optional override for graph-size diversity weight.")
    parser.add_argument("--reliable_diverse_role_anchor_weight", type=float, default=None,
                        help="Optional override for role-distribution anchor penalty.")
    parser.add_argument("--reliable_diverse_role_anchor_tolerance", type=float, default=0.025,
                        help="Absolute role-proportion drift ignored before applying the role-anchor penalty.")
    parser.add_argument("--reliable_diverse_workflow_weight", type=float, default=None,
                        help="Optional override for the solver-before-verifier workflow bonus.")
    parser.add_argument("--reliable_diverse_cost_center_weight", type=float, default=None,
                        help="Optional override for the weak cost-center penalty.")
    parser.add_argument("--reliable_diverse_soft_sft_weight", action="store_true",
                        help="For reliable_diverse_coreset, write per-graph sft_weight from the same intrinsic reliability/template/workflow/cost score used by selection.")
    parser.add_argument("--include_backup_budget", action="store_true",
                        help="When possible, keep a second success graph from a different budget.")
    parser.add_argument("--prefer_role_policy", type=str, default="llm_type_biased_sample,llm_by_config,llm_by_size,llm_sample,llm_top1,llm_top2,llm_top3,llm_top4,random_original,random_no_repeat")
    parser.add_argument("--budget_order", type=str, default="sparse,medium,dense")
    parser.add_argument("--budget_label_mode", type=str, default="legacy",
                        choices=["legacy", "communication"],
                        help="Budget label used for SFT selection.")
    parser.add_argument("--communication_cost_thresholds", type=str, default=None,
                        help="Threshold JSON produced by ../build_communication_cost_thresholds.py.")
    parser.add_argument("--communication_num_rounds", type=int, default=3)
    parser.add_argument("--communication_temporal_mode", type=str,
                        choices=["none", "self", "spatial", "full"], default="spatial")
    parser.add_argument("--communication_final_history_mode", type=str,
                        choices=["none", "full"], default="full")
    parser.add_argument("--communication_include_self_memory",
                        dest="communication_include_self_memory",
                        action="store_true",
                        default=True)
    parser.add_argument("--communication_no_self_memory",
                        dest="communication_include_self_memory",
                        action="store_false")
    parser.add_argument("--communication_propagation_decay", type=float, default=1.0)
    parser.add_argument("--communication_call_weight", type=float, default=1.0)
    parser.add_argument("--communication_weight", type=float, default=1.0)
    parser.add_argument("--communication_final_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timestamp", type=str, default=None)
    return parser.parse_args()


def load_graph(path):
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def save_graph(graph, path):
    torch.save(graph, path)


def graph_num_nodes(graph) -> int:
    try:
        return int(getattr(graph, "num_nodes", 0) or len(getattr(graph, "x", [])))
    except (TypeError, ValueError):
        return 0


def graph_num_edges(graph) -> int:
    edge_index = getattr(graph, "edge_index", None)
    if edge_index is None:
        return 0
    return int(edge_index.shape[1])


def graph_correct_count(graph) -> int:
    explicit = getattr(graph, "correct_count", None)
    if explicit is not None:
        try:
            return int(explicit)
        except (TypeError, ValueError):
            pass
    repeats = getattr(graph, "execution_repeats", 1)
    try:
        repeats = int(repeats or 1)
    except (TypeError, ValueError):
        repeats = 1
    return repeats if bool(getattr(graph, "is_correct", False)) else 0


def graph_execution_repeats(graph) -> int:
    repeats = getattr(graph, "execution_repeats", 3)
    try:
        return max(1, int(repeats or 3))
    except (TypeError, ValueError):
        return 3


def legacy_budget_label(graph) -> str:
    explicit = getattr(graph, "budget_label", None)
    if explicit:
        return str(explicit)
    nodes = graph_num_nodes(graph)
    edges = graph_num_edges(graph)
    mode = getattr(graph, "mode", None)
    if nodes <= 3 and edges <= 2:
        return "sparse"
    if nodes >= 5 or mode in {"FullConnected", "Mesh"} or edges >= nodes + 2:
        return "dense"
    return "medium"


def legacy_size_only_label(graph) -> str:
    nodes = graph_num_nodes(graph)
    edges = graph_num_edges(graph)
    if nodes <= 3 and edges <= 2:
        return "sparse"
    if nodes >= 5 or edges >= nodes + 2:
        return "dense"
    return "medium"


def build_communication_cost_config(args, thresholds=None):
    if (
        thresholds is not None
        and isinstance(thresholds, dict)
        and isinstance(thresholds.get("communication_cost_config"), dict)
    ):
        return dict(thresholds["communication_cost_config"])
    return {
        "num_rounds": int(args.communication_num_rounds),
        "temporal_mode": args.communication_temporal_mode,
        "final_history_mode": args.communication_final_history_mode,
        "include_self_memory": bool(args.communication_include_self_memory),
        "propagation_decay": float(args.communication_propagation_decay),
        "call_weight": float(args.communication_call_weight),
        "communication_weight": float(args.communication_weight),
        "final_weight": float(args.communication_final_weight),
    }


def configure_label_context(args):
    thresholds = None
    if args.communication_cost_thresholds:
        thresholds = load_communication_cost_thresholds(args.communication_cost_thresholds)
    if args.budget_label_mode == "communication" and thresholds is None:
        raise ValueError(
            "--communication_cost_thresholds is required when "
            "--budget_label_mode communication"
        )
    LABEL_CONTEXT["budget_label_mode"] = args.budget_label_mode
    LABEL_CONTEXT["communication_cost_thresholds"] = thresholds
    LABEL_CONTEXT["communication_cost_config"] = build_communication_cost_config(
        args,
        thresholds=thresholds,
    )


def communication_cost_score(graph) -> float:
    config = LABEL_CONTEXT.get("communication_cost_config")
    if not config:
        return 0.0
    return float(compute_graph_communication_cost(graph, **config))


def communication_label(graph) -> str:
    thresholds = LABEL_CONTEXT.get("communication_cost_thresholds")
    if thresholds is None:
        return legacy_size_only_label(graph)
    return communication_bucket_from_cost(
        communication_cost_score(graph),
        thresholds,
    )


def active_label_mode():
    return str(LABEL_CONTEXT.get("budget_label_mode") or "legacy")


def label_context_summary():
    return {
        "budget_label_mode": active_label_mode(),
        "communication_cost_thresholds": LABEL_CONTEXT.get("communication_cost_thresholds"),
        "communication_cost_config": LABEL_CONTEXT.get("communication_cost_config"),
    }


def budget_label(graph) -> str:
    if LABEL_CONTEXT.get("budget_label_mode") == "communication":
        return communication_label(graph)
    return legacy_budget_label(graph)


def size_only_label(graph) -> str:
    if LABEL_CONTEXT.get("budget_label_mode") == "communication":
        return communication_label(graph)
    return legacy_size_only_label(graph)


def legacy_cost_score(graph) -> float:
    return (
        float(graph_num_edges(graph))
        + 0.5 * float(graph_num_nodes(graph))
        + 1e-4 * float(getattr(graph, "total_tokens", 0.0) or 0.0)
    )


def cost_score(graph) -> float:
    if LABEL_CONTEXT.get("budget_label_mode") == "communication":
        return communication_cost_score(graph)
    return legacy_cost_score(graph)


def clamp_quantile(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def empirical_quantile(values, quantile: float):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = round((len(ordered) - 1) * clamp_quantile(quantile))
    return ordered[index]


def parse_policy_priority(raw_value: str) -> Dict[str, int]:
    ordered = [token.strip() for token in str(raw_value).split(",") if token.strip()]
    priority = dict(ROLE_POLICY_PRIORITY)
    for idx, policy in enumerate(ordered):
        priority[policy] = idx
    return priority


def selection_key(graph, policy_priority: Dict[str, int]):
    budget = budget_label(graph)
    role_policy = str(getattr(graph, "role_policy", "unknown"))
    return (
        cost_score(graph),
        BUDGET_ORDER.get(budget, BUDGET_ORDER["unknown"]),
        policy_priority.get(role_policy, 99),
        graph_num_edges(graph),
        graph_num_nodes(graph),
    )


def role_policy_key(graph, policy_priority: Dict[str, int]):
    role_policy = str(getattr(graph, "role_policy", "unknown"))
    return (
        policy_priority.get(role_policy, 99),
        cost_score(graph),
        BUDGET_ORDER.get(budget_label(graph), BUDGET_ORDER["unknown"]),
        graph_num_edges(graph),
        graph_num_nodes(graph),
    )


def graph_role_order(graph):
    roles = []
    for item in getattr(graph, "x", []) or []:
        if isinstance(item, dict):
            roles.append(str(item.get("role", "?")))
        else:
            roles.append(str(item))
    if roles:
        return roles
    explicit = getattr(graph, "role_ordering", None)
    if explicit is None:
        return []
    try:
        return [str(role) for role in list(explicit)]
    except TypeError:
        return []


def _role_plan_function_type_map(graph):
    role_plan = getattr(graph, "role_plan", None)
    raw_mapping = None
    if isinstance(role_plan, dict):
        raw_mapping = role_plan.get("role_function_types")
    elif role_plan is not None and hasattr(role_plan, "role_function_types"):
        raw_mapping = getattr(role_plan, "role_function_types")

    mapping = dict(ROLE_FUNCTION_TYPE_FALLBACK)
    if isinstance(raw_mapping, dict):
        for role, function_type in raw_mapping.items():
            mapping[str(role)] = str(function_type)
    elif raw_mapping is not None and hasattr(raw_mapping, "items"):
        try:
            for role, function_type in raw_mapping.items():
                mapping[str(role)] = str(function_type)
        except TypeError:
            pass
    return mapping


def graph_role_function_types(graph):
    mapping = _role_plan_function_type_map(graph)
    return [
        mapping.get(role, role)
        for role in graph_role_order(graph)
    ]


def graph_role_sequence_key(graph):
    return tuple(graph_role_order(graph))


def graph_role_function_sequence_key(graph):
    return tuple(graph_role_function_types(graph))


def graph_role_count_key(graph):
    role_counts = graph_role_counter(graph)
    return tuple(sorted(role_counts.items()))


def graph_topology_key(graph):
    mode = getattr(graph, "mode", None)
    if mode:
        return str(mode)
    return "unknown"


def graph_size_key(graph):
    return f"{graph_num_nodes(graph)}n/{graph_num_edges(graph)}e"


def graph_workflow_features(graph):
    roles = graph_role_order(graph)
    function_types = graph_role_function_types(graph)
    verifier_positions = [
        idx
        for idx, (role, function_type) in enumerate(zip(roles, function_types))
        if is_meta_role(role) or function_type == "verifier"
    ]
    last_verifier = verifier_positions[-1] if verifier_positions else None
    starts_nonverifier = bool(
        function_types and function_types[0] != "verifier" and not is_meta_role(roles[0])
    )
    verifier_in_last2 = (
        last_verifier is not None
        and last_verifier >= max(0, len(function_types) - 2)
    )
    solver_before_verifier = False
    if last_verifier is not None:
        solver_before_verifier = any(
            function_type != "verifier" and not is_meta_role(role)
            for role, function_type in zip(
                roles[:last_verifier],
                function_types[:last_verifier],
            )
        )
    return {
        "has_verifier": bool(verifier_positions),
        "verifier_in_last2": bool(verifier_in_last2),
        "solver_before_verifier": bool(solver_before_verifier),
        "workflow_reasonable": bool(
            starts_nonverifier
            and verifier_in_last2
            and solver_before_verifier
        ),
    }


def graph_edge_set(graph):
    edge_index = getattr(graph, "edge_index", None)
    if edge_index is None:
        return set()
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.detach().cpu()
    return {
        (int(edge_index[0, idx]), int(edge_index[1, idx]))
        for idx in range(int(edge_index.shape[1]))
    }


def graph_role_distance(left_graph, right_graph):
    left_roles = graph_role_order(left_graph)
    right_roles = graph_role_order(right_graph)
    total = max(len(left_roles), len(right_roles), 1)
    distance = abs(len(left_roles) - len(right_roles))
    for idx in range(min(len(left_roles), len(right_roles))):
        if left_roles[idx] != right_roles[idx]:
            distance += 1
    return float(distance) / float(total)


def graph_edge_distance(left_graph, right_graph):
    left_edges = graph_edge_set(left_graph)
    right_edges = graph_edge_set(right_graph)
    if not left_edges and not right_edges:
        return 0.0
    return 1.0 - (
        float(len(left_edges & right_edges))
        / float(max(1, len(left_edges | right_edges)))
    )


def graph_diversity_distance(left_graph, right_graph):
    left_cost = cost_score(left_graph)
    right_cost = cost_score(right_graph)
    cost_distance = abs(left_cost - right_cost) / max(left_cost, right_cost, 1.0)
    return (
        0.45 * graph_role_distance(left_graph, right_graph)
        + 0.45 * graph_edge_distance(left_graph, right_graph)
        + 0.10 * cost_distance
    )


def graph_role_counter(graph):
    return Counter(graph_role_order(graph))


def graph_reliability_score(graph):
    return min(
        1.0,
        float(graph_correct_count(graph)) / float(max(1, graph_execution_repeats(graph))),
    )


def weighted_empirical_quantile(values, weights, quantile: float):
    if not values:
        return None
    pairs = sorted(
        (float(value), max(float(weight), 0.0))
        for value, weight in zip(values, weights)
    )
    total_weight = sum(weight for _, weight in pairs)
    if total_weight <= 0:
        return empirical_quantile(values, quantile)
    threshold = clamp_quantile(quantile) * total_weight
    running = 0.0
    for value, weight in pairs:
        running += weight
        if running >= threshold:
            return value
    return pairs[-1][0]


def standardize_scores(values, invert=False):
    if not values:
        return []
    mean_value = sum(float(value) for value in values) / float(len(values))
    variance = (
        sum((float(value) - mean_value) ** 2 for value in values)
        / float(len(values))
    )
    std_value = math.sqrt(variance)
    if std_value < 1e-9:
        scores = [0.0 for _ in values]
    else:
        scores = [(float(value) - mean_value) / std_value for value in values]
    if invert:
        return [-score for score in scores]
    return scores


def graph_action_entropy(graphs):
    if not graphs:
        return 0.0
    max_nodes = max(graph_num_nodes(graph) for graph in graphs) + 1
    entropies = []

    for position in range(max_nodes):
        counts = Counter()
        for graph in graphs:
            roles = graph_role_order(graph)
            token = roles[position] if position < len(roles) else "END"
            counts[token] += 1
        total = sum(counts.values())
        if total:
            entropies.append(
                -sum(
                    (count / total) * math.log((count / total) + 1e-12)
                    for count in counts.values()
                )
            )

    for dst in range(1, max_nodes - 1):
        for src in range(dst):
            counts = Counter()
            for graph in graphs:
                if graph_num_nodes(graph) <= dst:
                    counts["NA"] += 1
                elif (src, dst) in graph_edge_set(graph):
                    counts["EDGE"] += 1
                else:
                    counts["NO_EDGE"] += 1
            total = sum(counts.values())
            if total:
                entropies.append(
                    -sum(
                        (count / total) * math.log((count / total) + 1e-12)
                        for count in counts.values()
                    )
                )

    if not entropies:
        return 0.0
    return float(sum(entropies) / len(entropies))


def graph_feature_distance(left_graph, right_graph, cost_min: float, cost_max: float):
    left_roles = graph_role_counter(left_graph)
    right_roles = graph_role_counter(right_graph)
    all_roles = sorted(set(left_roles) | set(right_roles))
    left_nodes = max(graph_num_nodes(left_graph), 1)
    right_nodes = max(graph_num_nodes(right_graph), 1)
    if all_roles:
        role_distance = sum(
            abs(
                float(left_roles.get(role, 0)) / float(left_nodes)
                - float(right_roles.get(role, 0)) / float(right_nodes)
            )
            for role in all_roles
        ) / float(len(all_roles))
    else:
        role_distance = 0.0

    size_distance = (
        abs(graph_num_nodes(left_graph) - graph_num_nodes(right_graph)) / 6.0
        + abs(graph_num_edges(left_graph) - graph_num_edges(right_graph)) / 15.0
    ) / 2.0
    edge_distance = graph_edge_distance(left_graph, right_graph)
    cost_distance = abs(cost_score(left_graph) - cost_score(right_graph)) / max(
        float(cost_max) - float(cost_min),
        1.0,
    )
    return (
        0.35 * role_distance
        + 0.25 * size_distance
        + 0.25 * edge_distance
        + 0.15 * cost_distance
    )


def bucket_reliability_posterior(items):
    by_budget = defaultdict(list)
    for _, graph in items:
        by_budget[budget_label(graph)].append(graph)

    posterior = {}
    for budget in ("sparse", "medium", "dense"):
        graphs = by_budget.get(budget, [])
        total = len(graphs)
        reliable = sum(1 for graph in graphs if graph_correct_count(graph) >= 2)
        probability = (reliable + 1.0) / (total + 2.0) if total else 0.5
        std_error = (
            math.sqrt(max(0.0, probability * (1.0 - probability) / (total + 3.0)))
            if total
            else 0.5
        )
        posterior[budget] = {
            "total": total,
            "reliable": reliable,
            "probability": probability,
            "std_error": std_error,
        }
    return posterior


def template_reliability_posterior(items, key_fn, min_correct_count: int):
    by_key = defaultdict(lambda: {"total": 0, "reliable": 0})
    for _, graph in items:
        key = key_fn(graph)
        by_key[key]["total"] += 1
        if graph_correct_count(graph) >= int(min_correct_count):
            by_key[key]["reliable"] += 1
    posterior = {}
    for key, stats in by_key.items():
        total = int(stats["total"])
        reliable = int(stats["reliable"])
        posterior[key] = {
            "total": total,
            "reliable": reliable,
            "probability": (reliable + 1.0) / (total + 2.0),
        }
    return posterior


def posterior_probability(posterior, key, default_probability: float):
    stats = posterior.get(key)
    if not stats:
        return float(default_probability)
    return float(stats.get("probability", default_probability))


def quantile_from_sorted(values, quantile: float):
    if not values:
        return None
    index = round((len(values) - 1) * clamp_quantile(quantile))
    return float(values[index])


def build_reliable_diverse_context(groups, min_correct_count: int):
    all_items = [
        item
        for items in groups.values()
        for item in items
    ]
    reliable_items = [
        item
        for item in all_items
        if graph_correct_count(item[1]) >= int(min_correct_count)
    ]
    if not reliable_items:
        return {
            "all_count": len(all_items),
            "reliable_count": 0,
            "enabled": False,
        }

    bucket_counts = Counter(budget_label(graph) for _, graph in reliable_items)
    topology_counts = Counter(graph_topology_key(graph) for _, graph in reliable_items)
    role_counts = Counter()
    for _, graph in reliable_items:
        role_counts.update(graph_role_order(graph))

    total_roles = sum(role_counts.values())
    role_proportions = {
        role: float(count) / float(max(total_roles, 1))
        for role, count in role_counts.items()
    }
    reliability_weights = [
        (graph_correct_count(graph) + 1.0)
        / (graph_execution_repeats(graph) + 2.0)
        for _, graph in reliable_items
    ]
    reliable_costs = [cost_score(graph) for _, graph in reliable_items]
    sorted_costs = sorted(reliable_costs)
    cost_q25 = quantile_from_sorted(sorted_costs, 0.25)
    cost_q50 = weighted_empirical_quantile(
        reliable_costs,
        reliability_weights,
        0.50,
    )
    cost_q75 = quantile_from_sorted(sorted_costs, 0.75)
    cost_iqr = max(float(cost_q75) - float(cost_q25), 1.0)
    global_probability = float(len(reliable_items) + 1.0) / float(len(all_items) + 2.0)

    return {
        "enabled": True,
        "all_count": len(all_items),
        "reliable_count": len(reliable_items),
        "min_correct_count": int(min_correct_count),
        "global_reliable_probability": global_probability,
        "bucket_counts": bucket_counts,
        "topology_counts": topology_counts,
        "role_counts": role_counts,
        "role_proportions": role_proportions,
        "cost_q25": cost_q25,
        "cost_q50": cost_q50,
        "cost_q75": cost_q75,
        "cost_iqr": cost_iqr,
        "bucket_posterior": template_reliability_posterior(
            all_items,
            lambda graph: budget_label(graph),
            min_correct_count,
        ),
        "topology_posterior": template_reliability_posterior(
            all_items,
            graph_topology_key,
            min_correct_count,
        ),
        "role_function_sequence_posterior": template_reliability_posterior(
            all_items,
            graph_role_function_sequence_key,
            min_correct_count,
        ),
        "role_sequence_posterior": template_reliability_posterior(
            all_items,
            graph_role_sequence_key,
            min_correct_count,
        ),
        "role_count_posterior": template_reliability_posterior(
            all_items,
            graph_role_count_key,
            min_correct_count,
        ),
    }


def reliable_diverse_context_summary(context):
    if not context or not context.get("enabled"):
        return {
            "enabled": False,
            "all_count": int(context.get("all_count", 0)) if context else 0,
            "reliable_count": int(context.get("reliable_count", 0)) if context else 0,
        }
    return {
        "enabled": True,
        "all_count": int(context["all_count"]),
        "reliable_count": int(context["reliable_count"]),
        "min_correct_count": int(context["min_correct_count"]),
        "global_reliable_probability": float(context["global_reliable_probability"]),
        "bucket_counts": dict(context["bucket_counts"]),
        "topology_counts": dict(context["topology_counts"]),
        "role_counts": dict(context["role_counts"]),
        "role_proportions": dict(context["role_proportions"]),
        "cost_q25": context["cost_q25"],
        "cost_q50": context["cost_q50"],
        "cost_q75": context["cost_q75"],
        "cost_iqr": context["cost_iqr"],
    }


def normalized_counter_entropy(counter) -> float:
    values = [float(value) for value in dict(counter or {}).values() if float(value) > 0.0]
    if len(values) <= 1:
        return 0.0
    total = sum(values)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for value in values:
        probability = value / total
        entropy -= probability * math.log(max(probability, 1e-12))
    return float(entropy / math.log(len(values)))


def reliable_diverse_adaptive_scales(context, min_scale: float, max_scale: float):
    if not context or not context.get("enabled"):
        return {
            "global_reliable_probability": None,
            "reliability_uncertainty": 1.0,
            "base_scale": 1.0,
            "bucket_entropy": None,
            "topology_entropy": None,
            "role_entropy": None,
            "bucket_scale": 1.0,
            "topology_scale": 1.0,
            "role_sequence_scale": 1.0,
            "size_scale": 1.0,
            "workflow_scale": 1.0,
            "cost_center_scale": 1.0,
            "role_anchor_scale": 1.0,
        }

    reliable_probability = float(context.get("global_reliable_probability", 0.5))
    reliability_uncertainty = 4.0 * reliable_probability * (1.0 - reliable_probability)
    base_scale = min(max(float(reliability_uncertainty), float(min_scale)), float(max_scale))
    bucket_entropy = normalized_counter_entropy(context.get("bucket_counts", {}))
    topology_entropy = normalized_counter_entropy(context.get("topology_counts", {}))
    role_entropy = normalized_counter_entropy(context.get("role_counts", {}))

    def entropy_scale(entropy):
        return 0.5 + 0.5 * float(entropy)

    return {
        "global_reliable_probability": reliable_probability,
        "reliability_uncertainty": float(reliability_uncertainty),
        "base_scale": float(base_scale),
        "bucket_entropy": float(bucket_entropy),
        "topology_entropy": float(topology_entropy),
        "role_entropy": float(role_entropy),
        "bucket_scale": float(base_scale * entropy_scale(bucket_entropy)),
        "topology_scale": float(base_scale * entropy_scale(topology_entropy)),
        "role_sequence_scale": float(base_scale * entropy_scale(role_entropy)),
        "size_scale": float(base_scale * entropy_scale(topology_entropy)),
        "workflow_scale": float(base_scale),
        "cost_center_scale": float(base_scale),
        "role_anchor_scale": float(base_scale * entropy_scale(role_entropy)),
    }


def center_reliable_diverse_adaptive_scales(
    adaptive_scales,
    min_scale: float,
    max_scale: float,
    strength: float,
):
    strength = min(max(float(strength), 0.0), 1.0)

    def centered(raw_scale):
        raw_scale = float(raw_scale)
        blended = 1.0 + strength * (raw_scale - 1.0)
        return min(max(blended, float(min_scale)), float(max_scale))

    centered_scales = dict(adaptive_scales or {})
    centered_scales.update({
        "raw_pool_adaptive_scales": dict(adaptive_scales or {}),
        "centered_adaptive_min_scale": float(min_scale),
        "centered_adaptive_max_scale": float(max_scale),
        "centered_adaptive_strength": float(strength),
        "bucket_scale": centered((adaptive_scales or {}).get("bucket_scale", 1.0)),
        "topology_scale": centered((adaptive_scales or {}).get("topology_scale", 1.0)),
        "role_sequence_scale": centered((adaptive_scales or {}).get("role_sequence_scale", 1.0)),
        "size_scale": centered((adaptive_scales or {}).get("size_scale", 1.0)),
        "workflow_scale": centered((adaptive_scales or {}).get("workflow_scale", 1.0)),
        "cost_center_scale": centered((adaptive_scales or {}).get("cost_center_scale", 1.0)),
        "role_anchor_scale": centered((adaptive_scales or {}).get("role_anchor_scale", 1.0)),
    })
    return centered_scales


def derive_reliable_diverse_config(args, context=None):
    min_correct_count = int(args.reliable_diverse_min_correct_count)
    assumed_repeats = max(1, 3)
    majority_count = min(max(min_correct_count, 0), assumed_repeats)
    stable_reliability = (assumed_repeats + 1.0) / (assumed_repeats + 2.0)
    majority_reliability = (
        (majority_count + 1.0) / (assumed_repeats + 2.0)
    )
    reliability_gap = max(stable_reliability - majority_reliability, 1.0 / (assumed_repeats + 2.0))
    diversity_strength = float(args.reliable_diverse_diversity_strength)
    role_anchor_strength = float(args.reliable_diverse_role_anchor_strength)
    derivation_mode = str(getattr(args, "reliable_diverse_weight_derivation", "legacy_gap"))
    adaptive_scales = reliable_diverse_adaptive_scales(
        context,
        min_scale=float(getattr(args, "reliable_diverse_adaptive_min_scale", 0.25)),
        max_scale=float(getattr(args, "reliable_diverse_adaptive_max_scale", 1.25)),
    )
    active_adaptive_scales = adaptive_scales
    if derivation_mode == "legacy_centered_adaptive":
        active_adaptive_scales = center_reliable_diverse_adaptive_scales(
            adaptive_scales,
            min_scale=float(getattr(args, "reliable_diverse_centered_adaptive_min_scale", 0.75)),
            max_scale=float(getattr(args, "reliable_diverse_centered_adaptive_max_scale", 1.25)),
            strength=float(getattr(args, "reliable_diverse_centered_adaptive_strength", 0.35)),
        )

    if derivation_mode in {"pool_adaptive", "legacy_centered_adaptive"}:
        bucket_scale = active_adaptive_scales["bucket_scale"]
        topology_scale = active_adaptive_scales["topology_scale"]
        role_sequence_scale = active_adaptive_scales["role_sequence_scale"]
        size_scale = active_adaptive_scales["size_scale"]
        workflow_scale = active_adaptive_scales["workflow_scale"]
        cost_center_scale = active_adaptive_scales["cost_center_scale"]
        role_anchor_scale = active_adaptive_scales["role_anchor_scale"]
    else:
        bucket_scale = 1.0
        topology_scale = 1.0
        role_sequence_scale = 1.0
        size_scale = 1.0
        workflow_scale = 1.0
        cost_center_scale = 1.0
        role_anchor_scale = 1.0

    derived = {
        "min_correct_count": min_correct_count,
        "assumed_repeats": assumed_repeats,
        "stable_reliability": stable_reliability,
        "majority_reliability": majority_reliability,
        "reliability_gap": reliability_gap,
        "diversity_strength": diversity_strength,
        "role_anchor_strength": role_anchor_strength,
        "weight_derivation_mode": derivation_mode,
        "adaptive_scales": (
            active_adaptive_scales
            if derivation_mode in {"pool_adaptive", "legacy_centered_adaptive"}
            else {}
        ),
        "bucket_weight": 1.6 * reliability_gap * diversity_strength * bucket_scale,
        "topology_weight": 1.2 * reliability_gap * diversity_strength * topology_scale,
        "role_sequence_weight": 1.0 * reliability_gap * diversity_strength * role_sequence_scale,
        "size_weight": 0.4 * reliability_gap * diversity_strength * size_scale,
        "workflow_weight": 0.125 * reliability_gap * diversity_strength * workflow_scale,
        "cost_center_weight": 0.125 * reliability_gap * diversity_strength * cost_center_scale,
        "role_anchor_weight": 3.75 * reliability_gap * role_anchor_strength * role_anchor_scale,
        "role_anchor_tolerance": float(args.reliable_diverse_role_anchor_tolerance),
        "soft_sft_weight": bool(args.reliable_diverse_soft_sft_weight),
        "sft_weight_temperature": 1.0,
        "sft_weight_clip_min": 0.5,
        "sft_weight_clip_max": 1.5,
    }
    overrides = {
        "bucket_weight": args.reliable_diverse_bucket_weight,
        "topology_weight": args.reliable_diverse_topology_weight,
        "role_sequence_weight": args.reliable_diverse_role_sequence_weight,
        "size_weight": args.reliable_diverse_size_weight,
        "role_anchor_weight": args.reliable_diverse_role_anchor_weight,
        "workflow_weight": args.reliable_diverse_workflow_weight,
        "cost_center_weight": args.reliable_diverse_cost_center_weight,
    }
    applied_overrides = {}
    for key, value in overrides.items():
        if value is not None:
            derived[key] = float(value)
            applied_overrides[key] = float(value)
    derived["weight_derivation"] = {
        "method": derivation_mode,
        "description": (
            "legacy_gap uses fixed multiples of the Beta-smoothed reliability gap. "
            "pool_adaptive additionally rescales those multiples from the current "
            "candidate pool reliability and support entropy. legacy_centered_adaptive "
            "uses the same pool signal but blends it back toward scale 1.0 and clips "
            "around the legacy weights."
        ),
        "multipliers": {
            "bucket_weight": 1.6,
            "topology_weight": 1.2,
            "role_sequence_weight": 1.0,
            "size_weight": 0.4,
            "workflow_weight": 0.125,
            "cost_center_weight": 0.125,
            "role_anchor_weight": 3.75,
        },
        "overrides": applied_overrides,
    }
    return derived


def reliable_diverse_sft_weights_for_selected(selected, context, config):
    if not selected:
        return []
    if not (
        context
        and context.get("enabled")
        and bool(config.get("soft_sft_weight", False))
    ):
        return [1.0 for _ in selected]

    scores = [
        reliable_diverse_base_score(graph, context, config)
        for _, graph, *_ in selected
    ]
    temperature = max(float(config.get("sft_weight_temperature", 1.0)), 1e-6)
    max_score = max(scores)
    raw_weights = [
        math.exp((float(score) - max_score) / temperature)
        for score in scores
    ]
    total = sum(raw_weights)
    if total <= 0:
        return [1.0 for _ in selected]

    weights = [
        float(len(selected)) * weight / total
        for weight in raw_weights
    ]
    clip_min = float(config.get("sft_weight_clip_min", 0.5))
    clip_max = float(config.get("sft_weight_clip_max", 1.5))
    weights = [
        min(max(weight, clip_min), clip_max)
        for weight in weights
    ]
    mean_weight = sum(weights) / float(max(len(weights), 1))
    if mean_weight <= 0:
        return [1.0 for _ in selected]
    return [
        weight / mean_weight
        for weight in weights
    ]


def reliable_diverse_desired_bucket_slots(items, max_graphs: int, context):
    max_graphs = min(max(0, int(max_graphs)), len(items))
    if max_graphs <= 0:
        return {}

    available = Counter(budget_label(graph) for _, graph in items)
    bucket_counts = Counter(context.get("bucket_counts", {}))
    budgets = [
        budget for budget in BUDGET_ORDER
        if budget != "unknown" and (available.get(budget, 0) or bucket_counts.get(budget, 0))
    ]
    if not budgets:
        budgets = sorted(available)

    denominator = sum(bucket_counts.get(budget, 0) + 1.0 for budget in budgets)
    raw_slots = {
        budget: (
            max_graphs
            * float(bucket_counts.get(budget, 0) + 1.0)
            / float(max(denominator, 1.0))
        )
        for budget in budgets
    }
    slots = {
        budget: min(
            int(math.floor(raw_slots[budget])),
            int(available.get(budget, 0)),
        )
        for budget in budgets
    }

    for budget in budgets:
        if available.get(budget, 0) and slots.get(budget, 0) == 0 and sum(slots.values()) < max_graphs:
            slots[budget] = 1

    while sum(slots.values()) < max_graphs:
        candidates = [
            budget for budget in budgets
            if slots.get(budget, 0) < available.get(budget, 0)
        ]
        if not candidates:
            break
        budget = max(
            candidates,
            key=lambda value: (
                raw_slots.get(value, 0.0) - slots.get(value, 0),
                bucket_counts.get(value, 0),
                -BUDGET_ORDER.get(value, BUDGET_ORDER["unknown"]),
            ),
        )
        slots[budget] += 1

    while sum(slots.values()) > max_graphs:
        candidates = [budget for budget in budgets if slots.get(budget, 0) > 0]
        if not candidates:
            break
        budget = max(
            candidates,
            key=lambda value: (
                slots.get(value, 0) - raw_slots.get(value, 0.0),
                BUDGET_ORDER.get(value, BUDGET_ORDER["unknown"]),
            ),
        )
        slots[budget] -= 1
    return slots


def reliable_diverse_base_score(graph, context, config):
    reliability = (
        (graph_correct_count(graph) + 1.0)
        / (graph_execution_repeats(graph) + 2.0)
    )
    default_probability = float(context.get("global_reliable_probability", 0.5))
    template_score = (
        0.10
        * (
            posterior_probability(
                context.get("role_function_sequence_posterior", {}),
                graph_role_function_sequence_key(graph),
                default_probability,
            )
            - default_probability
        )
        + 0.06
        * (
            posterior_probability(
                context.get("topology_posterior", {}),
                graph_topology_key(graph),
                default_probability,
            )
            - default_probability
        )
        + 0.04
        * (
            posterior_probability(
                context.get("role_count_posterior", {}),
                graph_role_count_key(graph),
                default_probability,
            )
            - default_probability
        )
    )
    workflow = graph_workflow_features(graph)
    workflow_score = (
        float(config["workflow_weight"]) * float(workflow["workflow_reasonable"])
        + 0.6
        * float(config["workflow_weight"])
        * float(workflow["verifier_in_last2"])
    )
    target_cost = context.get("cost_q50")
    if target_cost is None:
        cost_penalty = 0.0
    else:
        cost_penalty = (
            float(config["cost_center_weight"])
            * abs(cost_score(graph) - float(target_cost))
            / float(max(context.get("cost_iqr", 1.0), 1.0))
        )
    return 2.0 * reliability + template_score + workflow_score - cost_penalty


def reliable_diverse_role_anchor_penalty(projected_roles, total_roles, context, config):
    if total_roles <= 0:
        return 0.0
    target = context.get("role_proportions", {})
    all_roles = set(target) | set(projected_roles)
    tolerance = float(config["role_anchor_tolerance"])
    drift = 0.0
    for role in all_roles:
        projected = float(projected_roles.get(role, 0)) / float(total_roles)
        excess = max(0.0, abs(projected - float(target.get(role, 0.0))) - tolerance)
        drift += excess
    return float(config["role_anchor_weight"]) * drift


def select_reliable_diverse_coreset(
    items,
    max_graphs: int,
    context,
    config,
    policy_priority: Dict[str, int],
):
    if max_graphs <= 0 or not context or not context.get("enabled"):
        return []

    reliable_items = [
        item for item in items
        if graph_correct_count(item[1]) >= int(config["min_correct_count"])
    ]
    if not reliable_items:
        return []

    desired_buckets = reliable_diverse_desired_bucket_slots(
        reliable_items,
        max_graphs,
        context,
    )
    selected = []
    remaining = list(reliable_items)
    used_buckets = Counter()
    used_topologies = Counter()
    used_role_sequences = Counter()
    used_sizes = Counter()
    projected_roles = Counter()
    projected_role_total = 0

    while remaining and len(selected) < max_graphs:
        best_idx = None
        best_key = None
        for idx, item in enumerate(remaining):
            _, graph = item
            score = reliable_diverse_base_score(graph, context, config)

            graph_budget = budget_label(graph)
            if used_buckets[graph_budget] < desired_buckets.get(graph_budget, 0):
                score += float(config["bucket_weight"])
            else:
                score -= 0.4 * float(config["bucket_weight"]) * used_buckets[graph_budget]

            graph_topology = graph_topology_key(graph)
            if used_topologies[graph_topology] == 0:
                score += float(config["topology_weight"])
            else:
                score -= 0.2 * float(config["topology_weight"]) * used_topologies[graph_topology]

            graph_role_sequence = graph_role_function_sequence_key(graph)
            if used_role_sequences[graph_role_sequence] == 0:
                score += float(config["role_sequence_weight"])
            else:
                score -= 0.25 * float(config["role_sequence_weight"]) * used_role_sequences[graph_role_sequence]

            graph_size = graph_size_key(graph)
            if used_sizes[graph_size] == 0:
                score += float(config["size_weight"])

            next_roles = Counter(projected_roles)
            next_roles.update(graph_role_order(graph))
            next_role_total = projected_role_total + max(graph_num_nodes(graph), 0)
            score -= reliable_diverse_role_anchor_penalty(
                next_roles,
                next_role_total,
                context,
                config,
            )

            stable_correct = (
                graph_correct_count(graph) >= graph_execution_repeats(graph)
            )
            role_key = role_policy_key(graph, policy_priority)
            key = (
                score,
                stable_correct,
                graph_correct_count(graph),
                -role_key[0],
                -cost_score(graph),
                -graph_num_edges(graph),
                -graph_num_nodes(graph),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx

        path, graph = remaining.pop(best_idx)
        selected.append((path, graph, f"reliable_diverse_{budget_label(graph)}"))
        used_buckets[budget_label(graph)] += 1
        used_topologies[graph_topology_key(graph)] += 1
        used_role_sequences[graph_role_function_sequence_key(graph)] += 1
        used_sizes[graph_size_key(graph)] += 1
        projected_roles.update(graph_role_order(graph))
        projected_role_total += max(graph_num_nodes(graph), 0)

    return selected




def normalize_pool_dirs(pool_dirs):
    if isinstance(pool_dirs, str):
        return [pool_dirs]
    return list(pool_dirs)


def group_pool(
    pool_dirs,
    export_all_reliable=False,
    reliable_min_correct_count=2,
    include_all_outcomes=False,
    max_agents=0,
):
    groups = defaultdict(list)
    max_agents = int(max_agents or 0)
    filtered_oversize = 0
    for pool_dir in normalize_pool_dirs(pool_dirs):
        for name in sorted(os.listdir(pool_dir)):
            if not name.endswith(".pt"):
                continue
            path = os.path.join(pool_dir, name)
            graph = load_graph(path)
            if max_agents > 0 and graph_num_nodes(graph) > max_agents:
                filtered_oversize += 1
                continue
            if include_all_outcomes:
                pass
            elif export_all_reliable:
                if graph_correct_count(graph) < int(reliable_min_correct_count):
                    continue
            else:
                if not bool(getattr(graph, "is_correct", False)):
                    continue
            dataset_idx = getattr(graph, "dataset_idx", None)
            question = getattr(graph, "question", None)
            key = str(dataset_idx) if dataset_idx is not None else str(question)
            groups[key].append((path, graph))
    if max_agents > 0:
        print(f"[max_agents={max_agents}] dropped {filtered_oversize} oversize pool graphs "
              f"(node count > {max_agents}).")
    return groups


def strategy_needs_all_pool_outcomes(selection_strategy: str):
    return str(selection_strategy) in {
        "posterior_center_coreset",
        "posterior_soft_bucket_coreset",
        "reliable_diverse_coreset",
    }


def parse_task_indices(raw_value: str):
    if not raw_value:
        return []
    return [int(token.strip()) for token in str(raw_value).split(",") if token.strip()]


def required_task_indices(task_split_file: str, split_name: str, explicit_indices: str):
    explicit = parse_task_indices(explicit_indices)
    if explicit:
        return explicit
    if not task_split_file or not split_name:
        return []
    with open(task_split_file, "r", encoding="utf-8") as handle:
        split = json.load(handle)
    def first_present(*keys):
        for key in keys:
            if key in split:
                return list(split[key])
        return []
    if split_name in {"base_and_finetune", "all_tasks"}:
        return first_present("base_tasks", "base_tasks_indices") + first_present(
            "finetune_tasks", "finetune_tasks_indices"
        )
    aliases = {
        "base_tasks": ("base_tasks", "base_tasks_indices"),
        "finetune_tasks": ("finetune_tasks", "finetune_tasks_indices"),
    }
    values = first_present(*aliases.get(split_name, (split_name,)))
    if not values:
        raise KeyError(
            f"Split '{split_name}' not found in task split file. "
            f"Available keys: {sorted(split.keys())}"
        )
    return values


def parse_budget_order(raw_value: str):
    budgets = [token.strip() for token in str(raw_value).split(",") if token.strip()]
    return budgets or ["sparse", "medium", "dense"]


def parse_budget_ratio(raw_value: str):
    ratios = {}
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid budget ratio token '{token}'. Expected budget:value.")
        budget, value = token.split(":", 1)
        budget = budget.strip()
        if not budget:
            raise ValueError(f"Invalid budget ratio token '{token}'. Empty budget.")
        ratios[budget] = max(float(value.strip()), 0.0)
    if not ratios or sum(ratios.values()) <= 0:
        raise ValueError("target_budget_ratio must contain at least one positive value.")
    return ratios


def allocate_budget_slots(max_graphs: int, budget_ratio, budget_order):
    max_graphs = max(0, int(max_graphs))
    if max_graphs <= 0:
        return {}

    ordered_budgets = []
    for budget in budget_order:
        if budget in budget_ratio and budget not in ordered_budgets:
            ordered_budgets.append(budget)
    for budget in budget_ratio:
        if budget not in ordered_budgets:
            ordered_budgets.append(budget)

    total_ratio = sum(float(budget_ratio[budget]) for budget in ordered_budgets)
    raw_slots = {
        budget: max_graphs * float(budget_ratio[budget]) / total_ratio
        for budget in ordered_budgets
    }
    slots = {budget: int(raw_slots[budget]) for budget in ordered_budgets}
    remaining = max_graphs - sum(slots.values())

    fractional_order = sorted(
        ordered_budgets,
        key=lambda budget: (
            -(raw_slots[budget] - slots[budget]),
            BUDGET_ORDER.get(budget, BUDGET_ORDER["unknown"]),
        ),
    )
    for budget in fractional_order[:remaining]:
        slots[budget] += 1
    return slots










def infer_adaptive_cost_thresholds(
    groups,
    medium_quantile: float,
    dense_quantile: float,
    sparse_backup_quantile: float,
):
    deltas = defaultdict(list)
    per_task = {}
    for task_key, items in groups.items():
        sorted_items = sorted(items, key=lambda item: selection_key(item[1], {}))
        if not sorted_items:
            continue
        sparse_items = [item for item in sorted_items if budget_label(item[1]) == "sparse"]
        anchor = min(sparse_items, key=lambda item: cost_score(item[1])) if sparse_items else sorted_items[0]
        anchor_cost = cost_score(anchor[1])
        per_task[task_key] = {
            "anchor_cost": anchor_cost,
            "anchor_budget": budget_label(anchor[1]),
            "has_sparse_anchor": bool(sparse_items),
        }
        for budget in ("sparse", "medium", "dense"):
            budget_items = [
                item for item in sorted_items
                if budget_label(item[1]) == budget and item[0] != anchor[0]
            ]
            if not budget_items:
                continue
            best_item = min(budget_items, key=lambda item: cost_score(item[1]))
            delta = cost_score(best_item[1]) - anchor_cost
            deltas[budget].append(delta)
            per_task[task_key][f"best_{budget}_delta"] = delta

    thresholds = {
        "sparse": empirical_quantile(deltas["sparse"], sparse_backup_quantile),
        "medium": empirical_quantile(deltas["medium"], medium_quantile),
        "dense": empirical_quantile(deltas["dense"], dense_quantile),
    }
    diagnostics = {
        "delta_counts": {budget: len(values) for budget, values in deltas.items()},
        "delta_quantiles": {
            "sparse": sparse_backup_quantile,
            "medium": medium_quantile,
            "dense": dense_quantile,
        },
        "delta_thresholds": thresholds,
        "per_task_anchor": per_task,
    }
    return thresholds, diagnostics


def add_selected_item(selected, seen_paths, item, reason: str):
    path, graph = item
    if path in seen_paths:
        return False
    selected.append((path, graph, reason))
    seen_paths.add(path)
    return True




def select_for_task(
    items,
    max_graphs: int,
    include_backup_budget: bool,
    policy_priority: Dict[str, int],
    selection_strategy: str,
    budget_order,
    budget_ratio,
    size_ratio,
    adaptive_thresholds,
    middle_cost_quantile: float,
    middle_cost_diversity_weight: float,
    middle_cost_stable_first: bool,
    posterior_reliable_min_correct_count: int,
    posterior_cost_quantile: float,
    posterior_min_temperature: float,
    reliable_diverse_context,
    reliable_diverse_config,
    rng: random.Random,
):
    return select_reliable_diverse_coreset(
        items,
        max_graphs=max_graphs,
        context=reliable_diverse_context,
        config=reliable_diverse_config,
        policy_priority=policy_priority,
    )


def main():
    args = parse_args()
    configure_label_context(args)
    args.pool_dir = [os.path.abspath(pool_dir) for pool_dir in args.pool_dir]
    args.output_dir = os.path.abspath(args.output_dir)
    if args.task_split_file:
        args.task_split_file = os.path.abspath(args.task_split_file)
    os.makedirs(args.output_dir, exist_ok=True)

    from experiment.role_aware_adapters import get_role_aware_adapter
    adapter = get_role_aware_adapter(args.domain)
    init_role_function_type_fallback(adapter.role_description)

    policy_priority = parse_policy_priority(args.prefer_role_policy)
    budget_order = parse_budget_order(args.budget_order)
    budget_ratio = parse_budget_ratio(args.target_budget_ratio)
    size_ratio = parse_budget_ratio(args.target_size_ratio)
    rng = random.Random(args.seed)
    groups = group_pool(
        args.pool_dir,
        export_all_reliable=args.export_all_reliable,
        reliable_min_correct_count=args.reliable_min_correct_count,
        include_all_outcomes=strategy_needs_all_pool_outcomes(args.selection_strategy),
        max_agents=args.max_agents,
    )
    reliable_diverse_context = build_reliable_diverse_context(
        groups,
        min_correct_count=args.reliable_diverse_min_correct_count,
    )
    reliable_diverse_config = derive_reliable_diverse_config(args, reliable_diverse_context)
    required_indices = required_task_indices(args.task_split_file, args.split_name, args.required_task_indices)
    required_keys = [str(index) for index in required_indices]
    missing_required = [key for key in required_keys if key not in groups]
    adaptive_thresholds, adaptive_diagnostics = infer_adaptive_cost_thresholds(
        groups,
        medium_quantile=args.medium_delta_quantile,
        dense_quantile=args.dense_delta_quantile,
        sparse_backup_quantile=args.sparse_backup_quantile,
    )

    selected_count = 0
    task_count = 0
    budget_counts = Counter()
    size_counts = Counter()
    loss_mass_by_budget = Counter()
    role_policy_counts = Counter()
    selection_reason_counts = Counter()
    source_budget_counts = Counter()
    source_size_budget_counts = Counter()
    source_legacy_budget_counts = Counter()
    source_legacy_size_budget_counts = Counter()
    source_communication_bucket_counts = Counter()
    source_communication_costs = []
    selected_size_budget_counts = Counter()
    selected_legacy_budget_counts = Counter()
    selected_legacy_size_budget_counts = Counter()
    selected_communication_bucket_counts = Counter()
    selected_communication_costs = []
    source_correct_count_counts = Counter()
    selected_correct_count_counts = Counter()
    selected_sft_weights = []
    source_success = 0
    source_reliable_candidate_count = 0
    source_diverse_reliable_candidate_count = 0

    for items in groups.values():
        source_success += len(items)
        for _, graph in items:
            if graph_correct_count(graph) >= int(args.posterior_reliable_min_correct_count):
                source_reliable_candidate_count += 1
            if graph_correct_count(graph) >= int(args.reliable_diverse_min_correct_count):
                source_diverse_reliable_candidate_count += 1
            source_correct_count_counts[str(graph_correct_count(graph))] += 1
            source_budget_counts[budget_label(graph)] += 1
            source_size_budget_counts[size_only_label(graph)] += 1
            source_legacy_budget_counts[legacy_budget_label(graph)] += 1
            source_legacy_size_budget_counts[legacy_size_only_label(graph)] += 1
            if LABEL_CONTEXT.get("communication_cost_thresholds") is not None:
                source_communication_bucket_counts[communication_label(graph)] += 1
                source_communication_costs.append(communication_cost_score(graph))

    for task_key, items in sorted(groups.items(), key=lambda kv: kv[0]):
        if args.export_all_reliable:
            selected = [
                (path, graph, f"all_reliable_min_correct_count_{args.reliable_min_correct_count}")
                for path, graph in items
            ]
        else:
            selected = select_for_task(
                items,
                max_graphs=max(0, int(args.max_graphs_per_task)),
                include_backup_budget=args.include_backup_budget,
                policy_priority=policy_priority,
                selection_strategy=args.selection_strategy,
                budget_order=budget_order,
                budget_ratio=budget_ratio,
                size_ratio=size_ratio,
                adaptive_thresholds=adaptive_thresholds,
                middle_cost_quantile=args.middle_cost_quantile,
                middle_cost_diversity_weight=args.middle_cost_diversity_weight,
                middle_cost_stable_first=args.middle_cost_stable_first,
                posterior_reliable_min_correct_count=args.posterior_reliable_min_correct_count,
                posterior_cost_quantile=args.posterior_cost_quantile,
                posterior_min_temperature=args.posterior_min_temperature,
                reliable_diverse_context=reliable_diverse_context,
                reliable_diverse_config=reliable_diverse_config,
                rng=rng,
            )
        if not selected:
            continue
        sft_weights = reliable_diverse_sft_weights_for_selected(
            selected,
            reliable_diverse_context,
            reliable_diverse_config,
        )
        task_count += 1
        for rank, selected_item in enumerate(selected, start=1):
            if len(selected_item) == 3:
                source_path, graph, selection_reason = selected_item
            else:
                source_path, graph = selected_item
                selection_reason = args.selection_strategy
            selected_budget = budget_label(graph)
            selected_size_budget = size_only_label(graph)
            selected_legacy_budget = legacy_budget_label(graph)
            selected_legacy_size_budget = legacy_size_only_label(graph)
            selected_communication_cost = None
            selected_communication_bucket = None
            if LABEL_CONTEXT.get("communication_cost_thresholds") is not None:
                selected_communication_cost = communication_cost_score(graph)
                selected_communication_bucket = communication_label(graph)
            graph.source_stage = "role_aware_sft_distilled"
            graph.selection_mode = (
                "adaptive_cost_gated_v1"
                if args.selection_strategy == "adaptive_cost_gated"
                else "target_size_ratio_v1"
                if args.selection_strategy == "target_size_ratio"
                else "reliable_diverse_coreset_v1"
                if args.selection_strategy == "reliable_diverse_coreset"
                else "role_aware_distilled_v1"
            )
            graph.rank_within_task = rank
            graph.source_pool_path = source_path
            graph.source_budget_label = selected_budget
            graph.selection_budget = selected_budget
            graph.selection_size_budget = selected_size_budget
            graph.selection_label_mode = active_label_mode()
            graph.selection_legacy_budget = selected_legacy_budget
            graph.selection_legacy_size_budget = selected_legacy_size_budget
            graph.selection_reason = selection_reason
            graph.selection_cost_score = float(cost_score(graph))
            graph.selection_legacy_cost_score = float(legacy_cost_score(graph))
            graph.sft_weight = float(sft_weights[rank - 1])
            if selected_communication_cost is not None:
                graph.selection_communication_cost = float(selected_communication_cost)
                graph.selection_communication_bucket = selected_communication_bucket
            out_name = f"roleaware_sft_q{task_key}_r{rank}_{selected_size_budget}.pt"
            save_graph(graph, os.path.join(args.output_dir, out_name))
            selected_count += 1
            budget_counts[selected_budget] += 1
            selected_size_budget_counts[selected_size_budget] += 1
            selected_legacy_budget_counts[selected_legacy_budget] += 1
            selected_legacy_size_budget_counts[selected_legacy_size_budget] += 1
            if selected_communication_bucket is not None:
                selected_communication_bucket_counts[selected_communication_bucket] += 1
                selected_communication_costs.append(float(selected_communication_cost))
            size_counts[f"{graph_num_nodes(graph)}n_{graph_num_edges(graph)}e"] += 1
            loss_mass_by_budget[selected_budget] += graph_num_nodes(graph) + graph_num_edges(graph)
            role_policy_counts[str(getattr(graph, "role_policy", "unknown"))] += 1
            selection_reason_counts[selection_reason] += 1
            selected_correct_count_counts[str(graph_correct_count(graph))] += 1
            selected_sft_weights.append(float(graph.sft_weight))

    summary = {
        "domain": args.domain,
        "pool_dir": args.pool_dir,
        "output_dir": args.output_dir,
        "timestamp": args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        "source_pool_graphs": source_success,
        "source_success_graphs": source_success,
        "source_reliable_candidate_graphs": source_reliable_candidate_count,
        "source_reliable_diverse_candidate_graphs": source_diverse_reliable_candidate_count,
        "source_task_groups": len(groups),
        "task_split_file": args.task_split_file,
        "split_name": args.split_name,
        "required_task_groups": len(required_keys),
        "missing_required_task_groups": missing_required,
        "selected_graphs": selected_count,
        "selected_task_groups": task_count,
        "max_graphs_per_task": args.max_graphs_per_task,
        "export_all_reliable": bool(args.export_all_reliable),
        "reliable_min_correct_count": int(args.reliable_min_correct_count),
        "selection_strategy": args.selection_strategy,
        "selection_reads_all_pool_outcomes": bool(
            strategy_needs_all_pool_outcomes(args.selection_strategy)
        ),
        "label_context": label_context_summary(),
        "include_backup_budget": args.include_backup_budget,
        "budget_order": budget_order,
        "target_budget_ratio": args.target_budget_ratio,
        "target_size_ratio": args.target_size_ratio,
        "medium_delta_quantile": args.medium_delta_quantile,
        "dense_delta_quantile": args.dense_delta_quantile,
        "sparse_backup_quantile": args.sparse_backup_quantile,
        "middle_cost_quantile": args.middle_cost_quantile,
        "middle_cost_diversity_weight": args.middle_cost_diversity_weight,
        "middle_cost_stable_first": args.middle_cost_stable_first,
        "posterior_reliable_min_correct_count": args.posterior_reliable_min_correct_count,
        "posterior_cost_quantile": args.posterior_cost_quantile,
        "posterior_min_temperature": args.posterior_min_temperature,
        "reliable_diverse_config": reliable_diverse_config,
        "reliable_diverse_context": reliable_diverse_context_summary(reliable_diverse_context),
        "adaptive_cost_thresholds": adaptive_thresholds,
        "adaptive_cost_diagnostics": adaptive_diagnostics,
        "prefer_role_policy": args.prefer_role_policy,
        "source_budget_counts": dict(source_budget_counts),
        "source_size_budget_counts": dict(source_size_budget_counts),
        "source_legacy_budget_counts": dict(source_legacy_budget_counts),
        "source_legacy_size_budget_counts": dict(source_legacy_size_budget_counts),
        "source_communication_bucket_counts": dict(source_communication_bucket_counts),
        "source_communication_cost_summary": summarize_numeric_values(source_communication_costs),
        "source_correct_count_counts": dict(source_correct_count_counts),
        "selected_budget_counts": dict(budget_counts),
        "selected_size_budget_counts": dict(selected_size_budget_counts),
        "selected_legacy_budget_counts": dict(selected_legacy_budget_counts),
        "selected_legacy_size_budget_counts": dict(selected_legacy_size_budget_counts),
        "selected_communication_bucket_counts": dict(selected_communication_bucket_counts),
        "selected_communication_cost_summary": summarize_numeric_values(selected_communication_costs),
        "selected_correct_count_counts": dict(selected_correct_count_counts),
        "selected_sft_weight_summary": summarize_numeric_values(selected_sft_weights),
        "selected_size_counts": dict(size_counts),
        "selected_loss_mass_by_budget": dict(loss_mass_by_budget),
        "selected_role_policy_counts": dict(role_policy_counts),
        "selected_reason_counts": dict(selection_reason_counts),
    }
    with open(os.path.join(args.output_dir, "role_aware_sft_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved distilled SFT data to: {args.output_dir}")


if __name__ == "__main__":
    main()
