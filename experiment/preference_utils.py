import json
import math
import os
import random
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.utils.data

from experiment.mmlu.role_scoring import compute_role_diversity_score


ROLE_FUNCTION_TYPE_FALLBACK = {
    "Knowlegable Expert": "general_solver",
    "Critic": "verifier",
    "Mathematician": "formal_reasoner",
    "Psychologist": "domain_specialist",
    "Historian": "context_specialist",
    "Doctor": "domain_specialist",
}


def extract_task_key(graph):
    question = graph.graph.get('question')
    if question:
        return question.strip()

    task_embedding = graph.graph.get('task_embedding')
    if task_embedding is None:
        return None

    if isinstance(task_embedding, torch.Tensor):
        task_embedding = task_embedding.detach().cpu().numpy()
    task_embedding = np.asarray(task_embedding).reshape(-1)
    rounded = np.round(task_embedding[:32], 6)
    return tuple(rounded.tolist())


def extract_task_embeddings(graphs, device):
    task_embedding_tensors = []
    for idx, graph in enumerate(graphs):
        task_embedding = graph.graph.get('task_embedding', getattr(graph, 'task_embedding', None))
        if task_embedding is None:
            raise ValueError(
                f"Graph {idx} is missing task_embedding. "
                "Preference training requires each graph to store the task embedding."
            )

        if isinstance(task_embedding, torch.Tensor):
            task_embedding_tensors.append(task_embedding.to(device))
        else:
            task_embedding_tensors.append(torch.tensor(task_embedding, device=device).float())

    return torch.stack(task_embedding_tensors)


def compute_graph_preference_score(
    graph,
    correctness_weight=1000.0,
    edge_weight=10.0,
    node_weight=1.0,
    token_weight=1e-4,
    use_role_score=False,
    role_score_weight=1.0,
):
    is_correct = float(bool(graph.graph.get('is_correct', False)))
    num_edges = float(graph.number_of_edges())
    num_nodes = float(graph.number_of_nodes())
    token_cost = float(graph.graph.get('total_tokens', graph.graph.get('token_cost', 0.0)) or 0.0)

    score = (
        correctness_weight * is_correct
        - edge_weight * num_edges
        - node_weight * num_nodes
        - token_weight * token_cost
    )
    if use_role_score:
        score += float(role_score_weight) * compute_role_diversity_score(graph)
    return score


def compute_graph_cost_score(graph, edge_weight=10.0, node_weight=1.0, token_weight=1e-4):
    num_edges = float(graph.number_of_edges())
    num_nodes = float(graph.number_of_nodes())
    token_cost = float(graph.graph.get('total_tokens', graph.graph.get('token_cost', 0.0)) or 0.0)
    return edge_weight * num_edges + node_weight * num_nodes + token_weight * token_cost


def _generic_graph_num_nodes(graph):
    number_of_nodes = getattr(graph, 'number_of_nodes', None)
    if callable(number_of_nodes):
        return int(number_of_nodes())
    num_nodes = getattr(graph, 'num_nodes', None)
    if num_nodes is not None:
        try:
            return int(num_nodes)
        except (TypeError, ValueError):
            pass
    nodes = getattr(graph, 'nodes', None)
    if callable(nodes):
        return len(list(nodes()))
    x = getattr(graph, 'x', None)
    if x is not None:
        try:
            return len(x)
        except TypeError:
            pass
    return 0


def _generic_graph_edge_pairs(graph):
    edges = getattr(graph, 'edges', None)
    if callable(edges):
        return [(int(src), int(dst)) for src, dst in edges()]

    edge_index = getattr(graph, 'edge_index', None)
    if edge_index is None:
        return []
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.detach().cpu().numpy()
    edge_index = np.asarray(edge_index)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        return []
    return [
        (int(edge_index[0, idx]), int(edge_index[1, idx]))
        for idx in range(edge_index.shape[1])
    ]


def _generic_graph_num_edges(graph):
    number_of_edges = getattr(graph, 'number_of_edges', None)
    if callable(number_of_edges):
        return int(number_of_edges())
    edge_index = getattr(graph, 'edge_index', None)
    if edge_index is not None:
        try:
            return int(edge_index.shape[1])
        except (AttributeError, TypeError, IndexError):
            return len(_generic_graph_edge_pairs(graph))
    edges = getattr(graph, 'edges', None)
    if callable(edges):
        return len(list(edges()))
    return 0


def graph_adjacency_matrix(graph):
    num_nodes = _generic_graph_num_nodes(graph)
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for src, dst in _generic_graph_edge_pairs(graph):
        if 0 <= src < num_nodes and 0 <= dst < num_nodes:
            adjacency[src, dst] = 1.0
    return adjacency


def compute_graph_communication_cost(
    graph,
    num_rounds=3,
    temporal_mode='spatial',
    final_history_mode='full',
    include_self_memory=True,
    propagation_decay=1.0,
    call_weight=1.0,
    communication_weight=1.0,
    final_weight=1.0,
):
    """Estimate run-time communication exposure with multi-round propagation."""
    num_nodes = _generic_graph_num_nodes(graph)
    if num_nodes <= 0:
        return 0.0

    rounds = max(1, int(num_rounds))
    adjacency = graph_adjacency_matrix(graph)
    identity = np.eye(num_nodes, dtype=np.float64)

    exposure = np.ones(num_nodes, dtype=np.float64)
    communication_cost = 0.0
    history_cost = float(exposure.sum())

    for round_idx in range(1, rounds):
        if temporal_mode == 'none':
            temporal = np.zeros_like(adjacency)
        elif temporal_mode == 'self':
            temporal = identity
        elif temporal_mode == 'spatial':
            temporal = adjacency.copy()
            if include_self_memory:
                temporal = temporal + identity
        elif temporal_mode == 'full':
            temporal = np.ones((num_nodes, num_nodes), dtype=np.float64) - identity
            if include_self_memory:
                temporal = temporal + identity
        else:
            raise ValueError(f"Unknown temporal_mode: {temporal_mode}")

        incoming = temporal.T @ exposure
        communication_cost += float(incoming.sum())
        exposure = 1.0 + float(propagation_decay) * incoming
        history_cost += float(exposure.sum())

    final_cost = float(exposure.sum())
    if final_history_mode == 'full':
        final_cost += history_cost
    elif final_history_mode == 'last':
        final_cost += float(exposure.sum())
    elif final_history_mode != 'none':
        raise ValueError(f"Unknown final_history_mode: {final_history_mode}")

    call_cost = float(rounds * num_nodes)
    return (
        float(call_weight) * call_cost
        + float(communication_weight) * communication_cost
        + float(final_weight) * final_cost
    )


def graph_communication_profile(
    graph,
    num_rounds=3,
    temporal_mode='spatial',
    final_history_mode='full',
    include_self_memory=True,
    propagation_decay=1.0,
    call_weight=1.0,
    communication_weight=1.0,
    final_weight=1.0,
):
    return {
        'nodes': int(_generic_graph_num_nodes(graph)),
        'edges': int(_generic_graph_num_edges(graph)),
        'size': f"{_generic_graph_num_nodes(graph)}n/{_generic_graph_num_edges(graph)}e",
        'communication_cost': float(compute_graph_communication_cost(
            graph,
            num_rounds=num_rounds,
            temporal_mode=temporal_mode,
            final_history_mode=final_history_mode,
            include_self_memory=include_self_memory,
            propagation_decay=propagation_decay,
            call_weight=call_weight,
            communication_weight=communication_weight,
            final_weight=final_weight,
        )),
    }


def assign_communication_cost_buckets(costs, labels=('sparse', 'medium', 'dense')):
    if not costs:
        return []
    values = np.asarray(costs, dtype=np.float64)
    order = np.argsort(values, kind='mergesort')
    buckets = [None] * len(values)
    label_count = len(labels)
    for rank, idx in enumerate(order):
        label_idx = min(int(rank * label_count / len(values)), label_count - 1)
        buckets[int(idx)] = labels[label_idx]
    return buckets


def summarize_numeric_values(values):
    if not values:
        return {
            'count': 0,
            'min': None,
            'max': None,
            'mean': None,
            'p25': None,
            'p50': None,
            'p75': None,
        }
    values = np.asarray(values, dtype=np.float64)
    return {
        'count': int(values.size),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'mean': float(np.mean(values)),
        'p25': float(np.quantile(values, 0.25)),
        'p50': float(np.quantile(values, 0.50)),
        'p75': float(np.quantile(values, 0.75)),
    }


def build_communication_cost_thresholds(
    costs,
    quantile_points=(1.0 / 3.0, 2.0 / 3.0),
    labels=('sparse', 'medium', 'dense'),
):
    if len(labels) < 2:
        raise ValueError("At least two communication bucket labels are required")
    if len(quantile_points) != len(labels) - 1:
        raise ValueError(
            "Number of quantile points must be one less than number of labels"
        )
    if not costs:
        raise ValueError("Cannot build communication thresholds from an empty cost list")
    values = np.asarray(costs, dtype=np.float64)
    thresholds = [
        float(np.quantile(values, float(point)))
        for point in quantile_points
    ]
    return {
        'labels': list(labels),
        'thresholds': thresholds,
        'quantile_points': [float(point) for point in quantile_points],
    }


def normalize_communication_cost_thresholds(thresholds):
    if thresholds is None:
        return None
    if isinstance(thresholds, (list, tuple)):
        thresholds = {
            'labels': ['sparse', 'medium', 'dense'],
            'thresholds': list(thresholds),
        }
    if not isinstance(thresholds, dict):
        raise TypeError("communication thresholds must be a dict or list")
    if 'thresholds' not in thresholds:
        raise ValueError("communication thresholds must contain a 'thresholds' field")

    labels = list(thresholds.get('labels') or ['sparse', 'medium', 'dense'])
    threshold_values = [float(value) for value in thresholds['thresholds']]
    if len(labels) != len(threshold_values) + 1:
        raise ValueError(
            "communication threshold labels must have exactly one more item "
            "than thresholds"
        )
    normalized = dict(thresholds)
    normalized['labels'] = labels
    normalized['thresholds'] = threshold_values
    if 'quantile_points' in normalized:
        normalized['quantile_points'] = [
            float(value) for value in normalized['quantile_points']
        ]
    return normalized


def load_communication_cost_thresholds(path):
    with open(path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    return normalize_communication_cost_thresholds(payload)


def communication_bucket_from_cost(cost, thresholds):
    thresholds = normalize_communication_cost_thresholds(thresholds)
    labels = thresholds['labels']
    for idx, threshold in enumerate(thresholds['thresholds']):
        if float(cost) <= threshold:
            return labels[idx]
    return labels[-1]


def graph_communication_bucket(graph, thresholds, **communication_cost_kwargs):
    cost = compute_graph_communication_cost(graph, **communication_cost_kwargs)
    return communication_bucket_from_cost(cost, thresholds)


def make_graph_cost_fn(cost_model='legacy', communication_cost_kwargs=None):
    cost_model = str(cost_model or 'legacy')
    communication_cost_kwargs = dict(communication_cost_kwargs or {})
    if cost_model == 'legacy':
        return compute_graph_cost_score
    if cost_model == 'communication':
        return lambda graph: compute_graph_communication_cost(
            graph,
            **communication_cost_kwargs,
        )
    raise ValueError(f"Unsupported cost_model: {cost_model}")


def make_graph_bucket_fn(
    cost_model='legacy',
    communication_cost_kwargs=None,
    communication_cost_thresholds=None,
):
    thresholds = normalize_communication_cost_thresholds(communication_cost_thresholds)
    if str(cost_model or 'legacy') == 'communication' and thresholds is not None:
        communication_cost_kwargs = dict(communication_cost_kwargs or {})
        return lambda graph: graph_communication_bucket(
            graph,
            thresholds,
            **communication_cost_kwargs,
        )
    return graph_size_only_label


def graph_budget_label(graph):
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    mode = graph.graph.get('mode')

    if num_nodes <= 3 and num_edges <= 2:
        return 'sparse'
    if num_nodes >= 5 or mode in {'FullConnected', 'Mesh'} or num_edges >= num_nodes + 2:
        return 'dense'
    return 'medium'


def graph_size_only_label(graph):
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()

    if num_nodes <= 3 and num_edges <= 2:
        return 'sparse'
    if num_nodes >= 5 or num_edges >= num_nodes + 2:
        return 'dense'
    return 'medium'


def graph_size_signature(graph):
    return f"{graph.number_of_nodes()}n/{graph.number_of_edges()}e"


def graph_source_stage(graph):
    return str(graph.graph.get('source_stage', 'unknown'))


def graph_metadata_get(graph, key, default=None):
    if hasattr(graph, 'graph') and isinstance(graph.graph, dict):
        return graph.graph.get(key, default)
    return getattr(graph, key, default)


def graph_metadata_set(graph, key, value):
    if hasattr(graph, 'graph') and isinstance(graph.graph, dict):
        graph.graph[key] = value
    else:
        setattr(graph, key, value)


def graph_task_key_for_prior(graph):
    question = graph_metadata_get(graph, 'question')
    if question:
        return str(question).strip()

    for key in ('dataset_idx', 'question_id', 'task_id', 'task_key'):
        value = graph_metadata_get(graph, key)
        if value is not None:
            return f"{key}:{value}"

    task_embedding = graph_metadata_get(graph, 'task_embedding')
    if task_embedding is None:
        return None
    if isinstance(task_embedding, torch.Tensor):
        task_embedding = task_embedding.detach().cpu().numpy()
    task_embedding = np.asarray(task_embedding).reshape(-1)
    rounded = np.round(task_embedding[:32], 6)
    return tuple(rounded.tolist())


def graph_role_order_for_prior(graph):
    nodes = getattr(graph, 'nodes', None)
    if callable(nodes):
        roles = []
        for node_id in sorted(graph.nodes()):
            node_payload = graph.nodes[node_id]
            if isinstance(node_payload, dict):
                roles.append(str(node_payload.get('role', 'Unknown')))
            else:
                roles.append(str(node_payload))
        return roles

    x = getattr(graph, 'x', None)
    if x is not None:
        roles = []
        for item in x:
            if isinstance(item, dict):
                roles.append(str(item.get('role', 'Unknown')))
            else:
                roles.append(str(item))
        return roles
    return []


def graph_edge_pairs_for_prior(graph):
    edges = getattr(graph, 'edges', None)
    if callable(edges):
        return sorted((int(src), int(dst)) for src, dst in graph.edges())

    edge_index = getattr(graph, 'edge_index', None)
    if edge_index is None:
        return []
    if isinstance(edge_index, torch.Tensor):
        edge_index = edge_index.detach().cpu().numpy()
    edge_index = np.asarray(edge_index)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        return []
    return sorted(
        (int(edge_index[0, idx]), int(edge_index[1, idx]))
        for idx in range(edge_index.shape[1])
    )


def graph_structure_signature_for_prior(graph):
    return (
        tuple(graph_role_order_for_prior(graph)),
        tuple(graph_edge_pairs_for_prior(graph)),
    )


def graph_role_function_sequence_for_prior(graph):
    role_function_types = graph_metadata_get(graph, 'role_function_types')
    mapping = dict(ROLE_FUNCTION_TYPE_FALLBACK)
    if isinstance(role_function_types, dict):
        mapping.update({str(key): str(value) for key, value in role_function_types.items()})
    return tuple(
        mapping.get(role, role)
        for role in graph_role_order_for_prior(graph)
    )


def graph_workflow_features_for_prior(graph):
    roles = graph_role_order_for_prior(graph)
    function_types = graph_role_function_sequence_for_prior(graph)
    verifier_positions = [
        idx
        for idx, (role, function_type) in enumerate(zip(roles, function_types))
        if role == "Critic" or function_type == "verifier"
    ]
    last_verifier = verifier_positions[-1] if verifier_positions else None
    starts_nonverifier = bool(
        function_types and function_types[0] != "verifier" and roles[0] != "Critic"
    )
    verifier_in_last2 = (
        last_verifier is not None
        and last_verifier >= max(0, len(function_types) - 2)
    )
    solver_before_verifier = False
    if last_verifier is not None:
        solver_before_verifier = any(
            function_type != "verifier" and role != "Critic"
            for role, function_type in zip(
                roles[:last_verifier],
                function_types[:last_verifier],
            )
        )
    return {
        'has_verifier': bool(verifier_positions),
        'verifier_in_last2': bool(verifier_in_last2),
        'solver_before_verifier': bool(solver_before_verifier),
        'workflow_reasonable': bool(
            starts_nonverifier and verifier_in_last2 and solver_before_verifier
        ),
    }


def graph_workflow_key_for_prior(graph):
    workflow = graph_workflow_features_for_prior(graph)
    return (
        graph_role_function_sequence_for_prior(graph),
        bool(workflow['has_verifier']),
        bool(workflow['verifier_in_last2']),
        bool(workflow['solver_before_verifier']),
    )


def graph_correct_count(graph, default_correct_count=1):
    value = graph_metadata_get(graph, 'correct_count')
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0
    if bool(graph_metadata_get(graph, 'is_correct', False)):
        return int(default_correct_count)
    return 0


def graph_execution_repeats(graph):
    value = graph_metadata_get(graph, 'execution_repeats', 1)
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def graph_stability_label(graph, default_correct_count=1):
    is_correct = bool(graph_metadata_get(graph, 'is_correct', False))
    correct_count = graph_correct_count(graph, default_correct_count=default_correct_count)
    repeats = graph_execution_repeats(graph)

    if not is_correct:
        if correct_count > 0:
            return 'unstable_nonmajority'
        return 'failed'
    if repeats <= 1:
        return 'single_correct'
    if correct_count >= repeats:
        return 'stable_correct'
    return 'majority_correct'


def graph_structure_signature(graph):
    roles = tuple(graph.nodes[n].get('role', 'Unknown') for n in sorted(graph.nodes()))
    edges = tuple(sorted((int(u), int(v)) for u, v in graph.edges()))
    return roles, edges


def load_task_difficulty_lookup(difficulty_json):
    with open(difficulty_json, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    lookup = {}
    for item in payload.get('task_summaries', []):
        task_key = item.get('task_key')
        if not task_key:
            continue
        lookup[task_key.strip()] = {
            'difficulty_label': item.get('difficulty_label', 'unknown'),
            'target_budget': item.get('target_budget', 'unknown'),
            'overall_success_rate': item.get('overall_success_rate'),
        }
    return lookup


def _sort_by_cost(graphs, cost_fn=None):
    cost_fn = cost_fn or compute_graph_cost_score
    return sorted(graphs, key=cost_fn)


def _deduplicate_graphs(graphs):
    unique = []
    seen = set()
    for graph in graphs:
        signature = graph_structure_signature(graph)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(graph)
    return unique


def _make_pair(
    winner,
    loser,
    task_key,
    pair_type,
    difficulty_label,
    target_budget,
    sft_weight_multiplier=1.0,
    default_correct_count=1,
):
    return {
        'winner': winner,
        'loser': loser,
        'winner_score': compute_graph_preference_score(winner),
        'loser_score': compute_graph_preference_score(loser),
        'task_key': task_key,
        'pair_type': pair_type,
        'difficulty_label': difficulty_label,
        'target_budget': target_budget,
        'winner_budget': graph_budget_label(winner),
        'loser_budget': graph_budget_label(loser),
        'winner_is_correct': bool(winner.graph.get('is_correct', False)),
        'loser_is_correct': bool(loser.graph.get('is_correct', False)),
        'winner_correct_count': graph_correct_count(
            winner, default_correct_count=default_correct_count,
        ),
        'loser_correct_count': graph_correct_count(
            loser, default_correct_count=default_correct_count,
        ),
        'winner_stability': graph_stability_label(
            winner, default_correct_count=default_correct_count,
        ),
        'loser_stability': graph_stability_label(
            loser, default_correct_count=default_correct_count,
        ),
        'sft_weight_multiplier': float(sft_weight_multiplier),
    }


def _append_pairs(preference_pairs, added_signatures, candidates, limit):
    if limit <= 0:
        return 0
    added = 0
    for pair in candidates:
        signature = (
            pair['task_key'],
            graph_structure_signature(pair['winner']),
            graph_structure_signature(pair['loser']),
            pair['pair_type'],
        )
        if signature in added_signatures:
            continue
        added_signatures.add(signature)
        preference_pairs.append(pair)
        added += 1
        if added >= limit:
            break
    return added


def compute_model_scores_for_graphs(model, graphs, batch_size=32):
    model.eval()
    score_lookup = {}
    batch_size = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            batch_graphs = graphs[start:start + batch_size]
            task_embeddings = extract_task_embeddings(batch_graphs, model.args.device)
            scores, _ = model.score_graphs(batch_graphs, task_embeddings)
            for graph, score in zip(batch_graphs, scores.detach().cpu().tolist()):
                score_lookup[id(graph)] = float(score)
    return score_lookup


def _graph_structural_cost(graph):
    return float(graph.number_of_nodes() + graph.number_of_edges())


def _make_boundary_pair(
    winner,
    loser,
    task_key,
    pair_type,
    model_scores,
    sft_weight_multiplier=1.0,
    default_correct_count=1,
):
    winner_model_score = float(model_scores[id(winner)])
    loser_model_score = float(model_scores[id(loser)])
    model_margin = winner_model_score - loser_model_score
    pair = _make_pair(
        winner,
        loser,
        task_key,
        pair_type,
        'not_used',
        'not_used',
        sft_weight_multiplier=sft_weight_multiplier,
        default_correct_count=default_correct_count,
    )
    pair.update({
        'winner_score': winner_model_score,
        'loser_score': loser_model_score,
        'winner_model_score': winner_model_score,
        'loser_model_score': loser_model_score,
        'model_margin': model_margin,
        'abs_model_margin': abs(model_margin),
        'winner_size': graph_size_signature(winner),
        'loser_size': graph_size_signature(loser),
    })
    return pair


def _annotate_pair_cost(pair, cost_fn, cost_model='legacy', bucket_fn=None):
    winner_cost = float(cost_fn(pair['winner']))
    loser_cost = float(cost_fn(pair['loser']))
    pair.update({
        'cost_model': str(cost_model or 'legacy'),
        'winner_pair_cost': winner_cost,
        'loser_pair_cost': loser_cost,
        'pair_cost_gap': loser_cost - winner_cost,
    })
    if bucket_fn is not None:
        pair.update({
            'winner_cost_bucket': bucket_fn(pair['winner']),
            'loser_cost_bucket': bucket_fn(pair['loser']),
        })
    return pair


def _resolve_sft_prior_summary_path(path):
    if not path:
        return None
    if os.path.isdir(path):
        candidate = os.path.join(path, 'role_aware_sft_summary.json')
        if os.path.exists(candidate):
            return candidate
    if os.path.isfile(path):
        return path
    raise FileNotFoundError(f"SFT prior summary not found: {path}")


def _load_graph_for_prior(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def _safe_float(value, default=0.0):
    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value, default=0):
    try:
        if value is None:
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _iter_sft_prior_graph_dirs(summary, summary_path):
    dirs = []
    output_dir = summary.get('output_dir')
    if output_dir:
        dirs.append(output_dir)
    if summary_path:
        dirs.append(os.path.dirname(os.path.abspath(summary_path)))

    unique_dirs = []
    seen = set()
    for raw_dir in dirs:
        if not raw_dir:
            continue
        graph_dir = raw_dir
        if not os.path.isabs(graph_dir) and summary_path:
            graph_dir = os.path.abspath(
                os.path.join(os.path.dirname(os.path.abspath(summary_path)), graph_dir)
            )
        if graph_dir in seen or not os.path.isdir(graph_dir):
            continue
        seen.add(graph_dir)
        unique_dirs.append(graph_dir)
    return unique_dirs


def load_sft_prior_context(path=None, weight_power=2.0, clip_min=None, clip_max=None):
    summary_path = _resolve_sft_prior_summary_path(path)
    if summary_path is None:
        return None
    with open(summary_path, 'r', encoding='utf-8') as handle:
        summary = json.load(handle)

    graph_weight_lookup = {}
    loaded_graphs = 0
    for graph_dir in _iter_sft_prior_graph_dirs(summary, summary_path):
        for name in sorted(os.listdir(graph_dir)):
            if not name.endswith('.pt'):
                continue
            graph_path = os.path.join(graph_dir, name)
            graph = _load_graph_for_prior(graph_path)
            task_key = graph_task_key_for_prior(graph)
            if task_key is None:
                continue
            signature = graph_structure_signature_for_prior(graph)
            raw_weight = _safe_float(graph_metadata_get(graph, 'sft_weight', 1.0), 1.0)
            graph_weight_lookup[(task_key, signature)] = max(raw_weight, 1e-8)
            loaded_graphs += 1

    config = dict(summary.get('reliable_diverse_config') or {})
    context = dict(summary.get('reliable_diverse_context') or {})
    label_context = dict(summary.get('label_context') or {})
    cost_config = dict(label_context.get('communication_cost_config') or {})
    thresholds = normalize_communication_cost_thresholds(
        label_context.get('communication_cost_thresholds')
    )
    if thresholds is not None:
        cost_fn = make_graph_cost_fn(
            cost_model='communication',
            communication_cost_kwargs=cost_config,
        )
    else:
        cost_fn = compute_graph_cost_score

    resolved_clip_min = clip_min
    resolved_clip_max = clip_max
    if resolved_clip_min is None:
        resolved_clip_min = config.get('sft_weight_clip_min')
    if resolved_clip_max is None:
        resolved_clip_max = config.get('sft_weight_clip_max')

    return {
        'summary_path': summary_path,
        'summary': summary,
        'config': config,
        'context': context,
        'label_context': label_context,
        'cost_fn': cost_fn,
        'graph_weight_lookup': graph_weight_lookup,
        'loaded_graphs': int(loaded_graphs),
        'weight_power': float(weight_power),
        'clip_min': resolved_clip_min,
        'clip_max': resolved_clip_max,
    }


def compute_sft_prior_score(graph, sft_prior_context):
    if not sft_prior_context:
        return 0.0

    task_key = graph_task_key_for_prior(graph)
    signature = graph_structure_signature_for_prior(graph)
    raw_weight = sft_prior_context.get('graph_weight_lookup', {}).get(
        (task_key, signature)
    )

    context = sft_prior_context.get('context') or {}
    config = sft_prior_context.get('config') or {}
    cost_fn = sft_prior_context.get('cost_fn') or compute_graph_cost_score
    repeats = max(1, graph_execution_repeats(graph))
    reliability = (
        float(graph_correct_count(graph, default_correct_count=0)) + 1.0
    ) / (float(repeats) + 2.0)
    workflow = graph_workflow_features_for_prior(graph)
    workflow_weight = _safe_float(config.get('workflow_weight'), 0.0)
    workflow_score = (
        workflow_weight * float(workflow['workflow_reasonable'])
        + 0.6 * workflow_weight * float(workflow['verifier_in_last2'])
    )
    target_cost = context.get('cost_q50')
    cost_iqr = max(_safe_float(context.get('cost_iqr'), 1.0), 1.0)
    cost_penalty = 0.0
    if target_cost is not None:
        cost_penalty = (
            _safe_float(config.get('cost_center_weight'), 0.0)
            * abs(float(cost_fn(graph)) - _safe_float(target_cost, 0.0))
            / cost_iqr
        )
    score = 2.0 * reliability + workflow_score - cost_penalty
    if raw_weight is not None:
        score += math.log(max(float(raw_weight), 1e-8))
    return score


def annotate_graphs_with_sft_prior(graphs, sft_prior_context):
    if not sft_prior_context:
        return {'enabled': False}

    task_groups = defaultdict(list)
    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is not None:
            task_groups[task_key].append(graph)

    clip_min = sft_prior_context.get('clip_min')
    clip_max = sft_prior_context.get('clip_max')
    weight_power = float(sft_prior_context.get('weight_power', 1.0))
    matched = 0
    all_weights = []
    all_scores = []

    for task_key, task_graphs in task_groups.items():
        scores = [
            compute_sft_prior_score(graph, sft_prior_context)
            for graph in task_graphs
        ]
        if not scores:
            continue
        max_score = max(scores)
        raw_weights = [math.exp(score - max_score) for score in scores]
        total = sum(raw_weights)
        if total <= 0:
            normalized = [1.0 for _ in task_graphs]
        else:
            normalized = [
                len(task_graphs) * weight / total
                for weight in raw_weights
            ]
        if clip_min is not None:
            normalized = [max(weight, _safe_float(clip_min, weight)) for weight in normalized]
        if clip_max is not None:
            normalized = [min(weight, _safe_float(clip_max, weight)) for weight in normalized]
        mean_weight = sum(normalized) / float(max(len(normalized), 1))
        if mean_weight > 0:
            normalized = [weight / mean_weight for weight in normalized]

        for graph, score, weight in zip(task_graphs, scores, normalized):
            task_id = graph_task_key_for_prior(graph)
            signature = graph_structure_signature_for_prior(graph)
            is_matched = (
                task_id,
                signature,
            ) in sft_prior_context.get('graph_weight_lookup', {})
            matched += int(is_matched)
            powered_weight = max(float(weight), 1e-8) ** weight_power
            graph_metadata_set(graph, 'sft_prior_score', float(score))
            graph_metadata_set(graph, 'sft_prior_weight', float(weight))
            graph_metadata_set(graph, 'sft_prior_weight_powered', float(powered_weight))
            graph_metadata_set(graph, 'sft_prior_matched_sft_graph', bool(is_matched))
            graph_metadata_set(graph, 'sft_prior_workflow_key', repr(graph_workflow_key_for_prior(graph)))
            all_weights.append(float(weight))
            all_scores.append(float(score))

    return {
        'enabled': True,
        'summary_path': sft_prior_context.get('summary_path'),
        'loaded_sft_graphs': int(sft_prior_context.get('loaded_graphs', 0)),
        'annotated_graphs': int(len(all_weights)),
        'matched_sft_graphs': int(matched),
        'weight_power': weight_power,
        'weight_summary': summarize_numeric_values(all_weights),
        'score_summary': summarize_numeric_values(all_scores),
    }


def graph_sft_prior_score(graph):
    return _safe_float(graph_metadata_get(graph, 'sft_prior_score', 0.0), 0.0)


def graph_sft_prior_weight_powered(graph):
    return max(_safe_float(graph_metadata_get(graph, 'sft_prior_weight_powered', 1.0), 1.0), 1e-8)


def _workflow_matches_for_prior(left_graph, right_graph):
    left_key = graph_metadata_get(left_graph, 'sft_prior_workflow_key')
    right_key = graph_metadata_get(right_graph, 'sft_prior_workflow_key')
    if left_key is not None and right_key is not None:
        return left_key == right_key
    return graph_workflow_key_for_prior(left_graph) == graph_workflow_key_for_prior(right_graph)


def _annotate_pair_sft_prior(
    pair,
    sft_prior_enabled=False,
    pair_weight_enabled=False,
):
    if not sft_prior_enabled:
        return pair
    winner = pair['winner']
    loser = pair['loser']
    winner_weight = graph_sft_prior_weight_powered(winner)
    loser_weight = graph_sft_prior_weight_powered(loser)
    if 'efficiency' in str(pair.get('pair_type', '')):
        prior_pair_weight = math.sqrt(winner_weight * loser_weight)
    else:
        prior_pair_weight = winner_weight
    pair.update({
        'winner_sft_prior_score': graph_sft_prior_score(winner),
        'loser_sft_prior_score': graph_sft_prior_score(loser),
        'winner_sft_prior_weight': graph_sft_prior_weight_powered(winner),
        'loser_sft_prior_weight': graph_sft_prior_weight_powered(loser),
        'sft_prior_score_gap': graph_sft_prior_score(winner) - graph_sft_prior_score(loser),
        'sft_prior_workflow_match': bool(_workflow_matches_for_prior(winner, loser)),
    })
    if pair_weight_enabled:
        pair['pair_weight'] = float(prior_pair_weight)
    return pair


def _clean_correctness_tier(graph, min_correct_count=2, default_correct_count=1):
    correct_count = graph_correct_count(
        graph,
        default_correct_count=default_correct_count,
    )
    execution_repeats = graph_execution_repeats(graph)
    is_correct = bool(graph_metadata_get(graph, 'is_correct', False))

    if is_correct and correct_count >= int(min_correct_count):
        if execution_repeats > 1 and correct_count >= execution_repeats:
            return 3, 'tier3_stable_correct'
        return 2, 'tier2_reliable_correct'
    if correct_count > 0 or is_correct:
        return 1, 'tier1_unstable_correct'
    return 0, 'tier0_wrong'


def _make_clean_boundary_pair(
    winner,
    loser,
    task_key,
    pair_type,
    model_scores,
    winner_tier,
    loser_tier,
    sft_weight_multiplier=1.0,
    default_correct_count=1,
):
    pair = _make_boundary_pair(
        winner,
        loser,
        task_key,
        pair_type,
        model_scores,
        sft_weight_multiplier=sft_weight_multiplier,
        default_correct_count=default_correct_count,
    )
    pair.update({
        'winner_correctness_tier_rank': int(winner_tier[0]),
        'winner_correctness_tier': winner_tier[1],
        'loser_correctness_tier_rank': int(loser_tier[0]),
        'loser_correctness_tier': loser_tier[1],
    })
    return pair


def _boundary_sort_key(
    pair,
    prefer_reliability_sizes=False,
    avoid_2n1e_winner=True,
    cost_fn=None,
):
    cost_fn = cost_fn or compute_graph_cost_score
    winner_size = graph_size_signature(pair['winner'])
    if prefer_reliability_sizes:
        if winner_size in {'3n/2e', '4n/3e'}:
            size_rank = 0
        elif winner_size == '2n/1e' and avoid_2n1e_winner:
            size_rank = 2
        else:
            size_rank = 1
    else:
        size_rank = 1 if avoid_2n1e_winner and winner_size == '2n/1e' else 0
    margin = float(pair.get('model_margin', 0.0))
    return (
        size_rank,
        abs(margin),
        0 if margin < 0 else 1,
        cost_fn(pair['winner']),
        -cost_fn(pair['loser']),
    )


def _hard_failure_sort_key(pair, cost_fn=None):
    cost_fn = cost_fn or compute_graph_cost_score
    margin = float(pair.get('model_margin', 0.0))
    return (
        abs(margin),
        0 if margin < 0 else 1,
        cost_fn(pair['winner']),
        -cost_fn(pair['loser']),
    )


def _append_boundary_pairs(preference_pairs, added_graph_signatures, candidates, limit):
    if limit <= 0:
        return 0
    added = 0
    for pair in candidates:
        graph_signature = (
            pair['task_key'],
            graph_structure_signature(pair['winner']),
            graph_structure_signature(pair['loser']),
        )
        if graph_signature in added_graph_signatures:
            continue
        added_graph_signatures.add(graph_signature)
        preference_pairs.append(pair)
        added += 1
        if added >= limit:
            break
    return added


def _margin_summary(preference_pairs):
    margins = [float(pair.get('model_margin', 0.0)) for pair in preference_pairs]
    abs_margins = [abs(value) for value in margins]
    if not margins:
        return {
            'model_margin_mean': 0.0,
            'model_margin_abs_mean': 0.0,
            'model_margin_min': 0.0,
            'model_margin_max': 0.0,
            'model_margin_p50': 0.0,
            'model_margin_abs_p50': 0.0,
            'model_margin_negative_count': 0,
        }
    return {
        'model_margin_mean': float(np.mean(margins)),
        'model_margin_abs_mean': float(np.mean(abs_margins)),
        'model_margin_min': float(np.min(margins)),
        'model_margin_max': float(np.max(margins)),
        'model_margin_p50': float(np.median(margins)),
        'model_margin_abs_p50': float(np.median(abs_margins)),
        'model_margin_negative_count': int(sum(1 for value in margins if value < 0)),
    }


def _is_boundary_reliability_pair(winner, loser, bucket_fn=None, cost_fn=None):
    if graph_structure_signature(winner) == graph_structure_signature(loser):
        return False
    if not bool(winner.graph.get('is_correct', False)):
        return False
    if bool(loser.graph.get('is_correct', False)):
        return False

    winner_size = graph_size_signature(winner)
    loser_size = graph_size_signature(loser)
    bucket_fn = bucket_fn or graph_size_only_label
    cost_fn = cost_fn or _graph_structural_cost
    winner_bucket = bucket_fn(winner)
    loser_bucket = bucket_fn(loser)
    if loser_bucket != 'sparse':
        return False
    if winner_bucket in {'medium', 'dense'}:
        return True
    if loser_size == '2n/1e' and winner_size in {'3n/2e', '4n/3e', '5n/4e'}:
        return True
    return cost_fn(winner) > cost_fn(loser)


def build_clean_boundary_aware_preference_pairs(
    graphs,
    model,
    max_pairs_per_task=3,
    score_batch_size=32,
    max_hard_pairs_per_task=1,
    max_correctness_pairs_per_task=1,
    max_stability_pairs_per_task=1,
    max_efficiency_pairs_per_task=None,
    min_cost_gap=1.0,
    max_abs_margin=None,
    avoid_2n1e_winner=True,
    max_winner_nodes=None,
    min_winner_correct_count=2,
    efficiency_same_tier_only=True,
    cost_model='legacy',
    communication_cost_kwargs=None,
    communication_cost_thresholds=None,
    sft_prior_context=None,
    use_sft_prior_pair_weight=False,
    sft_prior_filter_efficiency=False,
    sft_prior_efficiency_min_score_gap=-0.05,
    sft_prior_efficiency_require_workflow_match=False,
):
    if model is None:
        raise ValueError("clean boundary-aware pair construction requires a scoring model")

    communication_cost_kwargs = dict(communication_cost_kwargs or {})
    communication_cost_thresholds = normalize_communication_cost_thresholds(
        communication_cost_thresholds
    )
    cost_fn = make_graph_cost_fn(
        cost_model=cost_model,
        communication_cost_kwargs=communication_cost_kwargs,
    )
    bucket_fn = make_graph_bucket_fn(
        cost_model=cost_model,
        communication_cost_kwargs=communication_cost_kwargs,
        communication_cost_thresholds=communication_cost_thresholds,
    )
    sft_prior_diagnostics = annotate_graphs_with_sft_prior(
        graphs,
        sft_prior_context,
    )
    sft_prior_enabled = bool(
        sft_prior_context
        and sft_prior_diagnostics.get('enabled', False)
    )

    grouped_graphs = defaultdict(list)
    skipped_without_task = 0
    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    model_scores = compute_model_scores_for_graphs(model, graphs, batch_size=score_batch_size)
    preference_pairs = []
    added_graph_signatures = set()
    task_count = 0
    skipped_by_margin = 0
    skipped_by_sft_prior = 0
    all_failed_tasks_skipped = 0
    tasks_without_failure = 0
    candidate_type_counts = Counter()
    selected_type_counts = Counter()
    task_state_counts = Counter()
    graph_tier_counts = Counter()

    max_pairs_per_task = max(0, int(max_pairs_per_task))
    max_hard_pairs_per_task = max(0, int(max_hard_pairs_per_task))
    max_correctness_pairs_per_task = max(0, int(max_correctness_pairs_per_task))
    max_stability_pairs_per_task = max(0, int(max_stability_pairs_per_task))
    if max_efficiency_pairs_per_task is not None:
        max_efficiency_pairs_per_task = max(0, int(max_efficiency_pairs_per_task))
    max_winner_nodes = None if max_winner_nodes is None else int(max_winner_nodes)
    min_winner_correct_count = max(1, int(min_winner_correct_count))
    min_cost_gap = float(min_cost_gap)

    def valid_winner(graph):
        return max_winner_nodes is None or graph.number_of_nodes() <= max_winner_nodes

    def tier_for(graph):
        return _clean_correctness_tier(
            graph,
            min_correct_count=min_winner_correct_count,
        )

    def is_reliable_success(graph, tier):
        return bool(graph_metadata_get(graph, 'is_correct', False)) and tier[0] >= 2

    def make_pair(winner, loser, task_key, pair_type, winner_tier, loser_tier):
        pair = _annotate_pair_cost(
            _make_clean_boundary_pair(
                winner,
                loser,
                task_key,
                pair_type,
                model_scores,
                winner_tier,
                loser_tier,
            ),
            cost_fn,
            cost_model=cost_model,
            bucket_fn=bucket_fn,
        )
        return _annotate_pair_sft_prior(
            pair,
            sft_prior_enabled=sft_prior_enabled,
            pair_weight_enabled=use_sft_prior_pair_weight,
        )

    for task_key, candidates in grouped_graphs.items():
        if len(candidates) < 2 or max_pairs_per_task <= 0:
            continue

        graph_tiers = {id(graph): tier_for(graph) for graph in candidates}
        graph_tier_counts.update(tier[1] for tier in graph_tiers.values())
        reliable_successes = [
            graph for graph in candidates
            if is_reliable_success(graph, graph_tiers[id(graph)])
        ]
        unstable_corrects = [
            graph for graph in candidates
            if graph_tiers[id(graph)][0] == 1
        ]
        wrongs = [
            graph for graph in candidates
            if graph_tiers[id(graph)][0] == 0
        ]

        if not reliable_successes:
            all_failed_tasks_skipped += 1
            if unstable_corrects:
                task_state_counts['clean_unstable_only_skipped'] += 1
            else:
                task_state_counts['clean_all_wrong_skipped'] += 1
            continue

        if not wrongs and not unstable_corrects:
            tasks_without_failure += 1
            task_state_counts['clean_reliable_only'] += 1
        elif wrongs and unstable_corrects:
            task_state_counts['clean_reliable_with_wrong_and_unstable'] += 1
        elif wrongs:
            task_state_counts['clean_reliable_with_wrong'] += 1
        else:
            task_state_counts['clean_reliable_with_unstable'] += 1

        hard_candidates = []
        correctness_candidates = []
        stability_candidates = []
        efficiency_candidates = []

        sparse_bad_graphs = [
            graph for graph in wrongs + unstable_corrects
            if bucket_fn(graph) == 'sparse'
        ]
        medium_dense_successes = [
            graph for graph in reliable_successes
            if bucket_fn(graph) in {'medium', 'dense'}
        ]
        for winner in medium_dense_successes:
            if not valid_winner(winner):
                continue
            winner_tier = graph_tiers[id(winner)]
            for loser in sparse_bad_graphs:
                if graph_structure_signature(winner) == graph_structure_signature(loser):
                    continue
                loser_tier = graph_tiers[id(loser)]
                pair_type = (
                    'clean_boundary_hard_large_reliable_success_vs_sparse_unstable'
                    if loser_tier[0] == 1
                    else 'clean_boundary_hard_large_reliable_success_vs_sparse_wrong'
                )
                hard_candidates.append(make_pair(
                    winner,
                    loser,
                    task_key,
                    pair_type,
                    winner_tier,
                    loser_tier,
                ))

        for winner in reliable_successes:
            if not valid_winner(winner):
                continue
            winner_tier = graph_tiers[id(winner)]
            for loser in wrongs:
                if graph_structure_signature(winner) == graph_structure_signature(loser):
                    continue
                correctness_candidates.append(make_pair(
                    winner,
                    loser,
                    task_key,
                    'clean_boundary_correctness_reliable_success_vs_wrong',
                    winner_tier,
                    graph_tiers[id(loser)],
                ))
            for loser in unstable_corrects:
                if graph_structure_signature(winner) == graph_structure_signature(loser):
                    continue
                stability_candidates.append(make_pair(
                    winner,
                    loser,
                    task_key,
                    'clean_boundary_stability_reliable_success_vs_unstable_correct',
                    winner_tier,
                    graph_tiers[id(loser)],
                ))

        for winner in reliable_successes:
            if not valid_winner(winner):
                continue
            winner_tier = graph_tiers[id(winner)]
            for loser in reliable_successes:
                if winner is loser:
                    continue
                if graph_structure_signature(winner) == graph_structure_signature(loser):
                    continue
                loser_tier = graph_tiers[id(loser)]
                if efficiency_same_tier_only and winner_tier[0] != loser_tier[0]:
                    continue
                if sft_prior_enabled and sft_prior_filter_efficiency:
                    prior_gap = graph_sft_prior_score(winner) - graph_sft_prior_score(loser)
                    if prior_gap < float(sft_prior_efficiency_min_score_gap):
                        skipped_by_sft_prior += 1
                        continue
                    if (
                        sft_prior_efficiency_require_workflow_match
                        and not _workflow_matches_for_prior(winner, loser)
                    ):
                        skipped_by_sft_prior += 1
                        continue
                cost_gap = cost_fn(loser) - cost_fn(winner)
                if cost_gap < min_cost_gap:
                    continue
                efficiency_candidates.append(make_pair(
                    winner,
                    loser,
                    task_key,
                    'clean_boundary_efficiency_cheaper_reliable_success_vs_expensive_reliable_success',
                    winner_tier,
                    loser_tier,
                ))

        if max_abs_margin is not None:
            threshold = float(max_abs_margin)
            before = (
                len(hard_candidates)
                + len(correctness_candidates)
                + len(stability_candidates)
                + len(efficiency_candidates)
            )
            hard_candidates = [
                pair for pair in hard_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            correctness_candidates = [
                pair for pair in correctness_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            stability_candidates = [
                pair for pair in stability_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            efficiency_candidates = [
                pair for pair in efficiency_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            after = (
                len(hard_candidates)
                + len(correctness_candidates)
                + len(stability_candidates)
                + len(efficiency_candidates)
            )
            skipped_by_margin += before - after

        candidate_type_counts['hard'] += len(hard_candidates)
        candidate_type_counts['correctness'] += len(correctness_candidates)
        candidate_type_counts['stability'] += len(stability_candidates)
        candidate_type_counts['efficiency'] += len(efficiency_candidates)

        hard_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                prefer_reliability_sizes=True,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )
        correctness_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                prefer_reliability_sizes=True,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )
        stability_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                prefer_reliability_sizes=True,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )
        efficiency_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )

        before_task_pairs = len(preference_pairs)
        remaining = max_pairs_per_task

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            hard_candidates,
            min(remaining, max_hard_pairs_per_task),
        )
        selected_type_counts['hard'] += added
        remaining -= added

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            correctness_candidates,
            min(remaining, max_correctness_pairs_per_task),
        )
        selected_type_counts['correctness'] += added
        remaining -= added

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            stability_candidates,
            min(remaining, max_stability_pairs_per_task),
        )
        selected_type_counts['stability'] += added
        remaining -= added

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            efficiency_candidates,
            remaining if max_efficiency_pairs_per_task is None else min(remaining, max_efficiency_pairs_per_task),
        )
        selected_type_counts['efficiency'] += added

        if len(preference_pairs) > before_task_pairs:
            task_count += 1

    summary_extra = dict(
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
        tasks_without_failure=tasks_without_failure,
        candidate_type_counts=dict(candidate_type_counts),
        selected_type_counts=dict(selected_type_counts),
        skipped_by_margin=skipped_by_margin,
        max_pairs_per_task=max_pairs_per_task,
        max_hard_pairs_per_task=max_hard_pairs_per_task,
        max_correctness_pairs_per_task=max_correctness_pairs_per_task,
        max_stability_pairs_per_task=max_stability_pairs_per_task,
        max_efficiency_pairs_per_task=max_efficiency_pairs_per_task,
        min_cost_gap=min_cost_gap,
        max_abs_margin=max_abs_margin,
        avoid_2n1e_winner=avoid_2n1e_winner,
        max_winner_nodes=max_winner_nodes,
        min_winner_correct_count=min_winner_correct_count,
        efficiency_same_tier_only=bool(efficiency_same_tier_only),
        cost_model=str(cost_model or 'legacy'),
        communication_cost_config=dict(communication_cost_kwargs),
        communication_cost_thresholds=communication_cost_thresholds,
        graph_tier_counts=dict(graph_tier_counts),
        task_state_counts=dict(task_state_counts),
    )
    if sft_prior_enabled or use_sft_prior_pair_weight or sft_prior_filter_efficiency:
        summary_extra.update(
            skipped_by_sft_prior=skipped_by_sft_prior,
            sft_prior_diagnostics=sft_prior_diagnostics,
            use_sft_prior_pair_weight=bool(use_sft_prior_pair_weight),
            sft_prior_filter_efficiency=bool(sft_prior_filter_efficiency),
            sft_prior_efficiency_min_score_gap=float(sft_prior_efficiency_min_score_gap),
            sft_prior_efficiency_require_workflow_match=bool(sft_prior_efficiency_require_workflow_match),
        )
    summary = summarize_preference_pairs(preference_pairs, **summary_extra)
    summary.update(_margin_summary(preference_pairs))
    return preference_pairs, summary


def build_boundary_aware_preference_pairs(
    graphs,
    model,
    max_pairs_per_task=3,
    score_batch_size=32,
    max_reliability_pairs_per_task=1,
    max_failure_guard_pairs_per_task=1,
    max_efficiency_pairs_per_task=None,
    min_cost_gap=1.0,
    max_abs_margin=None,
    avoid_2n1e_winner=True,
    max_winner_nodes=None,
    min_winner_correct_count=1,
    hard_task_policy='skip',
    max_hard_pairs_per_task=0,
    hard_min_failed_cost_gap=None,
    cost_model='legacy',
    communication_cost_kwargs=None,
    communication_cost_thresholds=None,
):
    if model is None:
        raise ValueError("boundary-aware pair construction requires a scoring model")

    communication_cost_kwargs = dict(communication_cost_kwargs or {})
    communication_cost_thresholds = normalize_communication_cost_thresholds(
        communication_cost_thresholds
    )
    cost_fn = make_graph_cost_fn(
        cost_model=cost_model,
        communication_cost_kwargs=communication_cost_kwargs,
    )
    bucket_fn = make_graph_bucket_fn(
        cost_model=cost_model,
        communication_cost_kwargs=communication_cost_kwargs,
        communication_cost_thresholds=communication_cost_thresholds,
    )

    grouped_graphs = defaultdict(list)
    skipped_without_task = 0
    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    model_scores = compute_model_scores_for_graphs(model, graphs, batch_size=score_batch_size)
    preference_pairs = []
    added_graph_signatures = set()
    task_count = 0
    all_failed_tasks_skipped = 0
    tasks_without_failure = 0
    hard_tasks_used = 0
    hard_tasks_skipped = 0
    candidate_type_counts = Counter()
    selected_type_counts = Counter()
    task_state_counts = Counter()
    skipped_by_margin = 0

    max_pairs_per_task = max(0, int(max_pairs_per_task))
    max_reliability_pairs_per_task = max(0, int(max_reliability_pairs_per_task))
    max_failure_guard_pairs_per_task = max(0, int(max_failure_guard_pairs_per_task))
    if max_efficiency_pairs_per_task is not None:
        max_efficiency_pairs_per_task = max(0, int(max_efficiency_pairs_per_task))
    max_winner_nodes = None if max_winner_nodes is None else int(max_winner_nodes)
    min_winner_correct_count = max(1, int(min_winner_correct_count))
    max_hard_pairs_per_task = max(0, int(max_hard_pairs_per_task))
    hard_min_failed_cost_gap = (
        float(min_cost_gap)
        if hard_min_failed_cost_gap is None
        else float(hard_min_failed_cost_gap)
    )
    hard_task_policy = str(hard_task_policy)
    if hard_task_policy not in {'skip', 'failed_cost', 'failed_effort'}:
        raise ValueError(f"Unsupported hard_task_policy: {hard_task_policy}")

    def valid_winner(graph):
        return max_winner_nodes is None or graph.number_of_nodes() <= max_winner_nodes

    def reliable_success(graph):
        return (
            bool(graph.graph.get('is_correct', False))
            and graph_correct_count(graph) >= min_winner_correct_count
        )

    def make_pair(
        winner,
        loser,
        task_key,
        pair_type,
        sft_weight_multiplier=1.0,
    ):
        return _annotate_pair_cost(
            _make_boundary_pair(
                winner,
                loser,
                task_key,
                pair_type,
                model_scores,
                sft_weight_multiplier=sft_weight_multiplier,
            ),
            cost_fn,
            cost_model=cost_model,
            bucket_fn=bucket_fn,
        )

    for task_key, candidates in grouped_graphs.items():
        if len(candidates) < 2 or max_pairs_per_task <= 0:
            continue

        raw_successful = [
            graph for graph in candidates
            if bool(graph.graph.get('is_correct', False))
        ]
        successful = [
            graph for graph in candidates
            if reliable_success(graph)
        ]
        failed = [
            graph for graph in candidates
            if not reliable_success(graph)
        ]

        if not successful:
            if raw_successful:
                state = 'fragile_without_reliable_success'
            elif any(graph_correct_count(graph, default_correct_count=0) > 0 for graph in candidates):
                state = 'unstable_without_majority'
            else:
                state = 'hard_unsolved'
            task_state_counts[state] += 1
            all_failed_tasks_skipped += 1
            hard_pair_candidates = []
            hard_pair_bucket = (
                'hard_failed_effort'
                if hard_task_policy == 'failed_effort'
                else 'hard_failed_cost'
            )
            if hard_task_policy != 'skip' and max_hard_pairs_per_task > 0:
                if hard_task_policy == 'failed_effort':
                    hard_pair_type = (
                        'boundary_fragile_effort_expensive_candidate_vs_cheaper_candidate'
                        if state in {'fragile_without_reliable_success', 'unstable_without_majority'}
                        else 'boundary_hard_failed_effort_expensive_failure_vs_cheaper_failure'
                    )
                else:
                    hard_pair_type = (
                        'boundary_fragile_cost_cheaper_candidate_vs_expensive_candidate'
                        if state in {'fragile_without_reliable_success', 'unstable_without_majority'}
                        else 'boundary_hard_failed_cost_cheaper_failure_vs_expensive_failure'
                    )
                failed_by_cost = _sort_by_cost(candidates, cost_fn=cost_fn)
                if hard_task_policy == 'failed_effort':
                    pair_iter = (
                        (winner, loser)
                        for loser in failed_by_cost
                        for winner in reversed(failed_by_cost)
                    )
                else:
                    pair_iter = (
                        (winner, loser)
                        for winner in failed_by_cost
                        for loser in reversed(failed_by_cost)
                    )
                for winner, loser in pair_iter:
                    if winner is loser:
                        continue
                    if not valid_winner(winner):
                        continue
                    if graph_structure_signature(winner) == graph_structure_signature(loser):
                        continue
                    cost_gap = abs(cost_fn(loser) - cost_fn(winner))
                    if cost_gap < hard_min_failed_cost_gap:
                        continue
                    if hard_task_policy == 'failed_effort':
                        if cost_fn(winner) <= cost_fn(loser):
                            continue
                    elif cost_fn(winner) >= cost_fn(loser):
                        continue
                    hard_pair_candidates.append(make_pair(
                        winner,
                        loser,
                        task_key,
                        hard_pair_type,
                        sft_weight_multiplier=0.0,
                    ))

            if max_abs_margin is not None:
                threshold = float(max_abs_margin)
                before = len(hard_pair_candidates)
                hard_pair_candidates = [
                    pair for pair in hard_pair_candidates
                    if float(pair.get('abs_model_margin', 0.0)) <= threshold
                ]
                skipped_by_margin += before - len(hard_pair_candidates)

            candidate_type_counts[hard_pair_bucket] += len(hard_pair_candidates)
            hard_pair_candidates.sort(
                key=lambda pair: _hard_failure_sort_key(pair, cost_fn=cost_fn)
            )
            before_task_pairs = len(preference_pairs)
            added = _append_boundary_pairs(
                preference_pairs,
                added_graph_signatures,
                hard_pair_candidates,
                max_hard_pairs_per_task,
            )
            selected_type_counts[hard_pair_bucket] += added
            if len(preference_pairs) > before_task_pairs:
                task_count += 1
                hard_tasks_used += 1
            else:
                hard_tasks_skipped += 1
            continue
        if any(graph_stability_label(graph) == 'stable_correct' for graph in successful):
            task_state_counts['stable_solved'] += 1
        elif any(graph_correct_count(graph) > 1 for graph in successful):
            task_state_counts['majority_solved'] += 1
        else:
            task_state_counts['single_or_untracked_solved'] += 1
        if not failed:
            tasks_without_failure += 1

        reliability_candidates = []
        failure_guard_candidates = []
        efficiency_candidates = []

        for winner in successful:
            if not valid_winner(winner):
                continue
            for loser in failed:
                if graph_structure_signature(winner) == graph_structure_signature(loser):
                    continue
                if bool(loser.graph.get('is_correct', False)):
                    pair_type = 'boundary_reliability_reliable_success_vs_fragile_success'
                    reliability_candidates.append(make_pair(
                        winner, loser, task_key, pair_type,
                    ))
                elif _is_boundary_reliability_pair(
                    winner,
                    loser,
                    bucket_fn=bucket_fn,
                    cost_fn=cost_fn,
                ):
                    pair_type = 'boundary_reliability_larger_success_vs_sparse_failure'
                    reliability_candidates.append(make_pair(
                        winner, loser, task_key, pair_type,
                    ))
                else:
                    pair_type = 'boundary_failure_guard_success_vs_failure'
                    failure_guard_candidates.append(make_pair(
                        winner, loser, task_key, pair_type,
                    ))

        min_cost_gap = float(min_cost_gap)
        for winner in successful:
            if not valid_winner(winner):
                continue
            for loser in successful:
                if winner is loser:
                    continue
                if graph_structure_signature(winner) == graph_structure_signature(loser):
                    continue
                cost_gap = cost_fn(loser) - cost_fn(winner)
                if cost_gap < min_cost_gap:
                    continue
                efficiency_candidates.append(make_pair(
                    winner,
                    loser,
                    task_key,
                    'boundary_efficiency_cheaper_success_vs_expensive_success',
                ))

        if max_abs_margin is not None:
            threshold = float(max_abs_margin)
            before = len(reliability_candidates) + len(failure_guard_candidates) + len(efficiency_candidates)
            reliability_candidates = [
                pair for pair in reliability_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            failure_guard_candidates = [
                pair for pair in failure_guard_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            efficiency_candidates = [
                pair for pair in efficiency_candidates
                if float(pair.get('abs_model_margin', 0.0)) <= threshold
            ]
            after = len(reliability_candidates) + len(failure_guard_candidates) + len(efficiency_candidates)
            skipped_by_margin += before - after

        candidate_type_counts['reliability'] += len(reliability_candidates)
        candidate_type_counts['failure_guard'] += len(failure_guard_candidates)
        candidate_type_counts['efficiency'] += len(efficiency_candidates)

        reliability_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                prefer_reliability_sizes=True,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )
        failure_guard_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )
        efficiency_candidates.sort(
            key=lambda pair: _boundary_sort_key(
                pair,
                avoid_2n1e_winner=avoid_2n1e_winner,
                cost_fn=cost_fn,
            )
        )

        before_task_pairs = len(preference_pairs)
        remaining = max_pairs_per_task

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            reliability_candidates,
            min(remaining, max_reliability_pairs_per_task),
        )
        selected_type_counts['reliability'] += added
        remaining -= added

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            failure_guard_candidates,
            min(remaining, max_failure_guard_pairs_per_task),
        )
        selected_type_counts['failure_guard'] += added
        remaining -= added

        added = _append_boundary_pairs(
            preference_pairs,
            added_graph_signatures,
            efficiency_candidates,
            remaining if max_efficiency_pairs_per_task is None else min(remaining, max_efficiency_pairs_per_task),
        )
        selected_type_counts['efficiency'] += added

        if len(preference_pairs) > before_task_pairs:
            task_count += 1

    summary = summarize_preference_pairs(
        preference_pairs,
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
        tasks_without_failure=tasks_without_failure,
        candidate_type_counts=dict(candidate_type_counts),
        selected_type_counts=dict(selected_type_counts),
        skipped_by_margin=skipped_by_margin,
        max_pairs_per_task=max_pairs_per_task,
        max_reliability_pairs_per_task=max_reliability_pairs_per_task,
        max_failure_guard_pairs_per_task=max_failure_guard_pairs_per_task,
        max_efficiency_pairs_per_task=max_efficiency_pairs_per_task,
        min_cost_gap=min_cost_gap,
        max_abs_margin=max_abs_margin,
        avoid_2n1e_winner=avoid_2n1e_winner,
        max_winner_nodes=max_winner_nodes,
        min_winner_correct_count=min_winner_correct_count,
        hard_task_policy=hard_task_policy,
        max_hard_pairs_per_task=max_hard_pairs_per_task,
        hard_min_failed_cost_gap=hard_min_failed_cost_gap,
        cost_model=str(cost_model or 'legacy'),
        communication_cost_config=dict(communication_cost_kwargs),
        communication_cost_thresholds=communication_cost_thresholds,
        num_hard_tasks_used=hard_tasks_used,
        num_hard_tasks_skipped=hard_tasks_skipped,
        task_state_counts=dict(task_state_counts),
    )
    summary.update(_margin_summary(preference_pairs))
    return preference_pairs, summary


def build_success_cost_preference_pairs(
    graphs,
    max_pairs_per_task=3,
    min_cost_gap=1.0,
    failure_guard_ratio=0.0,
    max_failure_pairs_per_task=None,
    deduplicate_structures=True,
):
    grouped_graphs = defaultdict(list)
    skipped_without_task = 0

    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    preference_pairs = []
    added_signatures = set()
    task_count = 0
    all_failed_tasks_skipped = 0
    tasks_without_failure = 0

    failure_guard_ratio = max(0.0, float(failure_guard_ratio))
    if max_failure_pairs_per_task is None:
        max_failure_pairs_per_task = int(round(max_pairs_per_task * failure_guard_ratio))
    max_failure_pairs_per_task = max(0, int(max_failure_pairs_per_task))
    max_success_pairs_per_task = max(0, int(max_pairs_per_task) - max_failure_pairs_per_task)

    for task_key, candidates in grouped_graphs.items():
        if deduplicate_structures:
            candidates = _deduplicate_graphs(candidates)
        if len(candidates) < 2:
            continue

        successful = _sort_by_cost([
            graph for graph in candidates
            if bool(graph.graph.get('is_correct', False))
        ])
        failed = _sort_by_cost([
            graph for graph in candidates
            if not bool(graph.graph.get('is_correct', False))
        ])

        if not successful:
            all_failed_tasks_skipped += 1
            continue

        winner = successful[0]
        winner_cost = compute_graph_cost_score(winner)
        success_pair_candidates = []
        for loser in reversed(successful[1:]):
            cost_gap = compute_graph_cost_score(loser) - winner_cost
            if cost_gap < min_cost_gap:
                continue
            success_pair_candidates.append(_make_pair(
                winner, loser, task_key, 'success_cost_cheaper_success_vs_expensive_success',
                'not_used', 'not_used',
            ))

        failure_pair_candidates = []
        if failed and max_failure_pairs_per_task > 0:
            winner_budget = graph_budget_label(winner)
            cheaper_failures = [
                graph for graph in failed
                if compute_graph_cost_score(graph) <= winner_cost
            ]
            same_budget_failures = [
                graph for graph in failed
                if graph_budget_label(graph) == winner_budget
                and graph not in cheaper_failures
            ]
            other_failures = [
                graph for graph in failed
                if graph not in cheaper_failures and graph not in same_budget_failures
            ]

            for loser in cheaper_failures:
                failure_pair_candidates.append(_make_pair(
                    winner, loser, task_key, 'failure_guard_success_vs_cheaper_failure',
                    'not_used', 'not_used',
                ))
            for loser in same_budget_failures:
                failure_pair_candidates.append(_make_pair(
                    winner, loser, task_key, 'failure_guard_success_vs_same_budget_failure',
                    'not_used', 'not_used',
                ))
            for loser in other_failures:
                failure_pair_candidates.append(_make_pair(
                    winner, loser, task_key, 'failure_guard_success_vs_other_failure',
                    'not_used', 'not_used',
                ))
        elif not failed:
            tasks_without_failure += 1

        added = 0
        added += _append_pairs(
            preference_pairs,
            added_signatures,
            success_pair_candidates,
            max_success_pairs_per_task,
        )
        added += _append_pairs(
            preference_pairs,
            added_signatures,
            failure_pair_candidates,
            max_failure_pairs_per_task,
        )

        if added > 0:
            task_count += 1

    summary = summarize_preference_pairs(
        preference_pairs,
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
        tasks_without_failure=tasks_without_failure,
        max_success_pairs_per_task=max_success_pairs_per_task,
        max_failure_pairs_per_task=max_failure_pairs_per_task,
        failure_guard_ratio=failure_guard_ratio,
        min_cost_gap=min_cost_gap,
    )
    return preference_pairs, summary


def build_difficulty_preference_pairs(
    graphs,
    difficulty_json,
    max_pairs_per_task=12,
    max_pairs_by_difficulty=None,
    deduplicate_structures=True,
):
    difficulty_lookup = load_task_difficulty_lookup(difficulty_json)
    grouped_graphs = defaultdict(list)
    skipped_without_task = 0
    skipped_without_difficulty = 0

    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    preference_pairs = []
    added_signatures = set()
    task_count = 0
    all_failed_tasks_skipped = 0

    for task_key, candidates in grouped_graphs.items():
        difficulty = difficulty_lookup.get(task_key)
        if difficulty is None:
            skipped_without_difficulty += 1
            continue

        difficulty_label = difficulty.get('difficulty_label', 'unknown')
        target_budget = difficulty.get('target_budget', 'unknown')
        if difficulty_label in {'unsolved', 'unknown'}:
            all_failed_tasks_skipped += 1
            continue

        if deduplicate_structures:
            candidates = _deduplicate_graphs(candidates)
        if len(candidates) < 2:
            continue

        successful = [graph for graph in candidates if bool(graph.graph.get('is_correct', False))]
        failed = [graph for graph in candidates if not bool(graph.graph.get('is_correct', False))]
        if not successful:
            all_failed_tasks_skipped += 1
            continue

        successes_by_budget = defaultdict(list)
        failures_by_budget = defaultdict(list)
        for graph in successful:
            successes_by_budget[graph_budget_label(graph)].append(graph)
        for graph in failed:
            failures_by_budget[graph_budget_label(graph)].append(graph)
        for bucket in ('sparse', 'medium', 'dense'):
            successes_by_budget[bucket] = _sort_by_cost(successes_by_budget[bucket])
            failures_by_budget[bucket] = _sort_by_cost(failures_by_budget[bucket])

        pair_candidates = []

        if difficulty_label == 'easy':
            winners = successes_by_budget['sparse'] or _sort_by_cost(successful)
            expensive_successes = (
                successes_by_budget['dense']
                + successes_by_budget['medium']
                + successes_by_budget['sparse'][1:]
            )
            failures_ordered = (
                failures_by_budget['sparse']
                + failures_by_budget['medium']
                + failures_by_budget['dense']
            )
            for winner in winners[:3]:
                for loser in failures_ordered[:4]:
                    pair_candidates.append(_make_pair(
                        winner, loser, task_key, 'easy_sparse_success_vs_failure',
                        difficulty_label, target_budget,
                    ))
                for loser in _sort_by_cost(expensive_successes)[::-1][:4]:
                    if compute_graph_cost_score(loser) <= compute_graph_cost_score(winner):
                        continue
                    pair_candidates.append(_make_pair(
                        winner, loser, task_key, 'easy_sparse_success_vs_larger_success',
                        difficulty_label, target_budget,
                    ))

        elif difficulty_label == 'medium':
            winners = successes_by_budget['medium'] or successes_by_budget['sparse'] or _sort_by_cost(successful)
            sparse_failures = failures_by_budget['sparse']
            all_failures = (
                failures_by_budget['sparse']
                + failures_by_budget['medium']
                + failures_by_budget['dense']
            )
            expensive_successes = successes_by_budget['dense'] + successes_by_budget['medium'][1:]
            for winner in winners[:3]:
                for loser in (sparse_failures or all_failures)[:5]:
                    pair_candidates.append(_make_pair(
                        winner, loser, task_key, 'medium_success_vs_sparse_failure',
                        difficulty_label, target_budget,
                    ))
                for loser in _sort_by_cost(expensive_successes)[::-1][:3]:
                    if loser is winner or compute_graph_cost_score(loser) <= compute_graph_cost_score(winner):
                        continue
                    pair_candidates.append(_make_pair(
                        winner, loser, task_key, 'medium_cheaper_success_vs_expensive_success',
                        difficulty_label, target_budget,
                    ))

        elif difficulty_label == 'hard':
            winners = successes_by_budget['dense'] or successes_by_budget['medium'] or _sort_by_cost(successful)
            sparse_failures = failures_by_budget['sparse']
            all_failures = (
                failures_by_budget['sparse']
                + failures_by_budget['medium']
                + failures_by_budget['dense']
            )
            fragile_sparse_successes = successes_by_budget['sparse']
            for winner in winners[:4]:
                for loser in (sparse_failures or all_failures)[:5]:
                    pair_candidates.append(_make_pair(
                        winner, loser, task_key, 'hard_large_success_vs_sparse_failure',
                        difficulty_label, target_budget,
                    ))
                for loser in fragile_sparse_successes[:3]:
                    if loser is winner:
                        continue
                    pair_candidates.append(_make_pair(
                        winner, loser, task_key, 'hard_large_success_vs_fragile_sparse_success',
                        difficulty_label, target_budget,
                    ))

        pair_limit = max_pairs_per_task
        if max_pairs_by_difficulty:
            pair_limit = int(max_pairs_by_difficulty.get(difficulty_label, max_pairs_per_task))

        added = _append_pairs(
            preference_pairs,
            added_signatures,
            pair_candidates,
            pair_limit,
        )
        if added > 0:
            task_count += 1

    summary = summarize_preference_pairs(
        preference_pairs,
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
        skipped_without_difficulty=skipped_without_difficulty,
    )
    return preference_pairs, summary


def summarize_preference_pairs(preference_pairs, **extra):
    pair_type_counts = Counter(pair.get('pair_type', 'unknown') for pair in preference_pairs)
    difficulty_counts = Counter(pair.get('difficulty_label', 'unknown') for pair in preference_pairs)
    winner_budget_counts = Counter(pair.get('winner_budget', graph_budget_label(pair['winner'])) for pair in preference_pairs)
    loser_budget_counts = Counter(pair.get('loser_budget', graph_budget_label(pair['loser'])) for pair in preference_pairs)
    winner_size_budget_counts = Counter(graph_size_only_label(pair['winner']) for pair in preference_pairs)
    loser_size_budget_counts = Counter(graph_size_only_label(pair['loser']) for pair in preference_pairs)
    winner_size_counts = Counter(graph_size_signature(pair['winner']) for pair in preference_pairs)
    loser_size_counts = Counter(graph_size_signature(pair['loser']) for pair in preference_pairs)
    winner_source_stage_counts = Counter(graph_source_stage(pair['winner']) for pair in preference_pairs)
    loser_source_stage_counts = Counter(graph_source_stage(pair['loser']) for pair in preference_pairs)
    winner_stability_counts = Counter(
        pair.get('winner_stability', graph_stability_label(pair['winner']))
        for pair in preference_pairs
    )
    loser_stability_counts = Counter(
        pair.get('loser_stability', graph_stability_label(pair['loser']))
        for pair in preference_pairs
    )
    winner_correct_count_counts = Counter(
        int(pair.get('winner_correct_count', graph_correct_count(pair['winner'])))
        for pair in preference_pairs
    )
    loser_correct_count_counts = Counter(
        int(pair.get('loser_correct_count', graph_correct_count(pair['loser'])))
        for pair in preference_pairs
    )
    winner_correctness_tier_counts = Counter(
        pair.get('winner_correctness_tier', 'not_recorded')
        for pair in preference_pairs
    )
    loser_correctness_tier_counts = Counter(
        pair.get('loser_correctness_tier', 'not_recorded')
        for pair in preference_pairs
    )
    sft_weight_multiplier_counts = Counter(
        str(float(pair.get('sft_weight_multiplier', 1.0)))
        for pair in preference_pairs
    )
    source_stage_pair_counts = Counter(
        f"{graph_source_stage(pair['winner'])}_vs_{graph_source_stage(pair['loser'])}"
        for pair in preference_pairs
    )
    correctness_counts = Counter(
        f"{bool(pair['winner'].graph.get('is_correct', False))}_vs_{bool(pair['loser'].graph.get('is_correct', False))}"
        for pair in preference_pairs
    )
    winner_costs = [
        float(pair['winner_pair_cost'])
        for pair in preference_pairs
        if 'winner_pair_cost' in pair
    ]
    loser_costs = [
        float(pair['loser_pair_cost'])
        for pair in preference_pairs
        if 'loser_pair_cost' in pair
    ]
    pair_cost_gaps = [
        float(pair['pair_cost_gap'])
        for pair in preference_pairs
        if 'pair_cost_gap' in pair
    ]
    pair_weights = [
        float(pair.get('pair_weight', 1.0))
        for pair in preference_pairs
        if 'pair_weight' in pair
    ]
    sft_prior_score_gaps = [
        float(pair['sft_prior_score_gap'])
        for pair in preference_pairs
        if 'sft_prior_score_gap' in pair
    ]
    winner_cost_bucket_counts = Counter(
        pair.get('winner_cost_bucket', 'not_recorded')
        for pair in preference_pairs
        if 'winner_cost_bucket' in pair
    )
    loser_cost_bucket_counts = Counter(
        pair.get('loser_cost_bucket', 'not_recorded')
        for pair in preference_pairs
        if 'loser_cost_bucket' in pair
    )
    sft_prior_workflow_match_counts = Counter(
        str(bool(pair.get('sft_prior_workflow_match', False)))
        for pair in preference_pairs
        if 'sft_prior_workflow_match' in pair
    )
    summary = {
        'num_pairs': len(preference_pairs),
        'pair_type_counts': dict(pair_type_counts),
        'difficulty_pair_counts': dict(difficulty_counts),
        'winner_budget_counts': dict(winner_budget_counts),
        'loser_budget_counts': dict(loser_budget_counts),
        'winner_size_budget_counts': dict(winner_size_budget_counts),
        'loser_size_budget_counts': dict(loser_size_budget_counts),
        'winner_size_counts': dict(winner_size_counts),
        'loser_size_counts': dict(loser_size_counts),
        'winner_source_stage_counts': dict(winner_source_stage_counts),
        'loser_source_stage_counts': dict(loser_source_stage_counts),
        'winner_stability_counts': dict(winner_stability_counts),
        'loser_stability_counts': dict(loser_stability_counts),
        'winner_correct_count_counts': dict(winner_correct_count_counts),
        'loser_correct_count_counts': dict(loser_correct_count_counts),
        'winner_correctness_tier_counts': dict(winner_correctness_tier_counts),
        'loser_correctness_tier_counts': dict(loser_correctness_tier_counts),
        'sft_weight_multiplier_counts': dict(sft_weight_multiplier_counts),
        'source_stage_pair_counts': dict(source_stage_pair_counts),
        'correctness_pair_counts': dict(correctness_counts),
    }
    if winner_costs or loser_costs or pair_cost_gaps:
        summary.update({
            'winner_pair_cost_summary': summarize_numeric_values(winner_costs),
            'loser_pair_cost_summary': summarize_numeric_values(loser_costs),
            'pair_cost_gap_summary': summarize_numeric_values(pair_cost_gaps),
        })
    if winner_cost_bucket_counts or loser_cost_bucket_counts:
        summary.update({
            'winner_cost_bucket_counts': dict(winner_cost_bucket_counts),
            'loser_cost_bucket_counts': dict(loser_cost_bucket_counts),
        })
    if pair_weights:
        summary['pair_weight_summary'] = summarize_numeric_values(pair_weights)
    if sft_prior_score_gaps:
        summary['sft_prior_score_gap_summary'] = summarize_numeric_values(sft_prior_score_gaps)
    if sft_prior_workflow_match_counts:
        summary['sft_prior_workflow_match_counts'] = dict(sft_prior_workflow_match_counts)
    summary.update(extra)
    return summary


def build_preference_pairs(
    graphs,
    max_pairs_per_task=3,
    min_score_gap=1.0,
    deduplicate_structures=True,
    use_role_score=False,
    role_score_weight=1.0,
):
    grouped_graphs = defaultdict(list)
    skipped_without_task = 0

    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    preference_pairs = []
    task_count = 0
    success_failure_pairs = 0
    success_success_pairs = 0
    all_failed_tasks_skipped = 0

    for task_key, candidates in grouped_graphs.items():
        if len(candidates) < 2:
            continue

        ranked = sorted(
            candidates,
            key=lambda graph: compute_graph_preference_score(
                graph,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            ),
            reverse=True,
        )

        if deduplicate_structures:
            unique_ranked = []
            seen_signatures = set()
            for graph in ranked:
                signature = graph_structure_signature(graph)
                if signature in seen_signatures:
                    continue
                seen_signatures.add(signature)
                unique_ranked.append(graph)
            ranked = unique_ranked

        if len(ranked) < 2:
            continue

        successful_graphs = [graph for graph in ranked if bool(graph.graph.get('is_correct', False))]
        failed_graphs = [graph for graph in ranked if not bool(graph.graph.get('is_correct', False))]

        if not successful_graphs:
            all_failed_tasks_skipped += 1
            continue

        winner = successful_graphs[0]
        winner_score = compute_graph_preference_score(
            winner,
            use_role_score=use_role_score,
            role_score_weight=role_score_weight,
        )
        added_pairs = 0

        # Prefer the most informative signal first: same-task success vs failure.
        for loser in failed_graphs:
            loser_score = compute_graph_preference_score(
                loser,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            if winner_score - loser_score < min_score_gap:
                continue

            preference_pairs.append({
                'winner': winner,
                'loser': loser,
                'winner_score': winner_score,
                'loser_score': loser_score,
                'task_key': task_key,
                'pair_type': 'success_vs_failure',
            })
            added_pairs += 1
            success_failure_pairs += 1

            if added_pairs >= max_pairs_per_task:
                break

        # If a task does not provide enough failed candidates, fall back to
        # ranking among successful graphs with different cost/complexity.
        if added_pairs < max_pairs_per_task:
            for loser in successful_graphs[1:]:
                loser_score = compute_graph_preference_score(
                    loser,
                    use_role_score=use_role_score,
                    role_score_weight=role_score_weight,
                )
                if winner_score - loser_score < min_score_gap:
                    continue

                preference_pairs.append({
                    'winner': winner,
                    'loser': loser,
                    'winner_score': winner_score,
                    'loser_score': loser_score,
                    'task_key': task_key,
                    'pair_type': 'success_vs_success',
                })
                added_pairs += 1
                success_success_pairs += 1

                if added_pairs >= max_pairs_per_task:
                    break

        if added_pairs > 0:
            task_count += 1

    summary = summarize_preference_pairs(
        preference_pairs,
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_success_failure_pairs=success_failure_pairs,
        num_success_success_pairs=success_success_pairs,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
    )
    return preference_pairs, summary


def build_preference_pairs_with_failed_cost(
    graphs,
    max_pairs_per_task=3,
    min_score_gap=1.0,
    min_failed_cost_gap=1.0,
    deduplicate_structures=True,
    use_role_score=False,
    role_score_weight=1.0,
):
    grouped_graphs = defaultdict(list)
    skipped_without_task = 0

    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    preference_pairs = []
    task_count = 0
    success_failure_pairs = 0
    success_success_pairs = 0
    failed_cost_pairs = 0
    all_failed_tasks_used = 0
    all_failed_tasks_skipped = 0

    for task_key, candidates in grouped_graphs.items():
        if len(candidates) < 2:
            continue

        ranked = sorted(
            candidates,
            key=lambda graph: compute_graph_preference_score(
                graph,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            ),
            reverse=True,
        )

        if deduplicate_structures:
            ranked = _deduplicate_graphs(ranked)

        if len(ranked) < 2:
            continue

        successful_graphs = [graph for graph in ranked if bool(graph.graph.get('is_correct', False))]
        failed_graphs = [graph for graph in ranked if not bool(graph.graph.get('is_correct', False))]

        if successful_graphs:
            winner = successful_graphs[0]
            winner_score = compute_graph_preference_score(
                winner,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            added_pairs = 0

            for loser in failed_graphs:
                loser_score = compute_graph_preference_score(
                    loser,
                    use_role_score=use_role_score,
                    role_score_weight=role_score_weight,
                )
                if winner_score - loser_score < min_score_gap:
                    continue
                preference_pairs.append({
                    'winner': winner,
                    'loser': loser,
                    'winner_score': winner_score,
                    'loser_score': loser_score,
                    'task_key': task_key,
                    'pair_type': 'success_vs_failure',
                })
                added_pairs += 1
                success_failure_pairs += 1
                if added_pairs >= max_pairs_per_task:
                    break

            if added_pairs < max_pairs_per_task:
                for loser in successful_graphs[1:]:
                    loser_score = compute_graph_preference_score(
                        loser,
                        use_role_score=use_role_score,
                        role_score_weight=role_score_weight,
                    )
                    if winner_score - loser_score < min_score_gap:
                        continue
                    preference_pairs.append({
                        'winner': winner,
                        'loser': loser,
                        'winner_score': winner_score,
                        'loser_score': loser_score,
                        'task_key': task_key,
                        'pair_type': 'success_vs_success',
                    })
                    added_pairs += 1
                    success_success_pairs += 1
                    if added_pairs >= max_pairs_per_task:
                        break

            if added_pairs > 0:
                task_count += 1
            continue

        failed_by_cost = _sort_by_cost(failed_graphs)
        added_pairs = 0
        for loser in reversed(failed_by_cost[1:]):
            winner = failed_by_cost[0]
            cost_gap = compute_graph_cost_score(loser) - compute_graph_cost_score(winner)
            if cost_gap < min_failed_cost_gap:
                continue
            winner_score = compute_graph_preference_score(
                winner,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            loser_score = compute_graph_preference_score(
                loser,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            preference_pairs.append({
                'winner': winner,
                'loser': loser,
                'winner_score': winner_score,
                'loser_score': loser_score,
                'task_key': task_key,
                'pair_type': 'failed_cost_cheaper_failure_vs_expensive_failure',
            })
            added_pairs += 1
            failed_cost_pairs += 1
            if added_pairs >= max_pairs_per_task:
                break

        if added_pairs > 0:
            task_count += 1
            all_failed_tasks_used += 1
        else:
            all_failed_tasks_skipped += 1

    summary = summarize_preference_pairs(
        preference_pairs,
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_success_failure_pairs=success_failure_pairs,
        num_success_success_pairs=success_success_pairs,
        num_failed_cost_pairs=failed_cost_pairs,
        num_all_failed_tasks_used=all_failed_tasks_used,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
        min_failed_cost_gap=min_failed_cost_gap,
    )
    return preference_pairs, summary


def build_preference_pairs_with_failed_effort(
    graphs,
    max_pairs_per_task=3,
    min_score_gap=1.0,
    min_failed_cost_gap=1.0,
    deduplicate_structures=True,
    use_role_score=False,
    role_score_weight=1.0,
):
    grouped_graphs = defaultdict(list)
    skipped_without_task = 0

    for graph in graphs:
        task_key = extract_task_key(graph)
        if task_key is None:
            skipped_without_task += 1
            continue
        grouped_graphs[task_key].append(graph)

    preference_pairs = []
    task_count = 0
    success_failure_pairs = 0
    success_success_pairs = 0
    failed_effort_pairs = 0
    all_failed_tasks_used = 0
    all_failed_tasks_skipped = 0

    for task_key, candidates in grouped_graphs.items():
        if len(candidates) < 2:
            continue

        ranked = sorted(
            candidates,
            key=lambda graph: compute_graph_preference_score(
                graph,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            ),
            reverse=True,
        )

        if deduplicate_structures:
            ranked = _deduplicate_graphs(ranked)

        if len(ranked) < 2:
            continue

        successful_graphs = [graph for graph in ranked if bool(graph.graph.get('is_correct', False))]
        failed_graphs = [graph for graph in ranked if not bool(graph.graph.get('is_correct', False))]

        if successful_graphs:
            winner = successful_graphs[0]
            winner_score = compute_graph_preference_score(
                winner,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            added_pairs = 0

            for loser in failed_graphs:
                loser_score = compute_graph_preference_score(
                    loser,
                    use_role_score=use_role_score,
                    role_score_weight=role_score_weight,
                )
                if winner_score - loser_score < min_score_gap:
                    continue
                preference_pairs.append({
                    'winner': winner,
                    'loser': loser,
                    'winner_score': winner_score,
                    'loser_score': loser_score,
                    'task_key': task_key,
                    'pair_type': 'success_vs_failure',
                })
                added_pairs += 1
                success_failure_pairs += 1
                if added_pairs >= max_pairs_per_task:
                    break

            if added_pairs < max_pairs_per_task:
                for loser in successful_graphs[1:]:
                    loser_score = compute_graph_preference_score(
                        loser,
                        use_role_score=use_role_score,
                        role_score_weight=role_score_weight,
                    )
                    if winner_score - loser_score < min_score_gap:
                        continue
                    preference_pairs.append({
                        'winner': winner,
                        'loser': loser,
                        'winner_score': winner_score,
                        'loser_score': loser_score,
                        'task_key': task_key,
                        'pair_type': 'success_vs_success',
                    })
                    added_pairs += 1
                    success_success_pairs += 1
                    if added_pairs >= max_pairs_per_task:
                        break

            if added_pairs > 0:
                task_count += 1
            continue

        failed_by_cost = _sort_by_cost(failed_graphs)
        added_pairs = 0
        cheapest_failure = failed_by_cost[0]
        for winner in reversed(failed_by_cost[1:]):
            cost_gap = compute_graph_cost_score(winner) - compute_graph_cost_score(cheapest_failure)
            if cost_gap < min_failed_cost_gap:
                continue
            winner_score = compute_graph_preference_score(
                winner,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            loser_score = compute_graph_preference_score(
                cheapest_failure,
                use_role_score=use_role_score,
                role_score_weight=role_score_weight,
            )
            preference_pairs.append({
                'winner': winner,
                'loser': cheapest_failure,
                'winner_score': winner_score,
                'loser_score': loser_score,
                'task_key': task_key,
                'pair_type': 'failed_effort_expensive_failure_vs_cheaper_failure',
            })
            added_pairs += 1
            failed_effort_pairs += 1
            if added_pairs >= max_pairs_per_task:
                break

        if added_pairs > 0:
            task_count += 1
            all_failed_tasks_used += 1
        else:
            all_failed_tasks_skipped += 1

    summary = summarize_preference_pairs(
        preference_pairs,
        num_graphs=len(graphs),
        num_task_groups=len(grouped_graphs),
        num_effective_tasks=task_count,
        num_success_failure_pairs=success_failure_pairs,
        num_success_success_pairs=success_success_pairs,
        num_failed_effort_pairs=failed_effort_pairs,
        num_all_failed_tasks_used=all_failed_tasks_used,
        num_all_failed_tasks_skipped=all_failed_tasks_skipped,
        skipped_without_task=skipped_without_task,
        min_failed_cost_gap=min_failed_cost_gap,
    )
    return preference_pairs, summary


def split_preference_pairs(preference_pairs, train_ratio=0.9, seed=42):
    shuffled_pairs = list(preference_pairs)
    random.Random(seed).shuffle(shuffled_pairs)

    if not shuffled_pairs:
        return [], []

    split_idx = max(1, int(len(shuffled_pairs) * train_ratio))
    split_idx = min(split_idx, len(shuffled_pairs) - 1) if len(shuffled_pairs) > 1 else len(shuffled_pairs)

    train_pairs = shuffled_pairs[:split_idx]
    val_pairs = shuffled_pairs[split_idx:] if split_idx < len(shuffled_pairs) else shuffled_pairs[:]
    return train_pairs, val_pairs


class GraphPreferenceDataset(torch.utils.data.Dataset):
    def __init__(self, preference_pairs):
        self.preference_pairs = preference_pairs

    def __getitem__(self, index):
        return self.preference_pairs[index]

    def __len__(self):
        return len(self.preference_pairs)
