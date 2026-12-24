import os
import json
import math
import asyncio
import time
import torch
import numpy as np
import argparse
import random
from tqdm import tqdm
from typing import List, Any, Dict, Iterator, Optional, Set, Tuple
import sys
import csv
import datetime
import glob
from collections import Counter, defaultdict
from types import SimpleNamespace

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

from mas_framework.utils.globals import Cost, PromptTokens, CompletionTokens
from sentence_transformers import SentenceTransformer
from mas_framework.llm.embedding_loader import get_sentence_transformer
from mas_framework.graph.graph import TestGraph
from experiment.utils import (
    Accuracy,
    convert_to_pyg_graph,
    generate_graph,
    load_model,
    run_test_graph_with_metrics,
)
from experiment.preference_utils import (
    communication_bucket_from_cost,
    compute_graph_communication_cost,
    load_communication_cost_thresholds,
)
from datasets.mmlu_pro_dataset import MMLUProDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model on MMLU")
    parser.add_argument('--agent_nums', type=int, default=6,
                        help="number of agents")
    parser.add_argument('--data_dir', type=str, default='../../ColdStartData_mmlu',
                        help="data directory")
    parser.add_argument('--batch_size', type=int, default=4,
                        help="batch size")
    parser.add_argument('--num_rounds', type=int, default=3,
                        help="number of inference rounds per query")
    parser.add_argument('--llm_name', type=str, default="Qwen3-8B-Mindie",
                        help="LLM model name")
    parser.add_argument('--llm_temperature', type=float, default=None,
                        help="Optional default LLM sampling temperature for all agent calls.")
    parser.add_argument('--domain', type=str, default="mmlu_pro",
                        help="dataset name")
    parser.add_argument('--limit_questions', type=int, default=999,
                        help="limit number of questions to evaluate")
    parser.add_argument('--question_ids', type=str, default=None,
                        help="Optional comma-separated zero-based question ids to evaluate, e.g. 13,18,53.")
    parser.add_argument('--question_id_file', type=str, default=None,
                        help="Optional file containing zero-based question ids to evaluate.")
    parser.add_argument('--decision_method', type=str, default="FinalRefer",
                        help="decision method for final node")
    parser.add_argument('--model_path', type=str, default='output/xxx',
                        help="path to pretrained model")
    parser.add_argument('--eval_batch_size', type=int, default=32,
                        help="evaluation batch size")
    parser.add_argument('--eval_concurrency', type=int, default=None,
                        help="Maximum number of question graphs to execute concurrently within an eval batch.")
    parser.add_argument('--temporal_mode', type=str, default='spatial',
                        choices=['none', 'self', 'spatial', 'full'],
                        help="Temporal memory mode for TestGraph rounds.")
    parser.add_argument('--final_history_mode', type=str, default='last',
                        choices=['none', 'full', 'last'],
                        help="How much dialogue history to pass to the final decision node (none/full/last).")
    parser.add_argument('--include_self_memory', action=argparse.BooleanOptionalAction, default=True,
                        help="Also feed each agent its own previous-round output.")
    parser.add_argument('--analyze_full_constraint', action='store_true',
                        help="Give analyze agents the full analyze constraint (role description + format block).")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed")
    parser.add_argument('--disable_thinking', action='store_true',
                        help="Disable Qwen3 thinking mode for all agent LLM calls.")
    parser.add_argument('--max_completion_tokens', type=int, default=None,
                        help="hard cap on completion tokens per LLM call.")
    parser.add_argument('--embedding_model', type=str, default="sentence-transformers/all-MiniLM-L6-v2",
                        help="model for task embeddings")
    parser.add_argument('--embedding_backend', type=str, default='direct',
                        choices=['direct', 'cached'],
                        help="'direct' matches the original SentenceTransformer loading path; "
                             "'cached' uses the project embedding loader.")
    parser.add_argument('--summary_log_file', type=str, default='./res_logs/evaluation_summary.jsonl',
                        help="log file to record evaluation summaries")
    parser.add_argument('--checkpoint_name', type=str, default=None,
                        help="Optional checkpoint filename to load from model_path, e.g. pref_best_model.pth")
    parser.add_argument('--detail_output_dir', type=str, default='./res_logs/details',
                        help="Directory for per-run detailed CSV files")
    parser.add_argument('--detail_file', type=str, default=None,
                        help="Optional explicit detailed CSV output path")
    parser.add_argument('--execution_mode', type=str, default='metrics',
                        choices=['metrics', 'legacy'],
                        help="'legacy' uses the original TestGraph.arun call path; "
                             "'metrics' records per-example usage/error metrics.")
    parser.add_argument('--save_generated_graphs_dir', type=str, default=None,
                        help="Optional directory to save generated PyG graphs during evaluation")
    parser.add_argument('--trace_output_dir', type=str, default=None,
                        help="Optional directory to save per-question node input/output traces as JSON")
    parser.add_argument('--communication_cost_thresholds', type=str, default=None,
                        help="Optional threshold JSON for generated graph communication buckets.")
    parser.add_argument('--communication_num_rounds', type=int, default=None,
                        help="Rounds used by the generated graph communication cost estimator.")
    parser.add_argument('--communication_temporal_mode', type=str,
                        choices=['none', 'self', 'spatial', 'full'], default=None,
                        help="Temporal mode used by the generated graph communication cost estimator.")
    parser.add_argument('--communication_final_history_mode', type=str,
                        choices=['none', 'full', 'last'], default=None,
                        help="Final history mode used by the generated graph communication cost estimator.")
    parser.add_argument('--communication_include_self_memory',
                        dest='communication_include_self_memory',
                        action='store_true',
                        default=None,
                        help="Include self-memory in generated graph communication cost.")
    parser.add_argument('--communication_no_self_memory',
                        dest='communication_include_self_memory',
                        action='store_false',
                        help="Disable self-memory in generated graph communication cost.")
    parser.add_argument('--communication_propagation_decay', type=float, default=1.0)
    parser.add_argument('--communication_call_weight', type=float, default=1.0)
    parser.add_argument('--communication_weight', type=float, default=1.0)
    parser.add_argument('--communication_final_weight', type=float, default=1.0)
    parser.add_argument('--graph_rerank_mode', type=str, default='off',
                        choices=['off', 'policy_logprob', 'dpo_delta', 'sft_prior'],
                        help="Sample multiple graphs and rerank before execution. Default is disabled.")
    parser.add_argument('--graph_rerank_num_samples', type=int, default=1,
                        help="Number of graph candidates sampled when graph reranking is enabled.")
    parser.add_argument('--graph_rerank_cost_weight', type=float, default=0.0,
                        help="Penalty weight applied to normalized communication cost during graph reranking.")
    parser.add_argument('--graph_rerank_selection', type=str, default='top_score',
                        choices=['top_score', 'accuracy_margin_cheapest'],
                        help="top_score selects highest final score.")
    parser.add_argument('--graph_rerank_accuracy_margin', type=float, default=0.0,
                        help="Allowed preference-score drop from the best candidate when using "
                             "--graph_rerank_selection accuracy_margin_cheapest.")
    parser.add_argument('--graph_rerank_score_normalization', type=str, default='none',
                        choices=['none', 'action_count', 'graph_size'],
                        help="Normalize policy/ref graph scores before reranking.")
    parser.add_argument('--graph_rerank_reference_model_dir', type=str, default=None,
                        help="Reference model directory for dpo_delta reranking.")
    parser.add_argument('--graph_rerank_reference_checkpoint', type=str, default=None,
                        help="Reference checkpoint for dpo_delta reranking.")
    parser.add_argument('--graph_rerank_sft_prior_dir', type=str, default=None,
                        help="Optional SFT data directory or role_aware_sft_summary.json used by --graph_rerank_mode sft_prior.")
    parser.add_argument('--graph_rerank_sft_prior_weight', type=float, default=0.0,
                        help="Optional additive SFT-template prior weight for policy_logprob/dpo_delta rerank.")
    parser.add_argument('--graph_rerank_dry_run', action='store_true',
                        help="Only sample/rerank graphs and write detail CSV; do not execute LLM graph runs.")

    args = parser.parse_args()
    # Non-mainline knobs fixed to their mainline defaults.
    args.budget_policy_json = None
    args.budget_filter_mode = 'off'
    args.budget_filter_num_samples = 1
    args.budget_policy_fallback = 'medium'
    args.budget_policy_allow_dataset_idx_lookup = False
    args.budget_policy_knn_k = 3
    args.budget_policy_min_similarity = None
    args.graph_ablation_variants = None
    args.graph_ablation_dry_run = False
    args.graph_ablation_summary_file = None
    args.graph_ablation_planner_mode = 'heuristic'
    args.graph_ablation_planner_granularity = 'task_role_prior'
    args.graph_ablation_planner_cache_file = None
    args.graph_ablation_planner_seed_cache_file = None
    args.graph_ablation_planner_llm_name = None
    args.graph_ablation_planner_max_tokens = 800
    args.graph_ablation_planner_temperature = 0.0
    args.graph_ablation_planner_concurrency = 4
    args.graph_ablation_disallow_planner_role_repeat = False
    args.anti_cascade_reconcile = False
    args.belief_revision_guard = False
    return args


def resolve_checkpoint_name(model_path, checkpoint_name=None, prefer_ef=True):
    if checkpoint_name:
        return checkpoint_name

    if prefer_ef:
        candidates = [
            "weighted_ef_best_model.pth",
            "ef_best_model.pth",
            "best_model.pth",
        ]
    else:
        candidates = [
            "best_model.pth",
            "weighted_ef_best_model.pth",
            "ef_best_model.pth",
        ]

    for candidate in candidates:
        if os.path.exists(os.path.join(model_path, candidate)):
            return candidate

    return "ef_best_model.pth" if prefer_ef else "best_model.pth"


def _slugify(value):
    cleaned = []
    for ch in str(value):
        if ch.isalnum() or ch in ('-', '_', '.'):
            cleaned.append(ch)
        else:
            cleaned.append('_')
    slug = ''.join(cleaned).strip('_')
    return slug[:160] or 'run'


def build_detail_file_path(args):
    if args.detail_file:
        return args.detail_file
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    model_slug = _slugify(os.path.basename(os.path.normpath(args.model_path)))
    checkpoint_slug = _slugify(os.path.splitext(args.resolved_checkpoint_name)[0])
    filename = f"{timestamp}__{model_slug}__{checkpoint_slug}.csv"
    return os.path.join(args.detail_output_dir, filename)


def _is_sentence_transformer_dir(path):
    if not path or not os.path.isdir(path):
        return False
    return (
        os.path.exists(os.path.join(path, "modules.json"))
        or os.path.exists(os.path.join(path, "0_Transformer", "config.json"))
    )


def resolve_embedding_model_source(model_name):
    if _is_sentence_transformer_dir(model_name):
        return model_name

    normalized_name = str(model_name).replace("/", "_")
    basename = os.path.basename(str(model_name).rstrip("/"))
    candidates = [
        os.path.join(REPO_ROOT, "models_cache", normalized_name),
        os.path.join(REPO_ROOT, "models_cache", basename),
    ]
    for candidate in candidates:
        if _is_sentence_transformer_dir(candidate):
            return candidate
    return model_name


def parse_question_id_filter(args) -> Optional[Set[int]]:
    ids = set()
    if args.question_ids:
        for part in str(args.question_ids).split(','):
            part = part.strip()
            if part:
                ids.add(int(part))
    if args.question_id_file:
        with open(args.question_id_file, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                payload = [
                    line.strip()
                    for line in content.splitlines()
                    if line.strip() and not line.strip().startswith("#")
                ]
            if isinstance(payload, dict):
                payload = payload.get("question_ids", payload.get("ids", []))
            for value in payload:
                ids.add(int(value))
    return ids or None


def graph_budget_label(graph):
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()
    mode = graph.graph.get('mode', 'Generated')
    if num_nodes <= 3 and num_edges <= 2:
        return 'sparse'
    if num_nodes >= 5 or mode in {'FullConnected', 'Mesh'} or num_edges >= num_nodes + 2:
        return 'dense'
    return 'medium'


def graph_signature(graph):
    roles = [
        str(graph.nodes[node].get('role', 'Unknown'))
        for node in sorted(graph.nodes())
    ]
    edges = [
        f"{int(src)}>{int(dst)}"
        for src, dst in sorted(graph.edges())
    ]
    return f"roles={','.join(roles)};edges={','.join(edges)}"


def build_communication_cost_config(args):
    return {
        'num_rounds': int(
            args.communication_num_rounds
            if args.communication_num_rounds is not None
            else args.num_rounds
        ),
        'temporal_mode': (
            args.communication_temporal_mode
            if args.communication_temporal_mode is not None
            else args.temporal_mode
        ),
        'final_history_mode': (
            args.communication_final_history_mode
            if args.communication_final_history_mode is not None
            else args.final_history_mode
        ),
        'include_self_memory': bool(
            args.communication_include_self_memory
            if args.communication_include_self_memory is not None
            else args.include_self_memory
        ),
        'propagation_decay': float(args.communication_propagation_decay),
        'call_weight': float(args.communication_call_weight),
        'communication_weight': float(args.communication_weight),
        'final_weight': float(args.communication_final_weight),
    }


def load_optional_communication_thresholds(args):
    if not args.communication_cost_thresholds:
        return None
    return load_communication_cost_thresholds(args.communication_cost_thresholds)


def generated_communication_metadata(graph, args):
    config = getattr(args, 'communication_cost_config', None)
    if not config:
        return {}
    cost = float(compute_graph_communication_cost(graph, **config))
    metadata = {
        'generated_communication_cost': cost,
    }
    thresholds = getattr(args, 'communication_cost_threshold_payload', None)
    if thresholds is not None:
        metadata['generated_communication_bucket'] = communication_bucket_from_cost(
            cost,
            thresholds,
        )
    return metadata


BUDGET_ORDER = ('sparse', 'medium', 'dense')
BUDGET_RANK = {label: idx for idx, label in enumerate(BUDGET_ORDER)}


def graph_policy_cost(graph, args):
    config = getattr(args, 'communication_cost_config', None)
    if config:
        return float(compute_graph_communication_cost(graph, **config))
    return float(graph.number_of_edges() * 10 + graph.number_of_nodes())


def graph_policy_bucket(graph, args):
    thresholds = getattr(args, 'communication_cost_threshold_payload', None)
    if thresholds is not None:
        return communication_bucket_from_cost(graph_policy_cost(graph, args), thresholds)
    return graph_budget_label(graph)


GRAPH_ABLATION_TOPOLOGIES = ("chain", "star", "layered")
GRAPH_ABLATION_BASE_VARIANTS = (
    "current",
    "planner_roles_model_edges",
    "model_roles_chain_edges",
    "model_roles_star_edges",
    "model_roles_layered_edges",
    "planner_roles_chain_edges",
    "planner_roles_star_edges",
    "planner_roles_layered_edges",
)
GRAPH_ABLATION_ALIASES = {
    "all": GRAPH_ABLATION_BASE_VARIANTS,
    "core": GRAPH_ABLATION_BASE_VARIANTS,
    "simple": (
        "model_roles_chain_edges",
        "model_roles_star_edges",
        "model_roles_layered_edges",
        "planner_roles_chain_edges",
        "planner_roles_star_edges",
        "planner_roles_layered_edges",
    ),
    "model_roles_simple_edges": (
        "model_roles_chain_edges",
        "model_roles_star_edges",
        "model_roles_layered_edges",
    ),
    "planner_roles_simple_edges": (
        "planner_roles_chain_edges",
        "planner_roles_star_edges",
        "planner_roles_layered_edges",
    ),
}


def parse_graph_ablation_variants(raw_value):
    if not raw_value:
        return []
    variants = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        expanded = GRAPH_ABLATION_ALIASES.get(token, (token,))
        for variant in expanded:
            if variant not in GRAPH_ABLATION_BASE_VARIANTS:
                raise ValueError(
                    f"Unknown graph ablation variant '{variant}'. "
                    f"Valid variants: {', '.join(GRAPH_ABLATION_BASE_VARIANTS)}; "
                    f"aliases: {', '.join(sorted(GRAPH_ABLATION_ALIASES))}."
                )
            if variant not in variants:
                variants.append(variant)
    return variants


def graph_ablation_uses_planner(variants):
    return any(str(variant).startswith("planner_roles") for variant in variants)


def graph_roles(graph):
    return [
        str(graph.nodes[node].get('role', 'Unknown'))
        for node in sorted(graph.nodes())
    ]


def graph_edges(graph):
    return [(int(src), int(dst)) for src, dst in sorted(graph.edges())]


def simple_topology_edges(topology, num_nodes):
    topology = str(topology).lower()
    if num_nodes <= 1:
        return []
    if topology == "chain":
        return [(idx, idx + 1) for idx in range(num_nodes - 1)]
    if topology == "star":
        return [(0, idx) for idx in range(1, num_nodes)]
    if topology == "layered":
        split = (num_nodes + 1) // 2
        first_layer = range(0, split)
        second_layer = range(split, num_nodes)
        return [(src, dst) for src in first_layer for dst in second_layer]
    raise ValueError(f"Unknown simple topology: {topology}")


def split_graph_ablation_variant(variant):
    if variant == "current":
        return "model", "model", None
    if variant == "planner_roles_model_edges":
        return "planner", "model", None
    if "_roles_" not in variant or not variant.endswith("_edges"):
        raise ValueError(f"Invalid graph ablation variant: {variant}")
    role_source, edge_token = variant.split("_roles_", 1)
    topology = edge_token[:-len("_edges")]
    if role_source not in {"model", "planner"} or topology not in GRAPH_ABLATION_TOPOLOGIES:
        raise ValueError(f"Invalid graph ablation variant: {variant}")
    return role_source, "simple", topology


def select_planner_roles_for_graph(plan, agent_num, topology_mode):
    from experiment.mmlu.role_aware_pool import llm_config_roles, llm_size_roles

    if plan.get("config_role_plans"):
        source_name, roles = llm_config_roles(plan, str(topology_mode), int(agent_num))
    else:
        source_name, roles = llm_size_roles(plan, int(agent_num))
    return source_name, list(roles)


def build_graph_with_roles_and_edges(
        base_graph,
        roles,
        edges,
        role_constraints_dict,
        variant,
        role_source,
        edge_source,
        topology,
        planner_role_source_name="",
):
    graph = base_graph.copy()
    nodes = sorted(graph.nodes())
    if len(roles) != len(nodes):
        raise ValueError(
            f"Role count mismatch for {variant}: got {len(roles)} roles for {len(nodes)} nodes."
        )

    for node, role in zip(nodes, roles):
        graph.nodes[node]['role'] = role
        graph.nodes[node]['constraint'] = role_constraints_dict.get(role, "")
        if 'role_embedding' in graph.nodes[node] and role != base_graph.nodes[node].get('role'):
            graph.nodes[node].pop('role_embedding', None)

    graph.remove_edges_from(list(graph.edges()))
    for src, dst in edges:
        if src in graph.nodes and dst in graph.nodes and src != dst:
            graph.add_edge(int(src), int(dst), label=1)

    graph.graph['roles'] = graph_roles(graph)
    if topology:
        graph.graph['mode'] = f"Ablation{topology.title()}"
    else:
        graph.graph['mode'] = base_graph.graph.get('mode', 'Generated')
    graph.graph['ablation_variant'] = variant
    graph.graph['ablation_role_source'] = role_source
    graph.graph['ablation_edge_source'] = edge_source
    graph.graph['ablation_topology'] = topology or "model"
    graph.graph['ablation_planner_role_source_name'] = planner_role_source_name
    graph.graph['ablation_base_graph_signature'] = graph_signature(base_graph)
    graph.graph['ablation_base_roles'] = graph_roles(base_graph)
    graph.graph['ablation_base_node_count'] = base_graph.number_of_nodes()
    graph.graph['ablation_base_edge_count'] = base_graph.number_of_edges()
    graph.graph['ablation_base_generated_mode'] = base_graph.graph.get('mode', 'Generated')
    return graph


def build_graph_ablation_variant_graphs(
        base_graph,
        variants,
        role_constraints_dict,
        role_plan=None,
):
    base_roles = graph_roles(base_graph)
    base_edges = graph_edges(base_graph)
    graphs = []
    for variant in variants:
        role_source, edge_source, topology = split_graph_ablation_variant(variant)
        planner_role_source_name = ""
        topology_mode = topology.title() if topology else base_graph.graph.get('mode', 'Generated')
        if role_source == "planner":
            planner_role_source_name, roles = select_planner_roles_for_graph(
                role_plan,
                base_graph.number_of_nodes(),
                topology_mode,
            )
        else:
            roles = list(base_roles)

        if edge_source == "simple":
            edges = simple_topology_edges(topology, base_graph.number_of_nodes())
        else:
            edges = list(base_edges)

        graphs.append(build_graph_with_roles_and_edges(
            base_graph=base_graph,
            roles=roles,
            edges=edges,
            role_constraints_dict=role_constraints_dict,
            variant=variant,
            role_source=role_source,
            edge_source=edge_source,
            topology=topology,
            planner_role_source_name=planner_role_source_name,
        ))
    return graphs


def default_graph_ablation_planner_cache_path(args):
    detail_base = os.path.splitext(args.detail_file or "graph_ablation_details.csv")[0]
    return f"{detail_base}__role_plans.jsonl"


def graph_ablation_planner_config_string(max_nodes=10):
    parts = []
    for agent_num in range(2, int(max_nodes) + 1):
        for mode in ("Chain", "Star", "Layered"):
            parts.append(f"{mode}:{agent_num}")
    return ",".join(parts)


def make_graph_ablation_planner_args(args):
    cache_file = (
        args.graph_ablation_planner_cache_file
        or default_graph_ablation_planner_cache_path(args)
    )
    cache_file = os.path.abspath(cache_file)
    seed_cache_file = (
        os.path.abspath(args.graph_ablation_planner_seed_cache_file)
        if args.graph_ablation_planner_seed_cache_file else None
    )
    return SimpleNamespace(
        planner_mode=args.graph_ablation_planner_mode,
        planner_granularity=args.graph_ablation_planner_granularity,
        planner_cache_file=cache_file,
        planner_seed_cache_file=seed_cache_file,
        planner_llm_name=args.graph_ablation_planner_llm_name,
        planner_max_tokens=args.graph_ablation_planner_max_tokens,
        planner_temperature=args.graph_ablation_planner_temperature,
        planner_concurrency=args.graph_ablation_planner_concurrency,
        llm_name=args.llm_name,
        disallow_llm_role_repeat=args.graph_ablation_disallow_planner_role_repeat,
        keep_random_layered_for_llm=False,
        config_source="custom",
        configs=graph_ablation_planner_config_string(),
        configs_per_task=0,
        sparse_configs="Chain:2,Chain:3,Star:3",
        medium_configs="Chain:4,Star:4,Layered:4",
        dense_configs="Chain:5,Star:5,Layered:5",
        sparse_per_task=0,
        medium_per_task=0,
        dense_per_task=0,
    )


def prepare_graph_ablation_context(args, variants):
    if not variants:
        return
    args.graph_ablation_variant_list = variants
    if not args.graph_ablation_summary_file:
        args.graph_ablation_summary_file = (
            f"{os.path.splitext(args.detail_file)[0]}__graph_ablation_summary.json"
        )
    if not args.save_generated_graphs_dir:
        args.save_generated_graphs_dir = (
            f"{os.path.splitext(args.detail_file)[0]}__graphs"
        )
    if not graph_ablation_uses_planner(variants):
        args.graph_ablation_plan_cache = {}
        args.graph_ablation_materialized_cache_keys = set()
        args.graph_ablation_planner_args = None
        return

    from experiment.mmlu.role_aware_pool import read_jsonl_by_key

    planner_args = make_graph_ablation_planner_args(args)
    args.graph_ablation_planner_args = planner_args
    seed_cache = read_jsonl_by_key(planner_args.planner_seed_cache_file, "dataset_idx")
    primary_cache = read_jsonl_by_key(planner_args.planner_cache_file, "dataset_idx")
    plan_cache = dict(seed_cache)
    plan_cache.update(primary_cache)
    args.graph_ablation_plan_cache = plan_cache
    args.graph_ablation_materialized_cache_keys = set(primary_cache.keys())


async def get_graph_ablation_role_plan(args, task_text, dataset_idx, subject):
    cache_key = str(dataset_idx)
    cache = getattr(args, 'graph_ablation_plan_cache', {})
    cached_plan = cache.get(cache_key)
    if cached_plan:
        return cached_plan

    from experiment.mmlu.role_aware_pool import append_jsonl, get_role_plan, heuristic_role_plan

    if args.graph_ablation_planner_mode == "cache_only":
        raise KeyError(
            f"No graph ablation role plan for dataset_idx={dataset_idx} in "
            f"{args.graph_ablation_planner_cache_file}"
        )
    if args.graph_ablation_planner_mode == "heuristic":
        plan = heuristic_role_plan(task_text, int(dataset_idx), subject=subject)
        planner_args = getattr(args, 'graph_ablation_planner_args', None)
        if planner_args and planner_args.planner_cache_file:
            append_jsonl(plan, planner_args.planner_cache_file)
            getattr(args, 'graph_ablation_materialized_cache_keys', set()).add(cache_key)
        cache[cache_key] = plan
        return plan

    planner_args = args.graph_ablation_planner_args
    return await get_role_plan(
        planner_args,
        task_text,
        int(dataset_idx),
        subject,
        cache,
        materialized_cache_keys=getattr(args, 'graph_ablation_materialized_cache_keys', None),
    )


def load_mmlu_subject_lookup_for_eval(split):
    from experiment.mmlu.role_aware_pool import load_subject_lookup

    return load_subject_lookup(split)


def graph_ablation_row_metadata(graph, base_graph, args):
    base_cost = float(compute_graph_communication_cost(
        base_graph,
        **getattr(args, 'communication_cost_config', {}),
    ))
    return {
        "ablation_variant": graph.graph.get('ablation_variant', ''),
        "ablation_role_source": graph.graph.get('ablation_role_source', ''),
        "ablation_edge_source": graph.graph.get('ablation_edge_source', ''),
        "ablation_topology": graph.graph.get('ablation_topology', ''),
        "ablation_planner_mode": args.graph_ablation_planner_mode,
        "ablation_planner_granularity": args.graph_ablation_planner_granularity,
        "ablation_planner_role_source_name": graph.graph.get('ablation_planner_role_source_name', ''),
        "ablation_base_node_count": base_graph.number_of_nodes(),
        "ablation_base_edge_count": base_graph.number_of_edges(),
        "ablation_base_generated_mode": base_graph.graph.get('mode', 'Generated'),
        "ablation_base_communication_cost": base_cost,
        "ablation_base_roles": "|".join(graph.graph.get('ablation_base_roles', [])),
        "ablation_base_graph_signature": graph.graph.get('ablation_base_graph_signature', ''),
    }


def _float_or_zero(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def _counter_dict(counter):
    items = [(str(key), int(value)) for key, value in counter.items()]
    return {key: value for key, value in sorted(items)}


def summarize_graph_ablation_rows(rows, args):
    by_variant = defaultdict(list)
    by_subject_variant = defaultdict(list)
    for row in rows:
        by_variant[row["ablation_variant"]].append(row)
        subject = row.get("subject") or "unknown"
        by_subject_variant[(subject, row["ablation_variant"])].append(row)

    per_variant = {}
    for variant, variant_rows in by_variant.items():
        role_counts = Counter()
        node_counts = Counter()
        edge_counts = Counter()
        signatures = Counter()
        communication_costs = []
        execution_costs = []
        prompt_tokens = []
        completion_tokens = []
        total_tokens = []
        correct = 0
        executed = 0
        for row in variant_rows:
            roles = [role for role in str(row.get("generated_roles", "")).split("|") if role]
            role_counts.update(roles)
            node_counts[str(row.get("node_count", ""))] += 1
            edge_counts[str(row.get("edge_count", ""))] += 1
            signatures[row.get("graph_signature", "")] += 1
            communication_costs.append(_float_or_zero(row.get("generated_communication_cost")))
            execution_costs.append(_float_or_zero(row.get("cost")))
            prompt_tokens.append(_float_or_zero(row.get("prompt_tokens")))
            completion_tokens.append(_float_or_zero(row.get("completion_tokens")))
            total_tokens.append(_float_or_zero(row.get("total_tokens")))
            if row.get("execution_error") != "graph_ablation_dry_run":
                executed += 1
                correct += int(bool(row.get("is_correct")))

        role_total = sum(role_counts.values()) or 1
        per_variant[variant] = {
            "count": len(variant_rows),
            "executed": executed,
            "accuracy": float(100.0 * correct / executed) if executed else None,
            "mean_generated_communication_cost": _mean(communication_costs),
            "mean_execution_cost": _mean(execution_costs),
            "mean_prompt_tokens": _mean(prompt_tokens),
            "mean_completion_tokens": _mean(completion_tokens),
            "mean_total_tokens": _mean(total_tokens),
            "node_count_counts": _counter_dict(node_counts),
            "edge_count_counts": _counter_dict(edge_counts),
            "role_counts": _counter_dict(role_counts),
            "role_share": {
                role: float(count) / float(role_total)
                for role, count in sorted(role_counts.items())
            },
            "unique_graph_count": len(signatures),
            "repeat_graph_fraction": (
                float(len(variant_rows) - len(signatures)) / float(len(variant_rows))
                if variant_rows else 0.0
            ),
            "top_graph_signatures": [
                {"signature": signature, "count": int(count)}
                for signature, count in signatures.most_common(10)
            ],
        }

    per_subject_variant = {}
    for (subject, variant), subject_rows in by_subject_variant.items():
        executed_rows = [
            row for row in subject_rows
            if row.get("execution_error") != "graph_ablation_dry_run"
        ]
        per_subject_variant[f"{subject}::{variant}"] = {
            "subject": subject,
            "variant": variant,
            "count": len(subject_rows),
            "executed": len(executed_rows),
            "accuracy": (
                100.0 * sum(int(bool(row.get("is_correct"))) for row in executed_rows) / len(executed_rows)
                if executed_rows else None
            ),
            "mean_generated_communication_cost": _mean(
                _float_or_zero(row.get("generated_communication_cost")) for row in subject_rows
            ),
            "mean_total_tokens": _mean(
                _float_or_zero(row.get("total_tokens")) for row in subject_rows
            ),
        }

    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "model_path": args.model_path,
        "checkpoint_name": args.resolved_checkpoint_name,
        "dry_run": bool(args.graph_ablation_dry_run or args.graph_rerank_dry_run),
        "variants": list(getattr(args, 'graph_ablation_variant_list', [])),
        "num_rows": len(rows),
        "detail_file": args.detail_file,
        "summary_file": args.graph_ablation_summary_file,
        "per_variant": per_variant,
        "per_subject_variant": per_subject_variant,
    }


def write_json_file(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


ROLE_FUNCTION_TYPE_FALLBACK = {
    "Knowlegable Expert": "general_solver",
    "Critic": "verifier",
    "Mathematician": "formal_reasoner",
    "Psychologist": "domain_specialist",
    "Historian": "context_specialist",
    "Doctor": "domain_specialist",
}


def _parse_json_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            payload = json.loads(text)
            if isinstance(payload, list):
                return [str(item) for item in payload]
        except json.JSONDecodeError:
            pass
    if "|" in text:
        return [part.strip() for part in text.split("|") if part.strip()]
    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    return [text]


def _graph_roles_for_prior(graph):
    roles = _parse_json_list(getattr(graph, 'selected_roles', None))
    if roles:
        return roles

    x_values = getattr(graph, 'x', None)
    if isinstance(x_values, list):
        roles = [
            str(item.get('role'))
            for item in x_values
            if isinstance(item, dict) and item.get('role')
        ]
        if roles:
            return roles

    nodes = getattr(graph, 'nodes', None)
    if callable(nodes):
        try:
            return [
                str(data.get('role', 'Unknown'))
                for _, data in graph.nodes(data=True)
            ]
        except TypeError:
            return [
                str(graph.nodes[node].get('role', 'Unknown'))
                for node in sorted(graph.nodes())
            ]
    return []


def _graph_role_functions_for_prior(graph):
    mapping = dict(ROLE_FUNCTION_TYPE_FALLBACK)
    role_plan = getattr(graph, 'role_plan', None)
    if hasattr(graph, 'graph') and hasattr(graph.graph, 'get'):
        role_plan = graph.graph.get('role_plan', role_plan)
    if isinstance(role_plan, dict):
        raw_mapping = role_plan.get('role_function_types')
        if isinstance(raw_mapping, dict):
            mapping.update({str(k): str(v) for k, v in raw_mapping.items()})

    return [
        mapping.get(role, ROLE_FUNCTION_TYPE_FALLBACK.get(role, role))
        for role in _graph_roles_for_prior(graph)
    ]


def _prior_key(values):
    return json.dumps(list(values), ensure_ascii=False, sort_keys=True)


def _graph_role_count_key_for_prior(graph):
    return _prior_key(sorted(Counter(_graph_roles_for_prior(graph)).items()))


def _graph_num_nodes_for_prior(graph):
    number_of_nodes = getattr(graph, 'number_of_nodes', None)
    if callable(number_of_nodes):
        return int(number_of_nodes())
    try:
        return int(getattr(graph, 'num_nodes', 0) or 0)
    except (TypeError, ValueError):
        return len(_graph_roles_for_prior(graph))


def _graph_edge_pairs_for_prior(graph):
    edges = getattr(graph, 'edges', None)
    if callable(edges):
        return [
            (int(src), int(dst))
            for src, dst in graph.edges()
        ]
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


def _graph_size_key_for_prior(graph):
    return f"{_graph_num_nodes_for_prior(graph)}n/{len(_graph_edge_pairs_for_prior(graph))}e"


def _graph_edge_pattern_key_for_prior(graph):
    return _prior_key([
        _graph_num_nodes_for_prior(graph),
        sorted(_graph_edge_pairs_for_prior(graph)),
    ])


def _graph_role_function_sequence_key_for_prior(graph):
    return _prior_key(_graph_role_functions_for_prior(graph))


def _graph_topology_key_for_prior(graph):
    mode = getattr(graph, 'mode', None)
    if mode:
        return str(mode)
    if hasattr(graph, 'graph') and hasattr(graph.graph, 'get'):
        return str(graph.graph.get('mode', 'Generated'))
    return 'Generated'


def _graph_workflow_for_prior(graph):
    roles = _graph_roles_for_prior(graph)
    function_types = _graph_role_functions_for_prior(graph)
    verifier_positions = [
        idx
        for idx, (role, function_type) in enumerate(zip(roles, function_types))
        if role == "Critic" or function_type == "verifier"
    ]
    last_verifier = verifier_positions[-1] if verifier_positions else None
    starts_nonverifier = bool(
        function_types
        and function_types[0] != "verifier"
        and roles
        and roles[0] != "Critic"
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
        "verifier_in_last2": bool(verifier_in_last2),
        "workflow_reasonable": bool(
            starts_nonverifier
            and verifier_in_last2
            and solver_before_verifier
        ),
    }


def _counter_lift(counter, key):
    # Add-one empirical template lift: unseen templates receive zero lift,
    # observed reliable SFT templates receive log(count + 1) evidence.
    return math.log(float(counter.get(key, 0)) + 1.0)


def _resolve_sft_prior_paths(path):
    if not path:
        return None, None
    if os.path.isdir(path):
        return path, os.path.join(path, "role_aware_sft_summary.json")
    return None, path


def _safe_torch_load(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def load_sft_template_prior(args):
    data_dir, summary_path = _resolve_sft_prior_paths(args.graph_rerank_sft_prior_dir)
    if args.graph_rerank_mode == 'sft_prior' and not args.graph_rerank_sft_prior_dir:
        raise ValueError("--graph_rerank_mode sft_prior requires --graph_rerank_sft_prior_dir")

    if not args.graph_rerank_sft_prior_dir:
        return None

    summary = {}
    if summary_path and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    context = dict(summary.get("reliable_diverse_context") or {})
    config = dict(summary.get("reliable_diverse_config") or {})

    role_counts = Counter(context.get("role_counts") or {})
    role_total = float(sum(role_counts.values()))
    role_proportions = dict(context.get("role_proportions") or {})
    if not role_proportions and role_total > 0:
        role_proportions = {
            role: float(count) / role_total
            for role, count in role_counts.items()
        }

    role_function_sequence_counts = Counter()
    role_count_counts = Counter()
    topology_counts = Counter()
    edge_pattern_counts = Counter()
    size_counts = Counter()
    costs = []

    if data_dir and os.path.isdir(data_dir):
        for graph_path in glob.glob(os.path.join(data_dir, "*.pt")):
            try:
                graph = _safe_torch_load(graph_path)
            except Exception:
                continue
            role_function_sequence_counts[_graph_role_function_sequence_key_for_prior(graph)] += 1
            role_count_counts[_graph_role_count_key_for_prior(graph)] += 1
            topology_counts[_graph_topology_key_for_prior(graph)] += 1
            edge_pattern_counts[_graph_edge_pattern_key_for_prior(graph)] += 1
            size_counts[_graph_size_key_for_prior(graph)] += 1
            try:
                costs.append(float(compute_graph_communication_cost(
                    graph,
                    **getattr(args, 'communication_cost_config', {}),
                )))
            except Exception:
                pass

    if costs and context.get("cost_q50") is None:
        sorted_costs = sorted(costs)
        mid = len(sorted_costs) // 2
        context["cost_q50"] = float(sorted_costs[mid])
        context["cost_q25"] = float(sorted_costs[len(sorted_costs) // 4])
        context["cost_q75"] = float(sorted_costs[(3 * len(sorted_costs)) // 4])
        context["cost_iqr"] = max(
            float(context["cost_q75"]) - float(context["cost_q25"]),
            1.0,
        )

    defaults = {
        "role_sequence_weight": 0.20,
        "topology_weight": 0.24,
        "size_weight": 0.08,
        "workflow_weight": 0.025,
        "cost_center_weight": 0.025,
        "role_anchor_weight": 0.75,
        "role_anchor_tolerance": 0.025,
    }
    for key, value in defaults.items():
        config.setdefault(key, value)

    prior = {
        "enabled": True,
        "data_dir": data_dir,
        "summary_path": summary_path,
        "context": context,
        "config": config,
        "role_proportions": role_proportions,
        "role_function_sequence_counts": role_function_sequence_counts,
        "role_count_counts": role_count_counts,
        "topology_counts": topology_counts,
        "edge_pattern_counts": edge_pattern_counts,
        "size_counts": size_counts,
    }
    print(
        "Loaded SFT template prior: "
        f"dir={data_dir}, role_seq_templates={len(role_function_sequence_counts)}, "
        f"topologies={len(topology_counts)}"
    )
    return prior


def score_graph_with_sft_template_prior(graph, args):
    prior = getattr(args, 'sft_template_prior', None)
    if not prior:
        return 0.0, {
            "prior": 0.0,
            "role_sequence": 0.0,
            "topology": 0.0,
            "role_count": 0.0,
            "workflow": 0.0,
            "role_anchor": 0.0,
            "cost_center": 0.0,
        }

    config = prior["config"]
    context = prior["context"]
    roles = _graph_roles_for_prior(graph)
    role_total = float(max(len(roles), 1))

    role_seq_score = (
        float(config["role_sequence_weight"])
        * _counter_lift(
            prior["role_function_sequence_counts"],
            _graph_role_function_sequence_key_for_prior(graph),
        )
    )
    topology_score = (
        0.25 * float(config["topology_weight"])
        * _counter_lift(
            prior["topology_counts"],
            _graph_topology_key_for_prior(graph),
        )
        + float(config["topology_weight"])
        * _counter_lift(
            prior["edge_pattern_counts"],
            _graph_edge_pattern_key_for_prior(graph),
        )
    )
    role_count_score = (
        0.5
        * float(config["size_weight"])
        * _counter_lift(
            prior["role_count_counts"],
            _graph_role_count_key_for_prior(graph),
        )
    )
    size_score = (
        float(config["size_weight"])
        * _counter_lift(
            prior["size_counts"],
            _graph_size_key_for_prior(graph),
        )
    )

    workflow = _graph_workflow_for_prior(graph)
    workflow_score = (
        float(config["workflow_weight"]) * float(workflow["workflow_reasonable"])
        + 0.6
        * float(config["workflow_weight"])
        * float(workflow["verifier_in_last2"])
    )

    target_role_props = prior.get("role_proportions") or {}
    role_counter = Counter(roles)
    role_drift = 0.0
    tolerance = float(config["role_anchor_tolerance"])
    for role in set(target_role_props) | set(role_counter):
        observed = float(role_counter.get(role, 0)) / role_total
        target = float(target_role_props.get(role, 0.0))
        role_drift += max(0.0, abs(observed - target) - tolerance)
    role_anchor_penalty = float(config["role_anchor_weight"]) * role_drift

    target_cost = context.get("cost_q50")
    if target_cost is None:
        cost_penalty = 0.0
    else:
        cost_penalty = (
            float(config["cost_center_weight"])
            * abs(graph_policy_cost(graph, args) - float(target_cost))
            / float(max(context.get("cost_iqr", 1.0), 1.0))
        )

    score = (
        role_seq_score
        + topology_score
        + role_count_score
        + size_score
        + workflow_score
        - role_anchor_penalty
        - cost_penalty
    )
    components = {
        "prior": float(score),
        "role_sequence": float(role_seq_score),
        "topology": float(topology_score),
        "role_count": float(role_count_score),
        "size": float(size_score),
        "workflow": float(workflow_score),
        "role_anchor": float(-role_anchor_penalty),
        "cost_center": float(-cost_penalty),
    }
    return float(score), components


def _normalize_task_text(value):
    return str(value or "").strip()


def _normalize_embedding(value):
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm <= 0.0:
        return array
    return array / norm


def load_budget_policy(args, sentence_model):
    if not args.budget_policy_json:
        return None
    with open(args.budget_policy_json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    tasks = payload.get("tasks", [])
    by_question_id = {}
    by_task_key = {}
    task_texts = []
    task_entries = []
    for entry in tasks:
        target_budget = entry.get("target_budget")
        if target_budget not in BUDGET_RANK:
            continue
        task_key = _normalize_task_text(entry.get("task_key"))
        normalized_entry = dict(entry)
        normalized_entry["target_budget"] = target_budget
        if task_key:
            by_task_key[task_key] = normalized_entry
            task_texts.append(task_key)
            task_entries.append(normalized_entry)
        for question_id in entry.get("question_ids", []) or []:
            by_question_id[str(question_id)] = normalized_entry

    embeddings = None
    if int(args.budget_policy_knn_k) > 0 and task_texts:
        encoded = sentence_model.encode(task_texts)
        embeddings = np.vstack([_normalize_embedding(item) for item in encoded])

    policy = {
        "payload": payload,
        "by_question_id": by_question_id,
        "by_task_key": by_task_key,
        "task_entries": task_entries,
        "task_embeddings": embeddings,
        "fallback_budget": payload.get("fallback_budget", args.budget_policy_fallback),
    }
    print(
        "Loaded budget policy: "
        f"{args.budget_policy_json} "
        f"(tasks={len(tasks)}, exact_ids={len(by_question_id)}, knn={'on' if embeddings is not None else 'off'})"
    )
    return policy


def resolve_budget_policy_target(args, detail_id, question_id, task_text, task_embedding):
    policy = getattr(args, "budget_policy_payload", None)
    if not policy or args.budget_filter_mode == 'off':
        return None, {
            "budget_policy_lookup": "off",
            "budget_policy_similarity": "",
            "budget_policy_neighbor_ids": "",
        }

    if getattr(args, "budget_policy_allow_dataset_idx_lookup", False):
        entry = policy["by_question_id"].get(str(detail_id))
        if entry is not None:
            return entry["target_budget"], {
                "budget_policy_lookup": "dataset_idx",
                "budget_policy_similarity": "",
                "budget_policy_neighbor_ids": str(detail_id),
            }

    normalized_task = _normalize_task_text(task_text)
    entry = policy["by_task_key"].get(normalized_task)
    if entry is not None:
        return entry["target_budget"], {
            "budget_policy_lookup": "task_key",
            "budget_policy_similarity": "",
            "budget_policy_neighbor_ids": "",
        }

    embeddings = policy.get("task_embeddings")
    task_entries = policy.get("task_entries") or []
    if embeddings is not None and len(task_entries) > 0:
        query = task_embedding.detach().cpu().numpy() if isinstance(task_embedding, torch.Tensor) else task_embedding
        query = _normalize_embedding(query)
        similarities = embeddings @ query
        k = max(1, min(int(args.budget_policy_knn_k), len(task_entries)))
        top_indices = np.argsort(-similarities)[:k]
        top_similarity = float(similarities[top_indices[0]])
        if args.budget_policy_min_similarity is None or top_similarity >= float(args.budget_policy_min_similarity):
            scores = {label: 0.0 for label in BUDGET_ORDER}
            neighbor_ids = []
            for idx in top_indices:
                entry = task_entries[int(idx)]
                weight = max(float(similarities[int(idx)]), 0.0)
                scores[entry["target_budget"]] += weight
                ids = entry.get("question_ids") or []
                neighbor_ids.append(str(ids[0]) if ids else str(int(idx)))
            target = max(
                BUDGET_ORDER,
                key=lambda label: (scores[label], -abs(BUDGET_RANK[label] - BUDGET_RANK['medium'])),
            )
            return target, {
                "budget_policy_lookup": "knn",
                "budget_policy_similarity": f"{top_similarity:.6f}",
                "budget_policy_neighbor_ids": "|".join(neighbor_ids),
            }

    return str(policy.get("fallback_budget") or args.budget_policy_fallback), {
        "budget_policy_lookup": "fallback",
        "budget_policy_similarity": "",
        "budget_policy_neighbor_ids": "",
    }


def select_budget_filtered_graph(candidates, target_budget, args):
    if not candidates:
        raise ValueError("No generated graph candidates to select from.")
    if not target_budget or target_budget not in BUDGET_RANK:
        selected = candidates[0]
        metadata = {
            "budget_policy_target": "",
            "budget_policy_selected_bucket": "",
            "budget_policy_candidate_buckets": "",
            "budget_policy_candidate_costs": "",
            "budget_policy_selection_mode": "first",
            "budget_policy_num_candidates": len(candidates),
        }
        return selected, metadata

    target_rank = BUDGET_RANK[target_budget]
    rows: List[Tuple[Any, str, float, int]] = []
    for idx, graph in enumerate(candidates):
        bucket = graph_policy_bucket(graph, args)
        cost = graph_policy_cost(graph, args)
        rows.append((graph, bucket, cost, idx))

    exact = [row for row in rows if row[1] == target_budget]
    if exact:
        selected_row = min(exact, key=lambda row: (row[2], row[3]))
        selection_mode = "exact_bucket"
    else:
        selected_row = min(
            rows,
            key=lambda row: (
                abs(BUDGET_RANK.get(row[1], BUDGET_RANK['medium']) - target_rank),
                0 if BUDGET_RANK.get(row[1], BUDGET_RANK['medium']) >= target_rank else 1,
                row[2],
                row[3],
            )
        )
        selection_mode = "nearest_bucket"

    metadata = {
        "budget_policy_target": target_budget,
        "budget_policy_selected_bucket": selected_row[1],
        "budget_policy_candidate_buckets": "|".join(row[1] for row in rows),
        "budget_policy_candidate_costs": "|".join(f"{row[2]:.3f}" for row in rows),
        "budget_policy_selection_mode": selection_mode,
        "budget_policy_num_candidates": len(candidates),
    }
    selected = selected_row[0]
    selected.graph.update(metadata)
    return selected, metadata


def graph_score_normalizer(graph, mode='none', num_nodes_to_consider=None):
    if mode == 'none':
        return 1.0
    num_nodes = float(graph.number_of_nodes())
    num_edges = float(graph.number_of_edges())
    if mode == 'graph_size':
        return max(num_nodes + num_edges, 1.0)
    if mode == 'action_count':
        max_prev = int(num_nodes if num_nodes_to_consider is None else num_nodes_to_consider)
        edge_actions = 0
        for node_idx in range(max(int(num_nodes), 0)):
            edge_actions += min(node_idx, max_prev)
        return max(float(num_nodes + 1 + edge_actions), 1.0)
    raise ValueError(f"Unsupported graph rerank score normalization: {mode}")


def load_reference_model_for_rerank(args):
    if args.graph_rerank_mode != 'dpo_delta':
        return None

    reference_model_dir = args.graph_rerank_reference_model_dir
    reference_checkpoint = args.graph_rerank_reference_checkpoint
    summary_path = os.path.join(args.model_path, "preference_run_summary.json")
    if (not reference_model_dir or not reference_checkpoint) and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        reference_model_dir = reference_model_dir or summary.get("model_dir")
        reference_checkpoint = reference_checkpoint or summary.get("checkpoint_name")

    if not reference_model_dir:
        raise ValueError(
            "--graph_rerank_mode dpo_delta requires --graph_rerank_reference_model_dir "
            "or a preference_run_summary.json containing model_dir."
        )
    reference_checkpoint = reference_checkpoint or resolve_checkpoint_name(
        reference_model_dir,
        checkpoint_name=None,
        prefer_ef=True,
    )
    print(
        "Loading graph rerank reference model: "
        f"{reference_model_dir}/{reference_checkpoint}"
    )
    return load_model(
        reference_model_dir,
        ef=True,
        checkpoint_name=reference_checkpoint,
    )


def should_graph_rerank(args):
    return args.graph_rerank_mode != 'off'


def score_graph_candidates_for_rerank(model, reference_model, candidates, task_embedding, args):
    if not candidates:
        return []

    task_embedding_batch = task_embedding.detach()
    if task_embedding_batch.dim() == 1:
        task_embedding_batch = task_embedding_batch.unsqueeze(0)
    task_embedding_batch = task_embedding_batch.expand(len(candidates), -1).to(model.args.device)

    with torch.no_grad():
        policy_scores, _ = model.compute_graph_logprob(candidates, task_embedding_batch)
        policy_scores = policy_scores.detach().cpu().float().numpy()
        if args.graph_rerank_mode == 'dpo_delta':
            if reference_model is None:
                raise ValueError("reference_model is required for dpo_delta reranking")
            ref_task_embedding = task_embedding.detach()
            if ref_task_embedding.dim() == 1:
                ref_task_embedding = ref_task_embedding.unsqueeze(0)
            ref_task_embedding = ref_task_embedding.expand(len(candidates), -1).to(reference_model.args.device)
            reference_scores, _ = reference_model.compute_graph_logprob(candidates, ref_task_embedding)
            reference_scores = reference_scores.detach().cpu().float().numpy()
        else:
            reference_scores = np.zeros_like(policy_scores)

    costs = np.asarray([graph_policy_cost(graph, args) for graph in candidates], dtype=np.float64)
    cost_min = float(np.min(costs)) if len(costs) else 0.0
    cost_max = float(np.max(costs)) if len(costs) else 0.0
    cost_denom = max(cost_max - cost_min, 1.0)

    rows = []
    for idx, graph in enumerate(candidates):
        prior_score, prior_components = score_graph_with_sft_template_prior(graph, args)
        normalizer = graph_score_normalizer(
            graph,
            mode=args.graph_rerank_score_normalization,
            num_nodes_to_consider=getattr(model, 'num_nodes_to_consider', None),
        )
        policy_score = float(policy_scores[idx]) / normalizer
        reference_score = float(reference_scores[idx]) / normalizer
        if args.graph_rerank_mode == 'dpo_delta':
            preference_score = policy_score - reference_score
        elif args.graph_rerank_mode == 'sft_prior':
            preference_score = prior_score
        else:
            preference_score = policy_score
            if getattr(args, 'sft_template_prior', None) is not None:
                preference_score += (
                    float(args.graph_rerank_sft_prior_weight) * prior_score
                )
        normalized_cost = (float(costs[idx]) - cost_min) / cost_denom
        final_score = preference_score - float(args.graph_rerank_cost_weight) * normalized_cost
        rows.append({
            "idx": int(idx),
            "graph": graph,
            "policy_score": float(policy_score),
            "reference_score": float(reference_score),
            "preference_score": float(preference_score),
            "sft_prior_score": float(prior_score),
            "sft_prior_components": prior_components,
            "communication_cost": float(costs[idx]),
            "normalized_cost": float(normalized_cost),
            "final_score": float(final_score),
            "bucket": graph_policy_bucket(graph, args),
        })
    return rows


def select_reranked_graph(model, reference_model, candidates, task_embedding, args):
    score_rows = score_graph_candidates_for_rerank(
        model,
        reference_model,
        candidates,
        task_embedding,
        args,
    )
    if not score_rows:
        raise ValueError("No generated graph candidates to rerank.")
    top_preference_row = max(
        score_rows,
        key=lambda row: (row["preference_score"], -row["communication_cost"], -row["idx"]),
    )
    cheapest_row = min(score_rows, key=lambda row: (row["communication_cost"], -row["preference_score"], row["idx"]))
    top_preference_score = float(top_preference_row["preference_score"])
    accuracy_margin = max(0.0, float(args.graph_rerank_accuracy_margin))

    if args.graph_rerank_selection == 'accuracy_margin_cheapest':
        eligible_rows = [
            row for row in score_rows
            if row["preference_score"] >= top_preference_score - accuracy_margin
        ]
        selected = min(
            eligible_rows,
            key=lambda row: (row["communication_cost"], -row["preference_score"], row["idx"]),
        )
        selection_reason = "accuracy_margin_cheapest"
    else:
        eligible_rows = [top_preference_row]
        selected = max(
            score_rows,
            key=lambda row: (row["final_score"], -row["communication_cost"], -row["idx"]),
        )
        selection_reason = "top_score"

    selected_is_top_preference = int(selected["idx"] == top_preference_row["idx"])
    selected_is_cheapest = int(selected["idx"] == cheapest_row["idx"])
    score_gap_top_vs_selected = top_preference_score - float(selected["preference_score"])
    score_gap_top_vs_cheapest = top_preference_score - float(cheapest_row["preference_score"])
    cost_gap_top_vs_selected = float(top_preference_row["communication_cost"]) - float(selected["communication_cost"])
    cost_gap_top_vs_cheapest = float(top_preference_row["communication_cost"]) - float(cheapest_row["communication_cost"])
    selected_graph = selected["graph"]
    metadata = {
        "graph_rerank_mode": args.graph_rerank_mode,
        "graph_rerank_selection": args.graph_rerank_selection,
        "graph_rerank_accuracy_margin": f"{accuracy_margin:.6f}",
        "graph_rerank_num_candidates": len(score_rows),
        "graph_rerank_eligible_count": len(eligible_rows),
        "graph_rerank_selected_idx": selected["idx"],
        "graph_rerank_selected_bucket": selected["bucket"],
        "graph_rerank_top_preference_idx": top_preference_row["idx"],
        "graph_rerank_cheapest_idx": cheapest_row["idx"],
        "graph_rerank_selected_is_top_preference": selected_is_top_preference,
        "graph_rerank_selected_is_cheapest": selected_is_cheapest,
        "graph_rerank_selection_reason": selection_reason,
        "graph_rerank_selected_policy_score": f"{selected['policy_score']:.6f}",
        "graph_rerank_selected_reference_score": f"{selected['reference_score']:.6f}",
        "graph_rerank_selected_preference_score": f"{selected['preference_score']:.6f}",
        "graph_rerank_selected_sft_prior_score": f"{selected['sft_prior_score']:.6f}",
        "graph_rerank_selected_final_score": f"{selected['final_score']:.6f}",
        "graph_rerank_selected_cost": f"{selected['communication_cost']:.6f}",
        "graph_rerank_top_preference_score": f"{top_preference_row['preference_score']:.6f}",
        "graph_rerank_cheapest_preference_score": f"{cheapest_row['preference_score']:.6f}",
        "graph_rerank_cheapest_cost": f"{cheapest_row['communication_cost']:.6f}",
        "graph_rerank_score_gap_top_vs_selected": f"{score_gap_top_vs_selected:.6f}",
        "graph_rerank_score_gap_top_vs_cheapest": f"{score_gap_top_vs_cheapest:.6f}",
        "graph_rerank_cost_gap_top_vs_selected": f"{cost_gap_top_vs_selected:.6f}",
        "graph_rerank_cost_gap_top_vs_cheapest": f"{cost_gap_top_vs_cheapest:.6f}",
        "graph_rerank_candidate_buckets": "|".join(row["bucket"] for row in score_rows),
        "graph_rerank_candidate_costs": "|".join(f"{row['communication_cost']:.3f}" for row in score_rows),
        "graph_rerank_candidate_policy_scores": "|".join(f"{row['policy_score']:.6f}" for row in score_rows),
        "graph_rerank_candidate_reference_scores": "|".join(f"{row['reference_score']:.6f}" for row in score_rows),
        "graph_rerank_candidate_preference_scores": "|".join(f"{row['preference_score']:.6f}" for row in score_rows),
        "graph_rerank_candidate_sft_prior_scores": "|".join(f"{row['sft_prior_score']:.6f}" for row in score_rows),
        "graph_rerank_candidate_final_scores": "|".join(f"{row['final_score']:.6f}" for row in score_rows),
    }
    selected_graph.graph.update(metadata)
    return selected_graph, metadata, score_rows


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_trace_json(
        args,
        detail_id,
        record,
        question,
        generated_graph,
        trace_events,
        execution_result,
        predicted_answer,
        is_correct,
        target_answer,
):
    if not args.trace_output_dir:
        return
    os.makedirs(args.trace_output_dir, exist_ok=True)
    trace_record = {
        "dataset": "mmlu_pro",
        "id": int(detail_id),
        "question": question,
        "target_answer": target_answer,
        "predicted_answer": predicted_answer,
        "is_correct": bool(is_correct),
        "model_path": args.model_path,
        "checkpoint_name": args.resolved_checkpoint_name,
        "llm_name": args.llm_name,
        "llm_temperature": args.llm_temperature,
        "decision_method": args.decision_method,
        "num_rounds": args.num_rounds,
        "temporal_mode": args.temporal_mode,
        "final_history_mode": args.final_history_mode,
        "include_self_memory": args.include_self_memory,
        "structured_agent_output": False,
        "anti_cascade_reconcile": getattr(args, "anti_cascade_reconcile", False),
        "belief_revision_guard": getattr(args, "belief_revision_guard", False),
        "execution_result": _json_safe(execution_result),
        "graph": {
            "node_count": generated_graph.number_of_nodes(),
            "edge_count": generated_graph.number_of_edges(),
            "generated_mode": generated_graph.graph.get('mode', 'Generated'),
            "generated_budget": graph_budget_label(generated_graph),
            **generated_communication_metadata(generated_graph, args),
            "budget_policy": {
                "target": generated_graph.graph.get("budget_policy_target", ""),
                "selected_bucket": generated_graph.graph.get("budget_policy_selected_bucket", ""),
                "candidate_buckets": generated_graph.graph.get("budget_policy_candidate_buckets", ""),
                "candidate_costs": generated_graph.graph.get("budget_policy_candidate_costs", ""),
                "selection_mode": generated_graph.graph.get("budget_policy_selection_mode", ""),
                "lookup": generated_graph.graph.get("budget_policy_lookup", ""),
                "similarity": generated_graph.graph.get("budget_policy_similarity", ""),
                "neighbor_ids": generated_graph.graph.get("budget_policy_neighbor_ids", ""),
                "num_candidates": generated_graph.graph.get("budget_policy_num_candidates", ""),
            },
            "graph_rerank": {
                "mode": generated_graph.graph.get("graph_rerank_mode", ""),
                "selection": generated_graph.graph.get("graph_rerank_selection", ""),
                "accuracy_margin": generated_graph.graph.get("graph_rerank_accuracy_margin", ""),
                "num_candidates": generated_graph.graph.get("graph_rerank_num_candidates", ""),
                "eligible_count": generated_graph.graph.get("graph_rerank_eligible_count", ""),
                "selected_idx": generated_graph.graph.get("graph_rerank_selected_idx", ""),
                "selected_bucket": generated_graph.graph.get("graph_rerank_selected_bucket", ""),
                "top_preference_idx": generated_graph.graph.get("graph_rerank_top_preference_idx", ""),
                "cheapest_idx": generated_graph.graph.get("graph_rerank_cheapest_idx", ""),
                "selected_is_top_preference": generated_graph.graph.get("graph_rerank_selected_is_top_preference", ""),
                "selected_is_cheapest": generated_graph.graph.get("graph_rerank_selected_is_cheapest", ""),
                "selection_reason": generated_graph.graph.get("graph_rerank_selection_reason", ""),
                "selected_policy_score": generated_graph.graph.get("graph_rerank_selected_policy_score", ""),
                "selected_reference_score": generated_graph.graph.get("graph_rerank_selected_reference_score", ""),
                "selected_preference_score": generated_graph.graph.get("graph_rerank_selected_preference_score", ""),
                "selected_sft_prior_score": generated_graph.graph.get("graph_rerank_selected_sft_prior_score", ""),
                "selected_final_score": generated_graph.graph.get("graph_rerank_selected_final_score", ""),
                "selected_cost": generated_graph.graph.get("graph_rerank_selected_cost", ""),
                "top_preference_score": generated_graph.graph.get("graph_rerank_top_preference_score", ""),
                "cheapest_preference_score": generated_graph.graph.get("graph_rerank_cheapest_preference_score", ""),
                "cheapest_cost": generated_graph.graph.get("graph_rerank_cheapest_cost", ""),
                "score_gap_top_vs_selected": generated_graph.graph.get("graph_rerank_score_gap_top_vs_selected", ""),
                "score_gap_top_vs_cheapest": generated_graph.graph.get("graph_rerank_score_gap_top_vs_cheapest", ""),
                "cost_gap_top_vs_selected": generated_graph.graph.get("graph_rerank_cost_gap_top_vs_selected", ""),
                "cost_gap_top_vs_cheapest": generated_graph.graph.get("graph_rerank_cost_gap_top_vs_cheapest", ""),
                "candidate_buckets": generated_graph.graph.get("graph_rerank_candidate_buckets", ""),
                "candidate_costs": generated_graph.graph.get("graph_rerank_candidate_costs", ""),
                "candidate_policy_scores": generated_graph.graph.get("graph_rerank_candidate_policy_scores", ""),
                "candidate_reference_scores": generated_graph.graph.get("graph_rerank_candidate_reference_scores", ""),
                "candidate_preference_scores": generated_graph.graph.get("graph_rerank_candidate_preference_scores", ""),
                "candidate_sft_prior_scores": generated_graph.graph.get("graph_rerank_candidate_sft_prior_scores", ""),
                "candidate_final_scores": generated_graph.graph.get("graph_rerank_candidate_final_scores", ""),
            },
            "graph_ablation": {
                "variant": generated_graph.graph.get("ablation_variant", ""),
                "role_source": generated_graph.graph.get("ablation_role_source", ""),
                "edge_source": generated_graph.graph.get("ablation_edge_source", ""),
                "topology": generated_graph.graph.get("ablation_topology", ""),
                "planner_role_source_name": generated_graph.graph.get("ablation_planner_role_source_name", ""),
                "base_graph_signature": generated_graph.graph.get("ablation_base_graph_signature", ""),
            },
            "generated_roles": generated_graph.graph.get('roles', []),
            "graph_signature": graph_signature(generated_graph),
        },
        "trace_events": _json_safe(trace_events or []),
    }
    variant = generated_graph.graph.get("ablation_variant")
    suffix = f"_{_slugify(variant)}" if variant else ""
    filename = os.path.join(args.trace_output_dir, f"q{int(detail_id):04d}{suffix}_trace.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(trace_record, f, ensure_ascii=False, indent=2)


def save_generated_pyg_graph(pyg_data, graph, args, detail_id, task_text):
    if not args.save_generated_graphs_dir:
        return
    os.makedirs(args.save_generated_graphs_dir, exist_ok=True)
    pyg_data.question = task_text
    pyg_data.question_id = int(detail_id)
    pyg_data.model_path = args.model_path
    pyg_data.checkpoint_name = args.resolved_checkpoint_name
    pyg_data.generated_budget = graph_budget_label(graph)
    communication_metadata = generated_communication_metadata(graph, args)
    for key, value in communication_metadata.items():
        setattr(pyg_data, key, value)
    pyg_data.generated_signature = graph_signature(graph)
    pyg_data.generated_roles = graph.graph.get('roles', [])
    for key in (
        "ablation_variant",
        "ablation_role_source",
        "ablation_edge_source",
        "ablation_topology",
        "ablation_planner_role_source_name",
        "ablation_base_graph_signature",
        "ablation_base_roles",
    ):
        if key in graph.graph:
            setattr(pyg_data, key, graph.graph.get(key))
    variant = graph.graph.get("ablation_variant")
    suffix = f"_{_slugify(variant)}" if variant else ""
    filename = (
        f"q{int(detail_id):04d}{suffix}_n{graph.number_of_nodes()}"
        f"_e{graph.number_of_edges()}.pt"
    )
    torch.save(pyg_data, os.path.join(args.save_generated_graphs_dir, filename))


def disabled_budget_policy_metadata(selection_mode="off"):
    return {
        "budget_policy_lookup": "off",
        "budget_policy_similarity": "",
        "budget_policy_neighbor_ids": "",
        "budget_policy_target": "",
        "budget_policy_selected_bucket": "",
        "budget_policy_candidate_buckets": "",
        "budget_policy_candidate_costs": "",
        "budget_policy_selection_mode": selection_mode,
        "budget_policy_num_candidates": 0,
    }


def disabled_graph_rerank_metadata():
    return {
        "graph_rerank_mode": "off",
        "graph_rerank_selection": "",
        "graph_rerank_accuracy_margin": "",
        "graph_rerank_num_candidates": 0,
        "graph_rerank_eligible_count": "",
        "graph_rerank_selected_idx": "",
        "graph_rerank_selected_bucket": "",
        "graph_rerank_top_preference_idx": "",
        "graph_rerank_cheapest_idx": "",
        "graph_rerank_selected_is_top_preference": "",
        "graph_rerank_selected_is_cheapest": "",
        "graph_rerank_selection_reason": "",
        "graph_rerank_selected_policy_score": "",
        "graph_rerank_selected_reference_score": "",
        "graph_rerank_selected_preference_score": "",
        "graph_rerank_selected_sft_prior_score": "",
        "graph_rerank_selected_final_score": "",
        "graph_rerank_selected_cost": "",
        "graph_rerank_top_preference_score": "",
        "graph_rerank_cheapest_preference_score": "",
        "graph_rerank_cheapest_cost": "",
        "graph_rerank_score_gap_top_vs_selected": "",
        "graph_rerank_score_gap_top_vs_cheapest": "",
        "graph_rerank_cost_gap_top_vs_selected": "",
        "graph_rerank_cost_gap_top_vs_cheapest": "",
        "graph_rerank_candidate_buckets": "",
        "graph_rerank_candidate_costs": "",
        "graph_rerank_candidate_policy_scores": "",
        "graph_rerank_candidate_reference_scores": "",
        "graph_rerank_candidate_preference_scores": "",
        "graph_rerank_candidate_sft_prior_scores": "",
        "graph_rerank_candidate_final_scores": "",
    }


async def evaluate_graph_ablation(
        model,
        dataset,
        sentence_model,
        role_constraints_dict,
        args,
        reference_model=None,
) -> float:
    print(f"Evaluating graph ablations on {dataset.__class__.__name__}")
    variants = list(getattr(args, 'graph_ablation_variant_list', []))
    if not variants:
        raise ValueError("--graph_ablation_variants was enabled but no variants were parsed.")

    dry_run = bool(args.graph_ablation_dry_run or args.graph_rerank_dry_run)
    use_planner = graph_ablation_uses_planner(variants)
    subject_lookup = load_mmlu_subject_lookup_for_eval(getattr(dataset, "split", "val"))
    limit_questions = args.limit_questions
    question_id_filter = getattr(args, 'question_id_filter', None)
    accuracy_by_variant = defaultdict(Accuracy)
    overall_accuracy = Accuracy()
    summary_rows = []

    def eval_loader(batch_size: int) -> Iterator[List[Any]]:
        records = []
        for i_record, record in enumerate(dataset):
            if question_id_filter is None and limit_questions is not None and i_record >= limit_questions:
                break
            if question_id_filter is not None and i_record not in question_id_filter:
                continue
            records.append((i_record, record))
            if len(records) >= batch_size:
                yield records
                records = []
        if records:
            yield records

    if question_id_filter is not None:
        data_len = sum(1 for idx in question_id_filter if 0 <= idx < len(dataset))
    else:
        data_len = min(len(dataset), limit_questions) if limit_questions is not None else len(dataset)
    num_batches = int(math.ceil(data_len / args.eval_batch_size))

    for _, record_batch in tqdm(enumerate(eval_loader(batch_size=args.eval_batch_size)), total=num_batches):
        start_ts = time.time()
        answer_jobs = []
        row_contexts = []

        for detail_id, record in record_batch:
            detail_id = int(detail_id)
            input_dict = dataset.record_to_input(record)
            task_text = input_dict['task']
            question_id = detail_id + 1
            subject = subject_lookup.get(detail_id, "")
            task_embedding = torch.tensor(
                sentence_model.encode(task_text),
                device=model.args.device
            ).float()

            graph_rerank_enabled = should_graph_rerank(args)
            budget_filter_enabled = (
                args.budget_filter_mode != 'off'
                and getattr(args, 'budget_policy_payload', None) is not None
            )
            if graph_rerank_enabled:
                num_graph_samples = max(1, int(args.graph_rerank_num_samples))
            elif budget_filter_enabled:
                num_graph_samples = max(1, int(args.budget_filter_num_samples))
            else:
                num_graph_samples = 1

            generated_candidates = generate_graph(
                model,
                task_embedding,
                role_constraints_dict,
                question_id=question_id,
                num_samples=num_graph_samples,
            )
            if graph_rerank_enabled:
                base_graph, graph_rerank_metadata, _ = select_reranked_graph(
                    model,
                    reference_model,
                    generated_candidates,
                    task_embedding,
                    args,
                )
                budget_policy_metadata = disabled_budget_policy_metadata(
                    selection_mode="disabled_by_graph_rerank"
                )
            else:
                target_budget, lookup_metadata = resolve_budget_policy_target(
                    args=args,
                    detail_id=detail_id,
                    question_id=question_id,
                    task_text=task_text,
                    task_embedding=task_embedding,
                )
                base_graph, selection_metadata = select_budget_filtered_graph(
                    generated_candidates,
                    target_budget,
                    args,
                )
                budget_policy_metadata = {**lookup_metadata, **selection_metadata}
                graph_rerank_metadata = disabled_graph_rerank_metadata()

            base_graph.graph.update(budget_policy_metadata)
            base_graph.graph.update(graph_rerank_metadata)
            role_plan = None
            if use_planner:
                role_plan = await get_graph_ablation_role_plan(
                    args,
                    task_text,
                    detail_id,
                    subject,
                )

            variant_graphs = build_graph_ablation_variant_graphs(
                base_graph,
                variants,
                role_constraints_dict,
                role_plan=role_plan,
            )

            for graph in variant_graphs:
                graph.graph.update(budget_policy_metadata)
                graph.graph.update(graph_rerank_metadata)
                pyg_data = convert_to_pyg_graph(graph, task_text)
                for key, value in {**budget_policy_metadata, **graph_rerank_metadata}.items():
                    setattr(pyg_data, key, value)
                save_generated_pyg_graph(
                    pyg_data,
                    graph,
                    args,
                    detail_id=detail_id,
                    task_text=task_text,
                )

                trace_events = None
                if dry_run:
                    answer_jobs.append(None)
                else:
                    tg = TestGraph(
                        domain=args.domain,
                        llm_name=args.llm_name,
                        decision_method=args.decision_method,
                        pyg_data=pyg_data,
                        temporal_mode=args.temporal_mode,
                        final_history_mode=args.final_history_mode,
                        include_self_memory=args.include_self_memory,
                        structured_agent_output=False,
                        anti_cascade_reconcile=args.anti_cascade_reconcile,
                        belief_revision_guard=args.belief_revision_guard,
                        analyze_full_constraint=args.analyze_full_constraint,
                        analyze_brevity_words=550,
                    )
                    trace_events = tg.enable_trace() if args.trace_output_dir else None
                    if args.execution_mode == 'legacy':
                        answer_jobs.append(lambda tg=tg, input_dict=input_dict: tg.arun(input_dict, args.num_rounds))
                    else:
                        answer_jobs.append(
                            lambda tg=tg, input_dict=input_dict: run_test_graph_with_metrics(
                                tg,
                                input_dict,
                                args.num_rounds,
                            )
                        )

                row_contexts.append({
                    "detail_id": detail_id,
                    "record": record,
                    "question": task_text,
                    "subject": subject,
                    "graph": graph,
                    "base_graph": base_graph,
                    "trace_events": trace_events,
                    "budget_policy_metadata": budget_policy_metadata,
                    "graph_rerank_metadata": graph_rerank_metadata,
                })

        if dry_run:
            execution_results = [
                {
                    "raw_result": None,
                    "error": "graph_ablation_dry_run",
                    "latency": 0.0,
                    "cost": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
                for _ in answer_jobs
            ]
        elif args.eval_concurrency is not None and args.eval_concurrency > 0:
            raw_execution_results = []
            for start in range(0, len(answer_jobs), args.eval_concurrency):
                raw_execution_results.extend(
                    await asyncio.gather(
                        *(job() for job in answer_jobs[start:start + args.eval_concurrency])
                    )
                )
            execution_results = raw_execution_results
        else:
            execution_results = await asyncio.gather(*(job() for job in answer_jobs))

        for context, execution_result in zip(row_contexts, execution_results):
            record = context["record"]
            graph = context["graph"]
            raw_answer = execution_result["raw_result"]
            answer = dataset.postprocess_answer(raw_answer) if raw_answer is not None else "__execution_failed__"
            target_answer = dataset.record_to_target_answer(record)
            variant = graph.graph.get("ablation_variant", "")
            if dry_run:
                is_correct = False
            else:
                is_correct = accuracy_by_variant[variant].update(answer, target_answer)
                overall_accuracy.update(answer, target_answer)

            row = {
                "dataset": "mmlu_pro",
                "id": context["detail_id"],
                "subject": context["subject"],
                "question": context["question"],
                "mode": "COGENGraphAblation",
                "size": args.agent_nums,
                "is_correct": is_correct,
                "target_answer": target_answer,
                "llm_name": args.llm_name,
                "decision_method": args.decision_method,
                "num_rounds": args.num_rounds,
                "model_path": args.model_path,
                "checkpoint_name": args.resolved_checkpoint_name,
                "cost": execution_result["cost"],
                "prompt_tokens": execution_result["prompt_tokens"],
                "completion_tokens": execution_result["completion_tokens"],
                "total_tokens": execution_result["total_tokens"],
                "latency": execution_result["latency"],
                "execution_error": execution_result["error"],
                "predicted_answer": answer,
                "node_count": graph.number_of_nodes(),
                "edge_count": graph.number_of_edges(),
                "generated_mode": graph.graph.get('mode', 'Generated'),
                "generated_budget": graph_budget_label(graph),
                **generated_communication_metadata(graph, args),
                **graph_ablation_row_metadata(graph, context["base_graph"], args),
                "generated_roles": "|".join(graph.graph.get('roles', [])),
                "graph_signature": graph_signature(graph),
                **context["budget_policy_metadata"],
                **context["graph_rerank_metadata"],
            }
            write_to_csv([row], filename=args.detail_file)
            summary_rows.append(row)
            save_trace_json(
                args=args,
                detail_id=context["detail_id"],
                record=record,
                question=context["question"],
                generated_graph=graph,
                trace_events=context["trace_events"],
                execution_result=execution_result,
                predicted_answer=answer,
                is_correct=is_correct,
                target_answer=target_answer,
            )

        if dry_run:
            print(f"Ablation dry-run batch rows: {len(row_contexts)} | time: {time.time() - start_ts:.3f}s")
        else:
            acc_parts = []
            for variant in variants:
                tracker = accuracy_by_variant[variant]
                acc_parts.append(f"{variant}={tracker.get() * 100:.1f}%")
            print(f"Ablation batch time: {time.time() - start_ts:.3f}s | " + " | ".join(acc_parts))

    summary = summarize_graph_ablation_rows(summary_rows, args)
    write_json_file(args.graph_ablation_summary_file, summary)
    print(f"Graph ablation summary saved to: {args.graph_ablation_summary_file}")
    return overall_accuracy.get()


async def evaluate(
        model,
        dataset,
        sentence_model,
        role_constraints_dict,
        args,
        reference_model=None,
) -> float:
    """Evaluate model on MMLU dataset"""
    print(f"Evaluating model on {dataset.__class__.__name__}")

    accuracy = Accuracy()
    limit_questions = args.limit_questions
    question_id_filter = getattr(args, 'question_id_filter', None)

    def eval_loader(batch_size: int) -> Iterator[List[Any]]:
        records = []
        for i_record, record in enumerate(dataset):
            if question_id_filter is None and limit_questions is not None and i_record >= limit_questions:
                break
            if question_id_filter is not None and i_record not in question_id_filter:
                continue
            records.append((i_record, record))
            if len(records) >= batch_size:
                yield records
                records = []
        if records:
            yield records

    if question_id_filter is not None:
        data_len = sum(1 for idx in question_id_filter if 0 <= idx < len(dataset))
    else:
        data_len = min(len(dataset), limit_questions) if limit_questions is not None else len(dataset)
    num_batches = int(math.ceil(data_len / args.eval_batch_size))

    for i_batch, record_batch in tqdm(enumerate(eval_loader(batch_size=args.eval_batch_size)), total=num_batches):
        print(f"{'-' * 80}")

        start_ts = time.time()
        answer_jobs = []
        questions = []
        generated_graphs = []
        budget_policy_metadata_batch = []
        graph_rerank_metadata_batch = []
        trace_events_batch = []

        detail_ids = []
        records_only = []

        for i, (detail_id, record) in enumerate(record_batch):
            detail_id = int(detail_id)
            detail_ids.append(detail_id)
            records_only.append(record)
            input_dict = dataset.record_to_input(record)
            task_text = input_dict['task']
            questions.append(task_text)

            question_id = int(detail_id) + 1

            task_embedding = torch.tensor(
                sentence_model.encode(task_text),
                device=model.args.device
            ).float()

            graph_rerank_enabled = should_graph_rerank(args)
            budget_filter_enabled = (
                args.budget_filter_mode != 'off'
                and getattr(args, 'budget_policy_payload', None) is not None
            )
            if graph_rerank_enabled:
                num_graph_samples = max(1, int(args.graph_rerank_num_samples))
            elif budget_filter_enabled:
                num_graph_samples = max(1, int(args.budget_filter_num_samples))
            else:
                num_graph_samples = 1

            generated_candidates = generate_graph(
                model,
                task_embedding,
                role_constraints_dict,
                question_id=question_id,
                num_samples=num_graph_samples,
            )
            if graph_rerank_enabled:
                selected_graph, graph_rerank_metadata, _ = select_reranked_graph(
                    model,
                    reference_model,
                    generated_candidates,
                    task_embedding,
                    args,
                )
                budget_policy_metadata = {
                    "budget_policy_lookup": "off",
                    "budget_policy_similarity": "",
                    "budget_policy_neighbor_ids": "",
                    "budget_policy_target": "",
                    "budget_policy_selected_bucket": "",
                    "budget_policy_candidate_buckets": "",
                    "budget_policy_candidate_costs": "",
                    "budget_policy_selection_mode": "disabled_by_graph_rerank",
                    "budget_policy_num_candidates": 0,
                }
            else:
                target_budget, lookup_metadata = resolve_budget_policy_target(
                    args=args,
                    detail_id=detail_id,
                    question_id=question_id,
                    task_text=task_text,
                    task_embedding=task_embedding,
                )
                selected_graph, selection_metadata = select_budget_filtered_graph(
                    generated_candidates,
                    target_budget,
                    args,
                )
                budget_policy_metadata = {
                    **lookup_metadata,
                    **selection_metadata,
                }
                graph_rerank_metadata = {
                    "graph_rerank_mode": "off",
                    "graph_rerank_selection": "",
                    "graph_rerank_accuracy_margin": "",
                    "graph_rerank_num_candidates": 0,
                    "graph_rerank_eligible_count": "",
                    "graph_rerank_selected_idx": "",
                    "graph_rerank_selected_bucket": "",
                    "graph_rerank_top_preference_idx": "",
                    "graph_rerank_cheapest_idx": "",
                    "graph_rerank_selected_is_top_preference": "",
                    "graph_rerank_selected_is_cheapest": "",
                    "graph_rerank_selection_reason": "",
                    "graph_rerank_selected_policy_score": "",
                    "graph_rerank_selected_reference_score": "",
                    "graph_rerank_selected_preference_score": "",
                    "graph_rerank_selected_sft_prior_score": "",
                    "graph_rerank_selected_final_score": "",
                    "graph_rerank_selected_cost": "",
                    "graph_rerank_top_preference_score": "",
                    "graph_rerank_cheapest_preference_score": "",
                    "graph_rerank_cheapest_cost": "",
                    "graph_rerank_score_gap_top_vs_selected": "",
                    "graph_rerank_score_gap_top_vs_cheapest": "",
                    "graph_rerank_cost_gap_top_vs_selected": "",
                    "graph_rerank_cost_gap_top_vs_cheapest": "",
                    "graph_rerank_candidate_buckets": "",
                    "graph_rerank_candidate_costs": "",
                    "graph_rerank_candidate_policy_scores": "",
                    "graph_rerank_candidate_reference_scores": "",
                    "graph_rerank_candidate_preference_scores": "",
                    "graph_rerank_candidate_sft_prior_scores": "",
                    "graph_rerank_candidate_final_scores": "",
                }
            selected_graph.graph.update(budget_policy_metadata)
            selected_graph.graph.update(graph_rerank_metadata)
            budget_policy_metadata_batch.append(budget_policy_metadata)
            graph_rerank_metadata_batch.append(graph_rerank_metadata)

            pyg_data = convert_to_pyg_graph(selected_graph, task_text)
            for key, value in {**budget_policy_metadata, **graph_rerank_metadata}.items():
                setattr(pyg_data, key, value)
            save_generated_pyg_graph(
                pyg_data,
                selected_graph,
                args,
                detail_id=detail_id,
                task_text=task_text,
            )

            tg = TestGraph(
                domain=args.domain,
                llm_name=args.llm_name,
                decision_method=args.decision_method,
                pyg_data=pyg_data,
                temporal_mode=args.temporal_mode,
                final_history_mode=args.final_history_mode,
                include_self_memory=args.include_self_memory,
                structured_agent_output=False,
                anti_cascade_reconcile=args.anti_cascade_reconcile,
                belief_revision_guard=args.belief_revision_guard,
                analyze_full_constraint=args.analyze_full_constraint,
                analyze_brevity_words=550,
            )
            trace_events = tg.enable_trace() if args.trace_output_dir else None
            trace_events_batch.append(trace_events)
            if args.graph_rerank_dry_run:
                answer_jobs.append(None)
            elif args.execution_mode == 'legacy':
                answer_jobs.append(lambda tg=tg, input_dict=input_dict: tg.arun(input_dict, args.num_rounds))
            else:
                answer_jobs.append(
                    lambda tg=tg, input_dict=input_dict: run_test_graph_with_metrics(tg, input_dict, args.num_rounds)
                )
            generated_graphs.append(selected_graph)

        if args.graph_rerank_dry_run:
            raw_execution_results = []
        elif args.eval_concurrency is not None and args.eval_concurrency > 0:
            raw_execution_results = []
            for start in range(0, len(answer_jobs), args.eval_concurrency):
                raw_execution_results.extend(
                    await asyncio.gather(
                        *(job() for job in answer_jobs[start:start + args.eval_concurrency])
                    )
                )
        else:
            raw_execution_results = await asyncio.gather(*(job() for job in answer_jobs))
        if args.graph_rerank_dry_run:
            execution_results = [
                {
                    "raw_result": None,
                    "error": "graph_rerank_dry_run",
                    "latency": 0.0,
                    "cost": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
                for _ in answer_jobs
            ]
        elif args.execution_mode == 'legacy':
            execution_results = [
                {
                    "raw_result": raw_result,
                    "error": None,
                    "latency": 0.0,
                    "cost": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
                for raw_result in raw_execution_results
            ]
        else:
            execution_results = raw_execution_results
        is_corrects = []
        predicted_answers = []

        for execution_result, record in zip(execution_results, records_only):
            raw_answer = execution_result["raw_result"]
            answer = dataset.postprocess_answer(raw_answer) if raw_answer is not None else "__execution_failed__"
            correct_answer = dataset.record_to_target_answer(record)
            is_correct = False if args.graph_rerank_dry_run else accuracy.update(answer, correct_answer)
            predicted_answers.append(answer)

            if not args.graph_rerank_dry_run:
                print(f"Accuracy: {accuracy.print()} | "
                      f"Cost: ${Cost.instance().value:.4f} | "
                      f"Tokens: P({int(PromptTokens.instance().value)}), C({int(CompletionTokens.instance().value)})")

            is_corrects.append(is_correct)

        for i in range(len(record_batch)):
            batch_data = [{
                "dataset": "mmlu_pro",
                "id": detail_ids[i],
                "question": questions[i],
                "mode": "COGEN",
                "size": args.agent_nums,
                "is_correct": is_corrects[i],
                "target_answer": dataset.record_to_target_answer(records_only[i]),
                "llm_name": args.llm_name,
                "decision_method": args.decision_method,
                "num_rounds": args.num_rounds,
                "model_path": args.model_path,
                "checkpoint_name": args.resolved_checkpoint_name,
                "cost": execution_results[i]["cost"],
                "prompt_tokens": execution_results[i]["prompt_tokens"],
                "completion_tokens": execution_results[i]["completion_tokens"],
                "total_tokens": execution_results[i]["total_tokens"],
                "latency": execution_results[i]["latency"],
                "execution_error": execution_results[i]["error"],
                "predicted_answer": predicted_answers[i],
                "node_count": generated_graphs[i].number_of_nodes(),
                "edge_count": generated_graphs[i].number_of_edges(),
                "generated_mode": generated_graphs[i].graph.get('mode', 'Generated'),
                "generated_budget": graph_budget_label(generated_graphs[i]),
                **generated_communication_metadata(generated_graphs[i], args),
                "generated_roles": "|".join(generated_graphs[i].graph.get('roles', [])),
                "graph_signature": graph_signature(generated_graphs[i]),
                **budget_policy_metadata_batch[i],
                **graph_rerank_metadata_batch[i],
            }]
            write_to_csv(batch_data, filename=args.detail_file)
            save_trace_json(
                args=args,
                detail_id=detail_ids[i],
                record=records_only[i],
                question=questions[i],
                generated_graph=generated_graphs[i],
                trace_events=trace_events_batch[i],
                execution_result=execution_results[i],
                predicted_answer=predicted_answers[i],
                is_correct=is_corrects[i],
                target_answer=dataset.record_to_target_answer(records_only[i]),
            )

        print(f"Batch time: {time.time() - start_ts:.3f}s")

    accuracy.print()
    print("Evaluation complete!")
    return accuracy.get()


def write_to_csv(
        data: List[Dict],
        filename: str = "COGEN_results.csv",
        fieldnames: List[str] = [
            "dataset", "id", "subject", "question", "mode", "size", "is_correct",
            "target_answer", "llm_name", "decision_method", "num_rounds",
            "model_path", "checkpoint_name",
            "cost", "prompt_tokens", "completion_tokens", "total_tokens",
            "latency", "execution_error", "predicted_answer", "node_count", "edge_count",
            "generated_mode", "generated_budget", "generated_communication_cost",
            "generated_communication_bucket",
            "ablation_variant", "ablation_role_source", "ablation_edge_source",
            "ablation_topology", "ablation_planner_mode", "ablation_planner_granularity",
            "ablation_planner_role_source_name", "ablation_base_node_count",
            "ablation_base_edge_count", "ablation_base_generated_mode",
            "ablation_base_communication_cost", "ablation_base_roles",
            "ablation_base_graph_signature",
            "budget_policy_target", "budget_policy_selected_bucket",
            "budget_policy_candidate_buckets", "budget_policy_candidate_costs",
            "budget_policy_selection_mode", "budget_policy_num_candidates",
            "budget_policy_lookup", "budget_policy_similarity",
            "budget_policy_neighbor_ids",
            "graph_rerank_mode", "graph_rerank_num_candidates",
            "graph_rerank_selection", "graph_rerank_accuracy_margin",
            "graph_rerank_eligible_count",
            "graph_rerank_selected_idx", "graph_rerank_selected_bucket",
            "graph_rerank_top_preference_idx", "graph_rerank_cheapest_idx",
            "graph_rerank_selected_is_top_preference", "graph_rerank_selected_is_cheapest",
            "graph_rerank_selection_reason",
            "graph_rerank_selected_policy_score", "graph_rerank_selected_reference_score",
            "graph_rerank_selected_preference_score", "graph_rerank_selected_sft_prior_score",
            "graph_rerank_selected_final_score",
            "graph_rerank_selected_cost", "graph_rerank_top_preference_score",
            "graph_rerank_cheapest_preference_score", "graph_rerank_cheapest_cost",
            "graph_rerank_score_gap_top_vs_selected", "graph_rerank_score_gap_top_vs_cheapest",
            "graph_rerank_cost_gap_top_vs_selected", "graph_rerank_cost_gap_top_vs_cheapest",
            "graph_rerank_candidate_buckets",
            "graph_rerank_candidate_costs", "graph_rerank_candidate_policy_scores",
            "graph_rerank_candidate_reference_scores", "graph_rerank_candidate_preference_scores",
            "graph_rerank_candidate_sft_prior_scores", "graph_rerank_candidate_final_scores",
            "generated_roles", "graph_signature"
        ]
):
    """Write result data to CSV file"""
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    file_exists = os.path.isfile(filename)

    with open(filename, mode='a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerows(data)


async def main(ef=True):
    args = parse_args()
    args.question_id_filter = parse_question_id_filter(args)
    args.communication_cost_threshold_payload = load_optional_communication_thresholds(args)
    if (
        args.communication_cost_threshold_payload is not None
        and isinstance(args.communication_cost_threshold_payload.get('communication_cost_config'), dict)
    ):
        args.communication_cost_config = dict(
            args.communication_cost_threshold_payload['communication_cost_config']
        )
    else:
        args.communication_cost_config = build_communication_cost_config(args)
    args.sft_template_prior = load_sft_template_prior(args)

    Cost.instance().reset()
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()

    if args.llm_temperature is not None:
        from mas_framework.llm.llm import LLM
        LLM.DEFAULT_TEMPERATURE = args.llm_temperature

    if getattr(args, 'disable_thinking', False) or getattr(args, 'max_completion_tokens', None):
        from mas_framework.llm import gpt_chat
        gpt_chat.configure_generation(
            disable_thinking=True if args.disable_thinking else None,
            max_completion_tokens=args.max_completion_tokens,
        )
        print(f"[generation override] disable_thinking={args.disable_thinking} "
              f"max_completion_tokens={args.max_completion_tokens}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    print("Loading MMLU dataset...")
    dataset_test = MMLUProDataset('val')

    embedding_source = resolve_embedding_model_source(args.embedding_model)
    print(
        f"Loading Sentence Transformer model: {args.embedding_model} "
        f"({args.embedding_backend}, source={embedding_source})"
    )
    if args.embedding_backend == 'cached':
        sentence_model = get_sentence_transformer(embedding_source)
    else:
        sentence_model = SentenceTransformer(embedding_source)
    args.budget_policy_payload = load_budget_policy(args, sentence_model)

    from experiment.mmlu.mmlu_prompt_set import ROLE_DESCRIPTION
    role_constraints_dict = {role: desc for role, desc in ROLE_DESCRIPTION.items()}

    print(f"Loading pretrained model: {args.model_path}")
    args.resolved_checkpoint_name = resolve_checkpoint_name(
        args.model_path,
        checkpoint_name=args.checkpoint_name,
        prefer_ef=ef,
    )
    args.model_name = os.path.splitext(os.path.basename(args.resolved_checkpoint_name))[0]
    print('model_name', args.model_name)
    print(f"checkpoint_name {args.resolved_checkpoint_name}")
    args.detail_file = build_detail_file_path(args)
    print(f"Detailed CSV will be saved to: {args.detail_file}")
    graph_ablation_variants = parse_graph_ablation_variants(args.graph_ablation_variants)
    prepare_graph_ablation_context(args, graph_ablation_variants)
    if graph_ablation_variants:
        print(f"Graph ablation variants: {', '.join(graph_ablation_variants)}")
        print(f"Graph ablation summary will be saved to: {args.graph_ablation_summary_file}")
        print(f"Graph ablation PyG graphs will be saved to: {args.save_generated_graphs_dir}")
    model = load_model(args.model_path, ef=ef, checkpoint_name=args.resolved_checkpoint_name)
    reference_model = load_reference_model_for_rerank(args)

    if graph_ablation_variants:
        score = await evaluate_graph_ablation(
            model=model,
            dataset=dataset_test,
            sentence_model=sentence_model,
            role_constraints_dict=role_constraints_dict,
            args=args,
            reference_model=reference_model,
        )
    else:
        score = await evaluate(
            model=model,
            dataset=dataset_test,
            sentence_model=sentence_model,
            role_constraints_dict=role_constraints_dict,
            args=args,
            reference_model=reference_model,
        )

    final_cost = Cost.instance().value
    final_prompt_tokens = PromptTokens.instance().value
    final_completion_tokens = CompletionTokens.instance().value
    total_tasks = min(len(dataset_test), args.limit_questions) if args.limit_questions is not None else len(dataset_test)

    print("\n" + "=" * 50 + "\nEvaluation Summary")
    print(f"Model path: {args.model_path}")
    print(f"Total tasks: {total_tasks}\nFinal accuracy (Pass@1): {score:.2f}%")
    print("-" * 50)
    print(f"Total cost: ${final_cost:.6f}")
    print(f"Total Prompt Tokens: {int(final_prompt_tokens)}")
    print(f"Total Completion Tokens: {int(final_completion_tokens)}")
    print("-" * 50)
    print(f"Detailed CSV results saved to: {args.detail_file}")

    logged_cli_args = {
        key: value
        for key, value in vars(args).items()
        if key not in {
            "budget_policy_payload",
            "sft_template_prior",
            "graph_ablation_plan_cache",
            "graph_ablation_materialized_cache_keys",
            "graph_ablation_planner_args",
        }
    }

    log_record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "dataset": "mmlu_pro",
        "model_path": os.path.join(args.model_path, args.resolved_checkpoint_name),
        "llm_name": args.llm_name,
        "total_tasks": total_tasks,
        "pass_at_1": score,
        "cost": final_cost,
        "prompt_tokens": final_prompt_tokens,
        "completion_tokens": final_completion_tokens,
        "detail_file": args.detail_file,
        "cli_args": logged_cli_args,
    }

    try:
        os.makedirs(os.path.dirname(args.summary_log_file), exist_ok=True)
        with open(args.summary_log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_record) + '\n')
        print(f"Summary log appended to: {args.summary_log_file}")
    except Exception as e:
        print(f"Failed to write summary log file: {e}")
    print("=" * 50)


if __name__ == "__main__":
    asyncio.run(main(True))
