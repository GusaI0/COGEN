import os
import json
import torch
import numpy as np
import argparse
import random
import networkx as nx
from tqdm import tqdm
import asyncio
import math
import copy
import sys
import time
import shutil
from collections import Counter, defaultdict
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from experiment.args import Args
from experiment.model import COGEN
from experiment.train_COGEN import train
from experiment.utils import (
    Accuracy,
    convert_to_pyg_graph,
    generate_graph,
    get_kwargs,
    load_model,
    merge_graph_metadata,
    run_test_graph_with_metrics,
    save_graph_with_features,
    test_graph_runtime_kwargs,
)
from mas_framework.llm.embedding_loader import get_sentence_transformer
from experiment import process_dataset as gdata
from experiment.path_utils import (
    EXPERIMENT_DIR,
    build_model_output_dir,
    build_task_split_file,
    get_run_paths,
    resolve_latest_timestamp_subdir,
)
from experiment.role_prior import sample_random_roles
from experiment.mmlu.role_scoring import compute_role_diversity_score
from experiment.role_aware_adapters import get_role_aware_adapter, AnswerEvaluation

import mas_framework.agents  # noqa: F401
import mas_framework.prompt  # noqa: F401
from mas_framework.graph.graph import Graph, TestGraph


class ListDataset(torch.utils.data.Dataset):
    """Wraps a plain list of records as a torch Dataset for use with Subset."""

    def __init__(self, records):
        self.records = list(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def parse_cli_args():
    parser = argparse.ArgumentParser(description="Full pipeline: pretrain, data generation, finetune")
    parser.add_argument('--pretrain', action='store_true', help="Run pretraining from scratch")
    parser.add_argument('--load_from_dir', type=str, default=None, help="Directory to load pretrained model")
    parser.add_argument('--stage3_init', type=str, default='random', choices=['pretrained', 'random'],
                        help="Initialize Stage 3 from pretrained best_model.pth or from fresh random weights.")
    parser.add_argument('--sft_mode', type=str, default='weighted', choices=['baseline', 'weighted'],
                        help="Choose baseline finetuning or weighted SFT finetuning.")

    parser.add_argument('--pretrain_epochs', type=int, default=100, help="Number of pretraining epochs")
    parser.add_argument('--pretrain_lr', type=float, default=1e-4, help="Learning rate for pretraining")

    parser.add_argument('--pruning_ratio', type=float, default=0.25, help="Pruning ratio for data generation")
    parser.add_argument('--stage2a_num_samples', type=int, default=4,
                        help="Number of model-generated graph samples per task in Stage 2a")
    parser.add_argument('--stage2a_prune_ratios', type=str, default="0.0,0.15,0.3",
                        help="Comma-separated prune ratios used for each Stage 2a candidate")
    parser.add_argument('--stage2_success_top_k', type=int, default=2,
                        help="Number of successful candidates kept per task for SFT")
    parser.add_argument('--stage2a_success_quota', type=int, default=None,
                        help="Optional Stage 2a per-task success quota. Defaults to stage2_success_top_k.")
    parser.add_argument('--stage2b_success_quota', type=int, default=None,
                        help="Optional Stage 2b per-task success quota. Defaults to stage2_success_top_k.")
    parser.add_argument('--stage2b_keep_all_success', action='store_true',
                        help="Keep all successful Stage 2b simple candidates.")
    parser.add_argument('--stage2b_first_role_sample_only', action='store_true',
                        help="For Stage 2b simple candidates, retain only candidates with role_sample_idx=0 before final SFT selection.")
    parser.add_argument('--stage2_selection_strategy', type=str, default='topk',
                        choices=['topk', 'bucketed', 'coverage'],
                        help="Selection strategy among successful candidates.")
    parser.add_argument('--stage2b_role_samples_per_config', type=int, default=1,
                        help="How many random role assignments to try per simple (mode, num) config in Stage 2b.")
    parser.add_argument('--use_role_score', action='store_true',
                        help="Enable functional-diversity role bonus in weighted SFT candidate scoring.")
    parser.add_argument('--role_score_weight', type=float, default=1.0,
                        help="Weight for the functional-diversity role bonus when --use_role_score is enabled.")
    parser.add_argument('--candidate_cost_scale', type=float, default=1.0,
                        help="Scale factor applied to the structural/token cost term in candidate_quality.")
    parser.add_argument('--sft_weight_temperature', type=float, default=1.0,
                        help="Temperature used when converting candidate_quality to sft_weight via softmax.")
    parser.add_argument('--reuse_preference_pool_dir', type=str, default=None,
                        help="Reuse an existing preference pool to rebuild weighted SFT data without rerunning Stage 2 execution.")
    parser.add_argument('--reuse_preference_pool_mode', type=str, default='weighted',
                        choices=['weighted', 'baseline_style', 'reliability'],
                        help="How to rebuild data from an existing preference pool.")
    parser.add_argument('--reliability_cost_weight', type=float, default=0.05,
                        help="Small cost tie-break weight used by reliability-mode SFT selection.")
    parser.add_argument('--replay_sampling_strategy', type=str, default='random',
                        choices=['random', 'coverage'],
                        help="How Stage 2c replay samples cold-start successes.")
    parser.add_argument('--reuse_finetune_data_dir', type=str, default=None,
                        help="Reuse an existing finetune-data directory directly and skip Stage 2a/2b/2c entirely.")
    parser.add_argument('--role_embedding_cache_path', type=str, default=None,
                        help="Explicit role embedding cache path used by the graph dataset and COGEN.")
    parser.add_argument('--role_mapping_source', type=str, default='prompt',
                        choices=['prompt', 'embedding_cache'],
                        help="Source used to build role_to_id/id_to_role for graph data.")
    parser.add_argument('--limit_generation_samples', type=int, default=999, help="Max samples for pruned data")
    parser.add_argument('--replay_ratio', type=float, default=0.3, help="Replay ratio from cold-start data")
    parser.add_argument('--use_replay_in_weighted', action='store_true',
                        help="Enable Stage 2c replay copying even when running weighted SFT.")

    parser.add_argument('--finetune_epochs', type=int, default=100, help="Number of finetuning epochs")
    parser.add_argument('--finetune_lr', type=float, default=5e-5, help="Learning rate for finetuning")
    parser.add_argument('--finetune_val_frac', type=float, default=0.1,
                        help="Fraction of finetune graphs/tasks used for validation when validation is enabled.")
    parser.add_argument('--finetune_val_mode', type=str, default='train_as_val',
                        choices=['graph_random', 'task_grouped', 'train_as_val'],
                        help="Finetune validation split mode. 'train_as_val' matches the legacy behavior.")
    parser.add_argument('--normalize_graph_loss_by_size', action='store_true',
                        help="Normalize graph-level SFT loss by (num_nodes + num_edges) before applying sample weights.")
    parser.add_argument('--disable_sft_weight', action='store_true',
                        help="Ignore per-graph sft_weight during Stage 3 training and train all retained graphs equally.")
    parser.add_argument('--sft_prior_alignment', action=argparse.BooleanOptionalAction, default=True,
                        help="Use per-task soft-target SFT: normalize retained graph weights within each task and optimize -sum_g p*(g|task) log p_theta(g|task).")
    parser.add_argument('--sft_prior_weight_power', type=float, default=2.0,
                        help="Power transform applied to exported graph sft_weight when --sft_prior_alignment is enabled.")
    parser.add_argument('--sft_prior_weight_clip_min', type=float, default=None,
                        help="Optional lower clip for transformed SFT prior weights.")
    parser.add_argument('--sft_prior_weight_clip_max', type=float, default=None,
                        help="Optional upper clip for transformed SFT prior weights.")
    parser.add_argument('--log_gradient_stats', action='store_true',
                        help="Log epoch-level gradient norm diagnostics during Stage 3 training.")
    parser.add_argument('--graph_loss_type', type=str, default='legacy_bce',
                        choices=['legacy_bce', 'paper_nll'],
                        help="Graph generator training loss.")
    parser.add_argument('--graph_loss_alpha', type=float, default=0.2,
                        help="Weight for node loss in L_total = alpha * L_node + (1-alpha) * L_edge.")
    parser.add_argument('--skip_finetune', action='store_true',
                        help="Stop after preparing finetune data and skip Stage 3 training.")
    parser.add_argument('--role_weight_profile', type=str, default=None,
                        help="Optional path to a role-weight profile JSON (from dryrun_role_weight.py --dump_profile).")
    parser.add_argument('--role_weight_node_variant', type=str, default='blend',
                        choices=['data', 'fixed', 'coop_hard', 'blend'],
                        help="Node-weighting scalar: 'data'/'fixed' = single-node usefulness; 'coop_hard' = outgoing.")
    parser.add_argument('--role_weight_coop_lambda', type=float, default=0.5,
                        help="Blend mix for variant 'blend': z=(1-lambda)*competence + lambda*hard-rescue.")
    parser.add_argument('--role_weight_beta_node', type=float, default=0.4,
                        help="Node-role weighting strength. 0.0 (default) disables node reweighting.")
    parser.add_argument('--role_weight_beta_edge', type=float, default=0.0,
                        help="Edge dst-role (incoming cooperation) weighting strength. 0.0 (default) disables it.")
    parser.add_argument('--role_weight_upweight_only', action=argparse.BooleanOptionalAction, default=True,
                        help="Only boost high-value roles (w=1+beta*max(0,z)); never suppress.")
    parser.add_argument('--role_weight_norm', type=str, default='none',
                        choices=['per_graph', 'none'],
                        help="Within-graph weight normalization: 'per_graph' (mean-1) or 'none' (raw multiplier).")
    parser.add_argument('--edge_util_loss_weight', type=float, default=2.0,
                        help="Edge-utility loss reweighting (beta_edge): weights each ground-truth edge's NLL "
                             "by w=1+beta*((1-strength[dst])*strength[src]-0.5).")
    parser.add_argument('--edge_util_strength_path', type=str, default=None,
                        help="Path to a {role: standalone-strength} JSON used by --edge_util_loss_weight / "
                             "--edge_budget_lambda.")
    parser.add_argument('--edge_budget_lambda', type=float, default=0.0,
                        help="Budgeted edge-utility penalty weight (0 disables).")
    parser.add_argument('--edge_budget_util_weight', type=float, default=1.0,
                        help="Utility offset (mu) in the edge budget penalty.")

    parser.add_argument('--llm_name', type=str, default="Qwen3-8B-Mindie", help="LLM model name")
    parser.add_argument('--domain', type=str, default="mmlu",
                        help="Task domain: mmlu, mmlu_pro, gsm8k, math, aqua, humaneval")
    parser.add_argument('--decision_method', type=str, default=None, help="Decision method for final node")
    parser.add_argument('--agent_names', nargs='+', type=str, default=None, help="Names of agents")
    parser.add_argument('--num_rounds', type=int, default=3, help="Number of inference rounds")
    parser.add_argument('--temporal_mode', type=str, default='spatial',
                        choices=['none', 'self', 'spatial', 'full'],
                        help="Temporal memory mode for TestGraph rounds")
    parser.add_argument('--final_history_mode', type=str, default='full',
                        choices=['none', 'full'],
                        help="How much dialogue history to pass to the final decision node")
    parser.add_argument('--include_self_memory', action=argparse.BooleanOptionalAction, default=True,
                        help="When temporal memory is enabled, include each agent's own previous-round output")
    parser.add_argument('--run_tag', type=str, default=None,
                        help="Optional override for the auto-generated run tag")
    parser.add_argument('--cold_start_timestamp', type=str, default=None,
                        help="Timestamp subdirectory for cold-start data; defaults to latest available")
    parser.add_argument('--finetune_data_timestamp', type=str, default=None,
                        help="Timestamp subdirectory for newly generated finetune data")
    parser.add_argument('--output_timestamp', type=str, default=None,
                        help="Optional override for the model output timestamp token")
    parser.add_argument('--task_split_file', type=str, default=None,
                        help="Optional task split JSON to force reuse of an existing split")

    parser.add_argument('--batch_size', type=int, default=8, help="Batch size for training and generation")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    parser.add_argument('--model_output_dir', type=str, default='output/efficiency_finetuned_model',
                        help="Output directory for all model artifacts")
    return parser.parse_args()


def parse_ratio_list(raw_value):
    ratios = []
    for token in str(raw_value).split(','):
        token = token.strip()
        if not token:
            continue
        ratios.append(float(token))
    if not ratios:
        raise ValueError("At least one prune ratio must be provided.")
    return ratios


def setup_environment(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def apply_adapter_defaults(args, adapter):
    if args.agent_names is None:
        args.agent_names = list(adapter.default_agent_names)
    if args.decision_method is None:
        args.decision_method = adapter.default_decision_method
    if args.num_rounds is None:
        args.num_rounds = adapter.default_num_rounds
    args.domain = adapter.domain


def generate_timestamp_token():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def compute_candidate_quality(
    graph,
    execution_metrics,
    use_role_score=False,
    role_score_weight=1.0,
    candidate_cost_scale=1.0,
):
    if hasattr(graph, 'number_of_edges'):
        num_edges = float(graph.number_of_edges())
    else:
        num_edges = float(getattr(graph, 'num_edges', 0) or 0)

    if hasattr(graph, 'number_of_nodes'):
        num_nodes = float(graph.number_of_nodes())
    else:
        num_nodes = float(getattr(graph, 'num_nodes', 0) or 0)

    total_tokens = float(execution_metrics.get('total_tokens', 0.0) or 0.0)
    quality = -float(candidate_cost_scale) * (
        1.0 * num_edges
        + 0.5 * num_nodes
        + 1e-4 * total_tokens
    )
    if use_role_score:
        quality += float(role_score_weight) * compute_role_diversity_score(graph)
    return quality


def assign_sft_weights(success_records, temperature=1.0):
    if not success_records:
        return
    temperature = max(float(temperature), 1e-6)
    scores = torch.tensor(
        [record['candidate_quality'] for record in success_records],
        dtype=torch.float32,
    )
    weights = torch.softmax(scores / temperature, dim=0).tolist()
    for rank, (record, weight) in enumerate(zip(success_records, weights), start=1):
        record['rank_within_task'] = rank
        record['sft_weight'] = float(weight)


def assign_uniform_sft_weights(success_records):
    for rank, record in enumerate(success_records, start=1):
        record['rank_within_task'] = rank
        record['sft_weight'] = 1.0


def candidate_sort_key(record):
    metadata = record.get('metadata', {})
    total_tokens = float(metadata.get('total_tokens', 0.0) or 0.0)
    latency = float(metadata.get('latency', 0.0) or 0.0)
    graph = record.get('pyg')
    num_nodes = float(getattr(graph, 'num_nodes', 0) or 0)
    edge_index = getattr(graph, 'edge_index', None)
    num_edges = float(edge_index.shape[1] if edge_index is not None else 0.0)
    return (
        -float(record['candidate_quality']),
        total_tokens,
        latency,
        num_edges,
        num_nodes,
    )


def _get_record_num_nodes(record):
    metadata = record.get('metadata', {})
    if 'agent_nums' in metadata:
        try:
            return int(metadata['agent_nums'])
        except (TypeError, ValueError):
            pass
    graph = record.get('pyg')
    if graph is None:
        return 0
    try:
        return int(getattr(graph, 'num_nodes', 0) or 0)
    except (TypeError, ValueError):
        return 0


def _size_bucket(record):
    num_nodes = _get_record_num_nodes(record)
    if num_nodes <= 3:
        return 'small'
    if num_nodes == 4:
        return 'medium'
    return 'large'


def _record_metadata(record):
    return record.get('metadata', {}) or {}


def _record_mode(record):
    return str(_record_metadata(record).get('mode', 'unknown'))


def _record_prune_ratio(record):
    metadata = _record_metadata(record)
    return str(metadata.get('prune_ratio', 'unknown'))


def _record_source_stage(record):
    return str(_record_metadata(record).get('source_stage', 'unknown'))


def _add_best_from_groups(selected, selected_ids, success_records, group_key, group_order=None, max_items=None):
    groups = defaultdict(list)
    for record in success_records:
        groups[group_key(record)].append(record)

    if group_order is None:
        group_order = sorted(groups.keys(), key=lambda item: str(item))

    added = 0
    for key in group_order:
        if max_items is not None and len(selected) >= max_items:
            break
        if key not in groups:
            continue
        for record in groups[key]:
            record_id = id(record)
            if record_id in selected_ids:
                continue
            selected.append(record)
            selected_ids.add(record_id)
            added += 1
            break
    return added


def _select_bucketed_success_records(success_records, top_k):
    selected = []
    selected_ids = set()
    buckets = defaultdict(list)
    for record in success_records:
        buckets[_size_bucket(record)].append(record)

    for bucket_name in ('small', 'medium', 'large'):
        if len(selected) >= top_k:
            break
        if buckets[bucket_name]:
            record = buckets[bucket_name][0]
            selected.append(record)
            selected_ids.add(id(record))

    for record in success_records:
        if len(selected) >= top_k:
            break
        if id(record) in selected_ids:
            continue
        selected.append(record)
        selected_ids.add(id(record))

    selected.sort(key=candidate_sort_key)
    return selected


def _select_coverage_success_records(success_records, top_k, source_stage=None):
    selected = []
    selected_ids = set()
    inferred_stage = source_stage or _record_source_stage(success_records[0])

    if inferred_stage == 'finetune_simple':
        _add_best_from_groups(
            selected,
            selected_ids,
            success_records,
            group_key=_record_mode,
            group_order=('Chain', 'Star', 'Layered'),
            max_items=top_k,
        )
        _add_best_from_groups(
            selected,
            selected_ids,
            success_records,
            group_key=_size_bucket,
            group_order=('small', 'medium', 'large'),
            max_items=top_k,
        )
    else:
        _add_best_from_groups(
            selected,
            selected_ids,
            success_records,
            group_key=_size_bucket,
            group_order=('small', 'medium', 'large'),
            max_items=top_k,
        )
        prune_order = sorted(
            {_record_prune_ratio(record) for record in success_records},
            key=lambda value: (value == 'unknown', value),
        )
        _add_best_from_groups(
            selected,
            selected_ids,
            success_records,
            group_key=_record_prune_ratio,
            group_order=prune_order,
            max_items=top_k,
        )

    for record in success_records:
        if len(selected) >= top_k:
            break
        record_id = id(record)
        if record_id in selected_ids:
            continue
        selected.append(record)
        selected_ids.add(record_id)

    selected.sort(key=candidate_sort_key)
    return selected


def select_success_records(
    candidate_records,
    top_k,
    temperature=1.0,
    selection_strategy='topk',
    source_stage=None,
    keep_all_success=False,
    uniform_weights=False,
):
    success_records = [record for record in candidate_records if record['is_correct']]
    success_records.sort(key=candidate_sort_key)
    if not success_records:
        return []

    if keep_all_success:
        selected = success_records
    else:
        top_k = min(max(int(top_k), 0), len(success_records))
        if top_k == 0:
            return []

        if selection_strategy == 'bucketed':
            selected = _select_bucketed_success_records(success_records, top_k)
        elif selection_strategy == 'coverage':
            selected = _select_coverage_success_records(success_records, top_k, source_stage=source_stage)
        else:
            selected = success_records[:top_k]

    if uniform_weights:
        assign_uniform_sft_weights(selected)
    else:
        assign_sft_weights(selected, temperature=temperature)
    return selected


def filter_stage2b_first_role_sample(candidate_records, source_stage, first_role_sample_only=False):
    if not first_role_sample_only or source_stage != 'finetune_simple':
        return candidate_records

    filtered = []
    for record in candidate_records:
        metadata = _record_metadata(record)
        role_sample_idx = metadata.get('role_sample_idx', 0)
        try:
            role_sample_idx = int(role_sample_idx)
        except (TypeError, ValueError):
            role_sample_idx = 0
        if role_sample_idx == 0:
            filtered.append(record)
    return filtered


def resolve_runtime_paths(args):
    path_config = get_run_paths(
        domain=args.domain,
        llm_name=args.llm_name,
        num_rounds=args.num_rounds,
        decision_method=args.decision_method,
        agent_names=args.agent_names,
        run_tag=args.run_tag,
    )
    args.run_tag = path_config["run_tag"]
    cold_start_root = path_config["cold_start_dir"]
    preference_cold_start_root = path_config["preference_cold_start_dir"]
    latest_cold_start_timestamp = resolve_latest_timestamp_subdir(cold_start_root)
    args.cold_start_timestamp = args.cold_start_timestamp or latest_cold_start_timestamp

    if args.cold_start_timestamp:
        args.cold_start_dir = os.path.join(cold_start_root, args.cold_start_timestamp)
        args.preference_cold_start_dir = os.path.join(preference_cold_start_root, args.cold_start_timestamp)
    else:
        args.cold_start_dir = cold_start_root
        args.preference_cold_start_dir = preference_cold_start_root

    if args.task_split_file:
        args.task_split_file = os.path.abspath(args.task_split_file)
    elif args.cold_start_timestamp:
        args.task_split_file = build_task_split_file(path_config["task_split_file"], args.cold_start_timestamp)
    else:
        args.task_split_file = path_config["task_split_file"]
    if args.reuse_preference_pool_dir:
        args.reuse_preference_pool_dir = os.path.abspath(args.reuse_preference_pool_dir)
    if args.reuse_finetune_data_dir:
        args.reuse_finetune_data_dir = os.path.abspath(args.reuse_finetune_data_dir)
    if args.role_embedding_cache_path:
        args.role_embedding_cache_path = os.path.abspath(args.role_embedding_cache_path)

    args.finetune_data_timestamp = args.finetune_data_timestamp or generate_timestamp_token()
    finetune_root = path_config["finetune_data_dir"]
    preference_root = path_config["preference_finetune_dir"]
    if args.sft_mode == 'weighted':
        finetune_root = f"{finetune_root}__weighted"
        preference_root = f"{preference_root}__weighted"
    args.finetune_data_dir = os.path.join(finetune_root, args.finetune_data_timestamp)
    args.preference_finetune_dir = os.path.join(
        preference_root,
        args.finetune_data_timestamp,
    )
    args.model_output_prefix = path_config["model_output_prefix"]
    if args.sft_mode == 'weighted':
        args.model_output_prefix = f"{args.model_output_prefix}__weighted"
    args.model_output_dir = os.path.abspath(
        os.path.join(EXPERIMENT_DIR, args.domain, os.path.normpath(args.model_output_dir))
    )


def write_finetune_run_configuration(args, output_dir, source_model_dir=None):
    config_payload = dict(vars(args))
    if source_model_dir is not None:
        config_payload['source_model_dir'] = source_model_dir
    config_payload['resolved_at'] = time.strftime("%Y-%m-%d %H:%M:%S")
    config_path = os.path.join(output_dir, "finetune_configuration.txt")
    with open(config_path, 'w') as f:
        json.dump(config_payload, f, indent=2)
    print(f"Saved finetune run configuration to: {config_path}")


def get_unique_simple_configs():
    configs = set()
    for agent_num in range(2, 7):
        if agent_num == 2:
            configs.add(('Chain', 2))
        elif agent_num == 3:
            configs.add(('Chain', 3))
            configs.add(('Star', 3))
        else:
            configs.add(('Chain', agent_num))
            configs.add(('Star', agent_num))
            configs.add(('Layered', agent_num))
    return sorted(configs, key=lambda item: (item[1], item[0]))


def run_pretraining(args):
    print("\n==================== Stage 1: Pretraining ====================")
    pretrain_args = Args().update_args()
    pretrain_args.dataset = args.domain
    pretrain_args.dataset_name = args.domain
    pretrain_args.data_dir = args.cold_start_dir
    pretrain_args.role_embedding_cache_path = args.role_embedding_cache_path
    pretrain_args.role_mapping_source = args.role_mapping_source
    pretrain_args.experiment_path = args.model_output_dir
    pretrain_args.pretrain = args.pretrain
    pretrain_args.epochs = args.pretrain_epochs
    pretrain_args.lr = args.pretrain_lr
    pretrain_args.batch_size = args.batch_size
    pretrain_args.seed = args.seed
    pretrain_args.model_name = 'best_model.pth'
    pretrain_args.graph_loss_type = args.graph_loss_type
    pretrain_args.graph_loss_alpha = args.graph_loss_alpha

    graph_dataset, _ = gdata.load_graph_dataset(pretrain_args)
    role_to_id = graph_dataset.role_to_id
    id_to_role = graph_dataset.id_to_role
    num_node_types = len(role_to_id) + 2

    pretrain_args.role_mapping = role_to_id
    pretrain_args.id_to_role = id_to_role
    pretrain_args.START_TOKEN_ID = len(role_to_id)
    pretrain_args.END_TOKEN_ID = len(role_to_id) + 1

    data_statistics = gdata.get_data_statistics(graph_dataset)
    data_statistics['num_node_labels'] = num_node_types
    data_statistics['num_edge_labels'] = 1

    correct_graphs = [g for g in graph_dataset if g.graph.get('is_correct')]
    incorrect_graphs = [g for g in graph_dataset if not g.graph.get('is_correct')]
    random.shuffle(correct_graphs)
    random.shuffle(incorrect_graphs)

    train_ratio = 0.9
    train_graphs = correct_graphs[:int(len(correct_graphs) * train_ratio)] + incorrect_graphs[:int(len(incorrect_graphs) * train_ratio)]
    val_graphs = correct_graphs[int(len(correct_graphs) * train_ratio):] + incorrect_graphs[int(len(incorrect_graphs) * train_ratio):]
    random.shuffle(train_graphs)
    random.shuffle(val_graphs)

    print(f"Train set: {len(train_graphs)}, Validation set: {len(val_graphs)}")
    dataset_train = gdata.GraphListDataset(train_graphs, pretrain_args)
    dataset_validate = gdata.GraphListDataset(val_graphs, pretrain_args)

    dataloader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=pretrain_args.batch_size, shuffle=True, drop_last=True,
        num_workers=pretrain_args.num_workers, collate_fn=lambda _: _
    )
    dataloader_validate = torch.utils.data.DataLoader(
        dataset_validate, batch_size=pretrain_args.batch_size, shuffle=False, drop_last=False,
        num_workers=pretrain_args.num_workers, collate_fn=lambda _: _
    )

    with open(os.path.join(pretrain_args.experiment_path, "configuration.txt"), 'w') as f:
        json.dump(pretrain_args.__dict__, f, indent=2)

    model = COGEN(pretrain_args, data_statistics).to(pretrain_args.device)
    train(pretrain_args, model, dataloader_train, dataloader_validate)

    print("==================== Stage 1 complete ====================")
    return os.path.join(pretrain_args.experiment_path), os.path.join(pretrain_args.experiment_path, 'configuration.txt')


def apply_efficiency_strategy(graphs, strategy='prune', **kwargs):
    graph_list = []
    for graph in graphs:
        if strategy == 'prune':
            pruning_ratio = kwargs.get('pruning_ratio', 0.2)
            num_edges_to_remove = int(graph.number_of_edges() * pruning_ratio)
            if num_edges_to_remove > 0:
                edges = list(graph.edges())
                random.shuffle(edges)
                edges_to_remove = edges[:num_edges_to_remove]
                graph.remove_edges_from(edges_to_remove)
                if not nx.is_weakly_connected(graph):
                    components = list(nx.weakly_connected_components(graph))
                    if components:
                        main_component = max(components, key=len)
                        for comp in components:
                            if comp != main_component:
                                graph.add_edge(random.choice(list(comp)), random.choice(list(main_component)))
        graph_list.append(graph)
    return graph_list


def build_prune_suffix(prune_ratio):
    return str(prune_ratio).replace('.', 'p')


def candidate_stem(prefix, record_idx, candidate_tag, is_correct):
    return f"{prefix}_q{record_idx}_{candidate_tag}_{is_correct}"


def stage_success_quota(args, source_stage):
    if source_stage == 'finetune_pruned':
        return args.stage2a_success_quota or args.stage2_success_top_k
    if source_stage == 'finetune_simple':
        return args.stage2b_success_quota or args.stage2_success_top_k
    return args.stage2_success_top_k


def save_selected_success_records(success_records, output_dir):
    saved = 0
    for record in success_records:
        metadata = dict(record['metadata'])
        metadata['candidate_quality'] = record['candidate_quality']
        metadata['sft_weight'] = record['sft_weight']
        metadata['rank_within_task'] = record['rank_within_task']
        success_filename = f"{record['success_stem']}.pt"
        save_graph_with_features(record['pyg'], os.path.join(output_dir, success_filename), metadata)
        saved += 1
    return saved


def load_saved_pyg_graph(graph_path):
    try:
        return torch.load(graph_path, weights_only=False)
    except TypeError:
        return torch.load(graph_path)


def compute_candidate_quality_from_saved_graph(graph, args):
    execution_metrics = {
        "total_tokens": getattr(graph, 'total_tokens', 0.0),
    }
    return compute_candidate_quality(
        graph,
        execution_metrics,
        use_role_score=args.use_role_score,
        role_score_weight=args.role_score_weight,
        candidate_cost_scale=args.candidate_cost_scale,
    )


def _pyg_num_nodes(graph):
    try:
        return int(getattr(graph, 'num_nodes', 0) or 0)
    except (TypeError, ValueError):
        return 0


def _pyg_num_edges(graph):
    edge_index = getattr(graph, 'edge_index', None)
    if edge_index is None:
        return 0
    try:
        return int(edge_index.shape[1])
    except (AttributeError, IndexError, TypeError):
        return 0


def _saved_graph_budget_label(graph):
    num_nodes = _pyg_num_nodes(graph)
    num_edges = _pyg_num_edges(graph)
    mode = getattr(graph, 'mode', None)
    if num_nodes <= 3 and num_edges <= 2:
        return 'sparse'
    if num_nodes >= 5 or mode in {'FullConnected', 'Mesh'} or num_edges >= num_nodes + 2:
        return 'dense'
    return 'medium'


def _record_cost_score(record):
    graph = record['pyg']
    total_tokens = float(getattr(graph, 'total_tokens', 0.0) or 0.0)
    return float(_pyg_num_edges(graph)) + 0.5 * float(_pyg_num_nodes(graph)) + 1e-4 * total_tokens


def _reliability_family_key(record, source_stage):
    metadata = record.get('metadata', {})
    if source_stage == 'finetune_pruned':
        return (
            'pruned',
            metadata.get('sample_idx', 'unknown'),
        )
    return (
        metadata.get('mode', 'unknown'),
        metadata.get('agent_nums', 'unknown'),
    )


def _reliability_neighbor_key(record, source_stage):
    metadata = record.get('metadata', {})
    budget = record.get('budget_label', 'unknown')
    if source_stage == 'finetune_pruned':
        return (
            budget,
            metadata.get('sample_idx', 'unknown'),
        )
    return (
        budget,
        metadata.get('mode', 'unknown'),
        metadata.get('agent_nums', 'unknown'),
    )


def _success_rate_by_key(records, key_fn):
    counts = defaultdict(lambda: {'total': 0, 'success': 0})
    for record in records:
        key = key_fn(record)
        counts[key]['total'] += 1
        if record['is_correct']:
            counts[key]['success'] += 1
    return {
        key: value['success'] / max(value['total'], 1)
        for key, value in counts.items()
    }


def annotate_reliability_records(candidate_records, source_stage, cost_weight=0.05):
    if not candidate_records:
        return

    for record in candidate_records:
        record['budget_label'] = _saved_graph_budget_label(record['pyg'])
        record['cost_score'] = _record_cost_score(record)

    budget_rates = _success_rate_by_key(candidate_records, lambda record: record['budget_label'])
    family_rates = _success_rate_by_key(
        candidate_records,
        lambda record: _reliability_family_key(record, source_stage),
    )
    neighbor_rates = _success_rate_by_key(
        candidate_records,
        lambda record: _reliability_neighbor_key(record, source_stage),
    )

    costs = [record['cost_score'] for record in candidate_records]
    min_cost = min(costs)
    max_cost = max(costs)
    cost_span = max(max_cost - min_cost, 1e-8)

    for record in candidate_records:
        budget_key = record['budget_label']
        family_key = _reliability_family_key(record, source_stage)
        neighbor_key = _reliability_neighbor_key(record, source_stage)
        budget_rate = budget_rates.get(budget_key, 0.0)
        family_rate = family_rates.get(family_key, 0.0)
        neighbor_rate = neighbor_rates.get(neighbor_key, 0.0)
        normalized_cost = (record['cost_score'] - min_cost) / cost_span
        reliability_score = (
            0.5 * budget_rate
            + 0.3 * family_rate
            + 0.2 * neighbor_rate
            - float(cost_weight) * normalized_cost
        )
        record['budget_success_rate'] = float(budget_rate)
        record['family_success_rate'] = float(family_rate)
        record['neighbor_success_rate'] = float(neighbor_rate)
        record['normalized_cost'] = float(normalized_cost)
        record['reliability_score'] = float(reliability_score)
        record['candidate_quality'] = float(reliability_score)


def select_reliability_success_records(candidate_records, top_k, source_stage, cost_weight=0.05):
    annotate_reliability_records(candidate_records, source_stage, cost_weight=cost_weight)
    success_records = [record for record in candidate_records if record['is_correct']]
    if not success_records:
        return []

    success_records.sort(key=candidate_sort_key)
    top_k = min(max(int(top_k), 0), len(success_records))
    if top_k == 0:
        return []

    selected = _select_coverage_success_records(
        success_records,
        top_k,
        source_stage=source_stage,
    )
    assign_uniform_sft_weights(selected)
    return selected


def _load_preference_pool_records(args, preference_pool_dir):
    graph_paths = sorted(
        os.path.join(preference_pool_dir, name)
        for name in os.listdir(preference_pool_dir)
        if name.endswith('.pt')
    )
    if not graph_paths:
        raise FileNotFoundError(f"No preference-pool graphs found in '{preference_pool_dir}'.")

    grouped_records = defaultdict(list)
    for graph_path in graph_paths:
        pyg_graph = load_saved_pyg_graph(graph_path)
        question = getattr(pyg_graph, 'question', '') or os.path.basename(graph_path)
        source_stage = getattr(pyg_graph, 'source_stage', 'unknown')
        metadata = {
            "is_correct": bool(getattr(pyg_graph, 'is_correct', False)),
            "question": question,
            "source_stage": source_stage,
            "mode": getattr(pyg_graph, 'mode', None),
            "agent_nums": getattr(pyg_graph, 'agent_nums', None),
            "prune_ratio": getattr(pyg_graph, 'prune_ratio', None),
            "sample_idx": getattr(pyg_graph, 'sample_idx', None),
            "role_sample_idx": getattr(pyg_graph, 'role_sample_idx', None),
            "total_tokens": getattr(pyg_graph, 'total_tokens', 0),
            "prompt_tokens": getattr(pyg_graph, 'prompt_tokens', 0),
            "completion_tokens": getattr(pyg_graph, 'completion_tokens', 0),
            "llm_name": getattr(pyg_graph, 'llm_name', None),
            "decision_method": getattr(pyg_graph, 'decision_method', None),
            "num_rounds": getattr(pyg_graph, 'num_rounds', None),
            "predicted_answer": getattr(pyg_graph, 'predicted_answer', None),
            "target_answer": getattr(pyg_graph, 'target_answer', None),
        }
        record = {
            "pyg": pyg_graph,
            "metadata": metadata,
            "candidate_quality": compute_candidate_quality_from_saved_graph(pyg_graph, args),
            "role_score": compute_role_diversity_score(pyg_graph) if args.use_role_score else 0.0,
            "is_correct": bool(getattr(pyg_graph, 'is_correct', False)),
            "success_stem": os.path.basename(graph_path).replace('_pref.pt', ''),
        }
        grouped_records[(question, source_stage)].append(record)
    return graph_paths, grouped_records


def rebuild_reliability_data_from_preference_pool(args, preference_pool_dir, output_dir):
    print("\n==================== Stage 2: Rebuild Reliability SFT Data From Preference Pool ====================")
    if not os.path.isdir(preference_pool_dir):
        raise FileNotFoundError(f"Preference pool directory '{preference_pool_dir}' not found.")

    graph_paths, grouped_records = _load_preference_pool_records(args, preference_pool_dir)

    saved = 0
    effective_groups = 0
    selected_stage_counts = Counter()
    selected_budget_counts = Counter()
    selected_mode_counts = Counter()
    source_candidate_counts = Counter()
    source_success_counts = Counter()

    for (_, source_stage), candidate_records in grouped_records.items():
        source_candidate_counts[source_stage] += len(candidate_records)
        source_success_counts[source_stage] += sum(1 for record in candidate_records if record['is_correct'])
        candidate_records = filter_stage2b_first_role_sample(
            candidate_records,
            source_stage,
            first_role_sample_only=args.stage2b_first_role_sample_only,
        )
        selected_success = select_reliability_success_records(
            candidate_records,
            stage_success_quota(args, source_stage),
            source_stage=source_stage,
            cost_weight=args.reliability_cost_weight,
        )
        if not selected_success:
            continue
        effective_groups += 1
        for record in selected_success:
            metadata = dict(record["metadata"])
            metadata.update({
                "candidate_quality": record["candidate_quality"],
                "reliability_score": record["reliability_score"],
                "budget_success_rate": record["budget_success_rate"],
                "family_success_rate": record["family_success_rate"],
                "neighbor_success_rate": record["neighbor_success_rate"],
                "normalized_cost": record["normalized_cost"],
                "budget_label": record["budget_label"],
                "sft_weight": record["sft_weight"],
                "rank_within_task": record["rank_within_task"],
                "role_score": record["role_score"],
                "selection_mode": "reliability",
            })
            save_graph_with_features(
                record["pyg"],
                os.path.join(output_dir, f"{record['success_stem']}.pt"),
                metadata,
            )
            saved += 1
            selected_stage_counts[source_stage] += 1
            selected_budget_counts[record["budget_label"]] += 1
            selected_mode_counts[str(metadata.get("mode", "unknown"))] += 1

    summary = {
        "preference_pool_dir": os.path.abspath(preference_pool_dir),
        "output_dir": os.path.abspath(output_dir),
        "num_preference_candidates": len(graph_paths),
        "num_selected": saved,
        "effective_groups": effective_groups,
        "source_candidate_counts": dict(source_candidate_counts),
        "source_success_counts": dict(source_success_counts),
        "selected_stage_counts": dict(selected_stage_counts),
        "selected_budget_counts": dict(selected_budget_counts),
        "selected_mode_counts": dict(selected_mode_counts),
        "stage2a_success_quota": stage_success_quota(args, 'finetune_pruned'),
        "stage2b_success_quota": stage_success_quota(args, 'finetune_simple'),
        "reliability_cost_weight": args.reliability_cost_weight,
    }
    with open(os.path.join(output_dir, "reliability_sft_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"Rebuilt {saved} reliability SFT graphs from {len(graph_paths)} preference candidates "
        f"across {effective_groups} task-stage groups."
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def rebuild_weighted_data_from_preference_pool(args, preference_pool_dir, output_dir):
    print("\n==================== Stage 2: Rebuild Weighted Data From Preference Pool ====================")
    if not os.path.isdir(preference_pool_dir):
        raise FileNotFoundError(f"Preference pool directory '{preference_pool_dir}' not found.")

    graph_paths = sorted(
        os.path.join(preference_pool_dir, name)
        for name in os.listdir(preference_pool_dir)
        if name.endswith('.pt')
    )
    if not graph_paths:
        raise FileNotFoundError(f"No preference-pool graphs found in '{preference_pool_dir}'.")

    grouped_records = defaultdict(list)
    for graph_path in graph_paths:
        pyg_graph = load_saved_pyg_graph(graph_path)
        question = getattr(pyg_graph, 'question', '') or os.path.basename(graph_path)
        source_stage = getattr(pyg_graph, 'source_stage', 'unknown')
        candidate_quality = compute_candidate_quality_from_saved_graph(pyg_graph, args)
        metadata = {
            "question": question,
            "source_stage": source_stage,
            "mode": getattr(pyg_graph, 'mode', None),
            "agent_nums": getattr(pyg_graph, 'agent_nums', None),
            "prune_ratio": getattr(pyg_graph, 'prune_ratio', None),
            "sample_idx": getattr(pyg_graph, 'sample_idx', None),
            "role_sample_idx": getattr(pyg_graph, 'role_sample_idx', None),
        }
        grouped_records[(question, source_stage)].append({
            "pyg": pyg_graph,
            "metadata": metadata,
            "candidate_quality": candidate_quality,
            "role_score": compute_role_diversity_score(pyg_graph) if args.use_role_score else 0.0,
            "is_correct": bool(getattr(pyg_graph, 'is_correct', False)),
            "success_stem": os.path.basename(graph_path).replace('_pref.pt', ''),
        })

    saved = 0
    effective_groups = 0
    for (_, source_stage), candidate_records in grouped_records.items():
        candidate_records = filter_stage2b_first_role_sample(
            candidate_records,
            source_stage,
            first_role_sample_only=args.stage2b_first_role_sample_only,
        )
        selected_success = select_success_records(
            candidate_records,
            stage_success_quota(args, source_stage),
            temperature=args.sft_weight_temperature,
            selection_strategy=args.stage2_selection_strategy,
            source_stage=source_stage,
            keep_all_success=args.stage2b_keep_all_success and source_stage == 'finetune_simple',
            uniform_weights=args.stage2b_keep_all_success and source_stage == 'finetune_simple',
        )
        if not selected_success:
            continue
        effective_groups += 1
        for record in selected_success:
            metadata = {
                "candidate_quality": record["candidate_quality"],
                "sft_weight": record["sft_weight"],
                "rank_within_task": record["rank_within_task"],
                "role_score": record["role_score"],
            }
            save_graph_with_features(
                record["pyg"],
                os.path.join(output_dir, f"{record['success_stem']}.pt"),
                metadata,
            )
            saved += 1

    print(
        f"Rebuilt {saved} weighted SFT graphs from {len(graph_paths)} preference candidates "
        f"across {effective_groups} task-stage groups."
    )


def rebuild_baseline_style_data_from_preference_pool(args, preference_pool_dir, output_dir):
    print("\n==================== Stage 2: Rebuild Baseline-Style Data From Preference Pool ====================")
    if not os.path.isdir(preference_pool_dir):
        raise FileNotFoundError(f"Preference pool directory '{preference_pool_dir}' not found.")

    graph_paths = sorted(
        os.path.join(preference_pool_dir, name)
        for name in os.listdir(preference_pool_dir)
        if name.endswith('.pt')
    )
    if not graph_paths:
        raise FileNotFoundError(f"No preference-pool graphs found in '{preference_pool_dir}'.")

    pruned_by_task = defaultdict(list)
    simple_success = []
    ignored = 0

    for graph_path in graph_paths:
        pyg_graph = load_saved_pyg_graph(graph_path)
        if not bool(getattr(pyg_graph, 'is_correct', False)):
            continue

        question = getattr(pyg_graph, 'question', '') or os.path.basename(graph_path)
        source_stage = getattr(pyg_graph, 'source_stage', 'unknown')
        success_stem = os.path.basename(graph_path).replace('_pref.pt', '')

        record = {
            "pyg": pyg_graph,
            "question": question,
            "source_stage": source_stage,
            "success_stem": success_stem,
        }

        if source_stage == 'finetune_pruned':
            pruned_by_task[question].append(record)
        elif source_stage == 'finetune_simple':
            simple_success.append(record)
        else:
            ignored += 1

    saved = 0
    saved_pruned = 0
    saved_simple = 0

    for _, records in sorted(pruned_by_task.items(), key=lambda item: item[0]):
        record = records[0]
        metadata = {
            "is_correct": True,
            "question": record["question"],
            "source_stage": "finetune_pruned",
        }
        save_graph_with_features(
            record["pyg"],
            os.path.join(output_dir, f"{record['success_stem']}.pt"),
            metadata,
        )
        saved += 1
        saved_pruned += 1

    for record in simple_success:
        metadata = {
            "is_correct": True,
            "question": record["question"],
            "source_stage": "finetune_simple",
        }
        save_graph_with_features(
            record["pyg"],
            os.path.join(output_dir, f"{record['success_stem']}.pt"),
            metadata,
        )
        saved += 1
        saved_simple += 1

    print(
        f"Rebuilt {saved} baseline-style SFT graphs from {len(graph_paths)} preference candidates "
        f"({saved_pruned} pruned + {saved_simple} simple, ignored {ignored})."
    )


async def generate_pruned_data(args, dataset, adapter, model_path, output_dir):
    print("\n==================== Stage 2a: Generate Pruned Data ====================")
    model = load_model(model_path)
    model.eval()
    model.args.role_prior_strength = 0.0
    sentence_model = get_sentence_transformer()
    role_constraints_dict = adapter.role_description
    prune_ratios = parse_ratio_list(args.stage2a_prune_ratios)

    successful = 0
    total = min(args.limit_generation_samples, len(dataset))
    records = [(i, record) for i, record in enumerate(dataset) if i < total]

    with tqdm(total=total, desc="Pruning data") as pbar:
        for record_idx, record in records:
            input_dict = adapter.record_to_input(record)
            task_text = input_dict['task']
            task_emb = torch.tensor(sentence_model.encode(task_text),
                                     device=model.args.device).float()
            generated_graphs = generate_graph(
                model,
                task_emb,
                role_constraints_dict,
                record_idx,
                num_samples=args.stage2a_num_samples if args.sft_mode == 'weighted' else 1,
            )

            candidate_specs = []
            active_prune_ratios = prune_ratios if args.sft_mode == 'weighted' else [args.pruning_ratio]
            for sample_idx, generated_graph in enumerate(generated_graphs):
                for prune_ratio in active_prune_ratios:
                    graph_variant = copy.deepcopy(generated_graph)
                    eff_graphs = apply_efficiency_strategy([graph_variant], pruning_ratio=prune_ratio)
                    if not eff_graphs:
                        continue
                    candidate_graph = eff_graphs[0]
                    if candidate_graph.number_of_nodes() == 0:
                        continue
                    candidate_tag = f"s{sample_idx}_{build_prune_suffix(prune_ratio)}"
                    pyg = convert_to_pyg_graph(candidate_graph, task_text)
                    tg = TestGraph(
                        domain=args.domain,
                        llm_name=args.llm_name,
                        decision_method=args.decision_method,
                        pyg_data=pyg,
                        **test_graph_runtime_kwargs(args),
                    )
                    candidate_specs.append((
                        run_test_graph_with_metrics(tg, input_dict, args.num_rounds),
                        {
                            "pyg": pyg,
                            "record": record,
                            "idx": record_idx,
                            "text": task_text,
                            "candidate_tag": candidate_tag,
                            "graph": candidate_graph,
                            "prune_ratio": prune_ratio,
                            "sample_idx": sample_idx,
                        }
                    ))

            if not candidate_specs:
                pbar.update(1)
                continue

            results = await asyncio.gather(*(spec[0] for spec in candidate_specs), return_exceptions=True)

            if args.sft_mode == 'baseline':
                for result, (_, meta) in zip(results, candidate_specs):
                    if isinstance(result, Exception):
                        continue
                    eval_result = adapter.evaluate_answer(result["raw_result"], meta["record"])
                    if not eval_result.is_correct:
                        continue
                    metadata = merge_graph_metadata(
                        {
                            "is_correct": True,
                            "question": meta["text"],
                            "mode": "EfficientPruned",
                            "num_rounds": args.num_rounds,
                            "llm_name": args.llm_name,
                            "decision_method": args.decision_method,
                            "run_tag": args.run_tag,
                            "cold_start_timestamp": args.cold_start_timestamp,
                            "finetune_data_timestamp": args.finetune_data_timestamp,
                            "predicted_answer": eval_result.predicted_answer,
                            "target_answer": eval_result.target_answer,
                            "source_stage": "finetune_pruned",
                        },
                        result,
                    )
                    save_graph_with_features(
                        meta["pyg"],
                        os.path.join(output_dir, "eff_q{}_g0_solved.pt".format(meta["idx"])),
                        metadata,
                    )
                    successful += 1
                    break
                pbar.update(1)
                continue

            candidate_records = []
            for result, (_, meta) in zip(results, candidate_specs):
                if isinstance(result, Exception):
                    continue
                eval_result = adapter.evaluate_answer(result["raw_result"], meta["record"])
                quality = compute_candidate_quality(
                    meta["graph"],
                    result,
                    use_role_score=args.use_role_score,
                    role_score_weight=args.role_score_weight,
                    candidate_cost_scale=args.candidate_cost_scale,
                )
                preference_metadata = merge_graph_metadata(
                    {
                        "is_correct": eval_result.is_correct,
                        "question": meta["text"],
                        "mode": "EfficientPruned",
                        "num_rounds": args.num_rounds,
                        "llm_name": args.llm_name,
                        "decision_method": args.decision_method,
                        "run_tag": args.run_tag,
                        "cold_start_timestamp": args.cold_start_timestamp,
                        "finetune_data_timestamp": args.finetune_data_timestamp,
                        "predicted_answer": eval_result.predicted_answer,
                        "target_answer": eval_result.target_answer,
                        "source_stage": "finetune_pruned",
                        "candidate_quality": quality,
                        "role_score": compute_role_diversity_score(meta["graph"]) if args.use_role_score else 0.0,
                        "prune_ratio": meta["prune_ratio"],
                        "sample_idx": meta["sample_idx"],
                    },
                    result,
                )
                pref_stem = candidate_stem("eff", meta["idx"], meta["candidate_tag"], eval_result.is_correct)
                save_graph_with_features(
                    meta["pyg"],
                    os.path.join(args.preference_finetune_dir, f"{pref_stem}_pref.pt"),
                    preference_metadata,
                )
                candidate_records.append({
                    "pyg": meta["pyg"],
                    "metadata": preference_metadata,
                    "candidate_quality": quality,
                    "is_correct": eval_result.is_correct,
                    "success_stem": candidate_stem("eff", meta["idx"], meta["candidate_tag"], True),
                })

            selected_success = select_success_records(
                candidate_records,
                stage_success_quota(args, 'finetune_pruned'),
                temperature=args.sft_weight_temperature,
                selection_strategy=args.stage2_selection_strategy,
                source_stage='finetune_pruned',
            )
            successful += save_selected_success_records(selected_success, output_dir)
            pbar.update(1)

    print(f"Stage 2a complete: {successful} pruned graphs saved.")


async def generate_simple_data(args, dataset, adapter, output_dir):
    print("\n==================== Stage 2b: Generate Simple Data ====================")
    configs = get_unique_simple_configs()
    domain = args.domain
    if args.sft_mode == 'baseline':
        successful = 0
        for mode, num in configs:
            kwargs = get_kwargs(mode, num)
            roles = sample_random_roles(adapter.role_description, num, rng=random)
            kwargs['node_kwargs'] = [{'role': role} for role in roles]
            graph = Graph(
                domain=args.domain,
                llm_name=args.llm_name,
                agent_names=[args.agent_names[0]] * num,
                decision_method=args.decision_method,
                **kwargs,
            )
            records = list(enumerate(dataset))
            num_batches = math.ceil(len(records) / args.batch_size)
            for i in tqdm(range(num_batches), desc=f"Eval {mode}-{num}"):
                batch = records[i * args.batch_size:(i + 1) * args.batch_size]
                tasks = []
                for idx, record in batch:
                    g_copy = copy.deepcopy(graph)
                    inp = adapter.record_to_input(record)
                    flow = g_copy.to_pyg_graph(inp)
                    tg = TestGraph(
                        domain=args.domain,
                        llm_name=args.llm_name,
                        decision_method=args.decision_method,
                        pyg_data=flow,
                        **test_graph_runtime_kwargs(args),
                    )
                    tasks.append((run_test_graph_with_metrics(tg, inp, args.num_rounds), {
                        "flow": flow,
                        "idx": idx,
                        "question": inp['task'],
                        "record": record,
                        "mode": mode,
                        "num": num,
                    }))
                results = await asyncio.gather(*(task[0] for task in tasks), return_exceptions=True)
                for res, (_, meta) in zip(results, tasks):
                    if isinstance(res, Exception):
                        continue
                    eval_result = adapter.evaluate_answer(res["raw_result"], meta["record"])
                    if not eval_result.is_correct:
                        continue
                    metadata = merge_graph_metadata({
                        "mode": meta["mode"],
                        "agent_nums": meta["num"],
                        "is_correct": True,
                        "question": meta["question"],
                        "num_rounds": args.num_rounds,
                        "llm_name": args.llm_name,
                        "decision_method": args.decision_method,
                        "run_tag": args.run_tag,
                        "cold_start_timestamp": args.cold_start_timestamp,
                        "finetune_data_timestamp": args.finetune_data_timestamp,
                        "predicted_answer": eval_result.predicted_answer,
                        "target_answer": eval_result.target_answer,
                        "source_stage": "finetune_simple",
                    }, res)
                    save_graph_with_features(
                        meta["flow"],
                        os.path.join(output_dir, f"{domain}_{meta['idx']}_{meta['mode']}_{meta['num']}_True.pt"),
                        metadata,
                    )
                    successful += 1
        print(f"Stage 2b complete: {successful} simple graphs saved.")
        return

    successful = 0
    records = list(enumerate(dataset))
    with tqdm(total=len(records), desc="Simple candidates") as pbar:
        for idx, record in records:
            input_dict = adapter.record_to_input(record)
            task_text = input_dict['task']
            candidate_specs = []
            role_samples = max(int(args.stage2b_role_samples_per_config), 1)
            for mode, num in configs:
                for role_sample_idx in range(role_samples):
                    kwargs = get_kwargs(mode, num)
                    roles = sample_random_roles(
                        adapter.role_description,
                        num,
                        rng=random,
                    )
                    kwargs['node_kwargs'] = [{'role': role} for role in roles]
                    graph = Graph(
                        domain=args.domain,
                        llm_name=args.llm_name,
                        agent_names=[args.agent_names[0]] * num,
                        decision_method=args.decision_method,
                        **kwargs,
                    )
                    flow = graph.to_pyg_graph(input_dict)
                    tg = TestGraph(
                        domain=args.domain,
                        llm_name=args.llm_name,
                        decision_method=args.decision_method,
                        pyg_data=flow,
                        **test_graph_runtime_kwargs(args),
                    )
                    candidate_specs.append((
                        run_test_graph_with_metrics(tg, input_dict, args.num_rounds),
                        {
                            "flow": flow,
                            "idx": idx,
                            "question": task_text,
                            "mode": mode,
                            "num": num,
                            "roles": roles,
                            "role_sample_idx": role_sample_idx,
                            "record": record,
                        }
                    ))

            results = await asyncio.gather(*(spec[0] for spec in candidate_specs), return_exceptions=True)
            candidate_records = []
            for res, (_, meta) in zip(results, candidate_specs):
                if isinstance(res, Exception):
                    continue
                eval_result = adapter.evaluate_answer(res["raw_result"], meta["record"])
                quality = compute_candidate_quality(
                    meta["flow"],
                    res,
                    use_role_score=args.use_role_score,
                    role_score_weight=args.role_score_weight,
                    candidate_cost_scale=args.candidate_cost_scale,
                )
                pref_metadata = merge_graph_metadata({
                    "mode": meta["mode"],
                    "agent_nums": meta["num"],
                    "is_correct": eval_result.is_correct,
                    "question": meta["question"],
                    "num_rounds": args.num_rounds,
                    "llm_name": args.llm_name,
                    "decision_method": args.decision_method,
                    "run_tag": args.run_tag,
                    "cold_start_timestamp": args.cold_start_timestamp,
                    "finetune_data_timestamp": args.finetune_data_timestamp,
                    "predicted_answer": eval_result.predicted_answer,
                    "target_answer": eval_result.target_answer,
                    "source_stage": "finetune_simple",
                    "candidate_quality": quality,
                    "role_score": compute_role_diversity_score(meta["flow"]) if args.use_role_score else 0.0,
                    "role_sample_idx": meta["role_sample_idx"],
                }, res)
                pref_stem = (
                    f"{domain}_{meta['idx']}_{meta['mode']}_{meta['num']}"
                    f"_r{meta['role_sample_idx']}_{eval_result.is_correct}"
                )
                save_graph_with_features(
                    meta["flow"],
                    os.path.join(args.preference_finetune_dir, f"{pref_stem}_pref.pt"),
                    pref_metadata,
                )
                candidate_records.append({
                    "pyg": meta["flow"],
                    "metadata": pref_metadata,
                    "candidate_quality": quality,
                    "is_correct": eval_result.is_correct,
                    "success_stem": (
                        f"{domain}_{meta['idx']}_{meta['mode']}_{meta['num']}"
                        f"_r{meta['role_sample_idx']}_True"
                    ),
                })

            selected_success = select_success_records(
                filter_stage2b_first_role_sample(
                    candidate_records,
                    'finetune_simple',
                    first_role_sample_only=args.stage2b_first_role_sample_only,
                ),
                stage_success_quota(args, 'finetune_simple'),
                temperature=args.sft_weight_temperature,
                selection_strategy=args.stage2_selection_strategy,
                source_stage='finetune_simple',
                keep_all_success=args.stage2b_keep_all_success,
                uniform_weights=args.stage2b_keep_all_success,
            )
            successful += save_selected_success_records(selected_success, output_dir)
            pbar.update(1)
    print(f"Stage 2b complete: {successful} simple graphs saved.")


def generate_replay_data(args, output_dir):
    if args.sft_mode == 'weighted' and not args.use_replay_in_weighted:
        print("\n==================== Stage 2c: Skipping Replay Data For Weighted SFT ====================")
        return

    print("\n==================== Stage 2c: Generate Replay Data ====================")
    cold_path = args.cold_start_dir
    if not os.path.isdir(cold_path):
        print(f"Error: Cold-start data directory '{cold_path}' not found.")
        return
    files = sorted([
        f for f in os.listdir(cold_path)
        if f.endswith(".pt") and "True" in f and os.path.isfile(os.path.join(cold_path, f))
    ])
    if not files:
        print(f"Warning: No successful graphs found for replay in '{cold_path}'.")
        return
    sample_n = min(int(len(files) * args.replay_ratio), len(files))
    if sample_n <= 0:
        print("Stage 2c complete: replay_ratio selected 0 files.")
        return

    if args.replay_sampling_strategy == 'coverage':
        grouped_files = defaultdict(list)
        for fn in files:
            try:
                graph = load_saved_pyg_graph(os.path.join(cold_path, fn))
                key = (
                    str(getattr(graph, 'mode', 'unknown')),
                    str(getattr(graph, 'agent_nums', getattr(graph, 'num_nodes', 'unknown'))),
                )
            except Exception:
                key = ('unknown', 'unknown')
            grouped_files[key].append(fn)

        to_copy = []
        for key in sorted(grouped_files.keys(), key=lambda item: (item[0], item[1])):
            if len(to_copy) >= sample_n:
                break
            to_copy.append(random.choice(grouped_files[key]))

        remaining = [fn for fn in files if fn not in set(to_copy)]
        if len(to_copy) < sample_n and remaining:
            to_copy.extend(random.sample(remaining, min(sample_n - len(to_copy), len(remaining))))
    else:
        to_copy = random.sample(files, sample_n)

    for fn in tqdm(to_copy, desc="Copying replay data"):
        shutil.copy(os.path.join(cold_path, fn), os.path.join(output_dir, fn))
    print(f"Stage 2c complete: copied {len(to_copy)} replay graphs.")


def _apply_dataset_role_mapping(train_args, graph_dataset):
    role_to_id = getattr(graph_dataset, 'role_to_id', None)
    id_to_role = getattr(graph_dataset, 'id_to_role', None)
    if not role_to_id or not id_to_role:
        return
    train_args.role_mapping = role_to_id
    train_args.id_to_role = id_to_role
    train_args.START_TOKEN_ID = len(role_to_id)
    train_args.END_TOKEN_ID = len(role_to_id) + 1


def run_finetuning(model_path, config_path, finetune_data_dir, args):
    print("\n==================== Stage 3: Finetuning ====================")
    finetune_args = Args().update_args()
    if config_path:
        with open(config_path, 'r') as f:
            cfg = json.load(f)
        for k, v in cfg.items():
            if k != 'dataset':
                setattr(finetune_args, k, v)
    finetune_args.dataset = args.domain
    finetune_args.dataset_name = args.domain
    finetune_args.data_dir_ef = finetune_data_dir
    finetune_args.epochs = args.finetune_epochs
    finetune_args.lr = args.finetune_lr
    finetune_args.batch_size = args.batch_size
    finetune_args.data_dir = args.cold_start_dir
    finetune_args.role_embedding_cache_path = args.role_embedding_cache_path
    finetune_args.role_mapping_source = args.role_mapping_source
    finetune_args.seed = args.seed
    finetune_args.experiment_path = args.model_output_dir
    finetune_args.pretrain = False
    finetune_args.is_finetune = True
    finetune_args.model_name = 'weighted_ef_best_model.pth' if args.sft_mode == 'weighted' else 'ef_best_model.pth'
    finetune_args.role_prior_strength = 0.0
    finetune_args.normalize_graph_loss_by_size = args.normalize_graph_loss_by_size
    finetune_args.disable_sft_weight = args.disable_sft_weight
    finetune_args.sft_prior_alignment = args.sft_prior_alignment
    finetune_args.sft_prior_weight_power = args.sft_prior_weight_power
    finetune_args.sft_prior_weight_clip_min = args.sft_prior_weight_clip_min
    finetune_args.sft_prior_weight_clip_max = args.sft_prior_weight_clip_max
    finetune_args.log_gradient_stats = args.log_gradient_stats
    finetune_args.graph_loss_type = args.graph_loss_type
    finetune_args.graph_loss_alpha = args.graph_loss_alpha
    finetune_args.role_weight_profile = args.role_weight_profile
    finetune_args.role_weight_node_variant = args.role_weight_node_variant
    finetune_args.role_weight_coop_lambda = args.role_weight_coop_lambda
    finetune_args.role_weight_beta_node = args.role_weight_beta_node
    finetune_args.role_weight_beta_edge = args.role_weight_beta_edge
    finetune_args.role_weight_upweight_only = args.role_weight_upweight_only
    finetune_args.role_weight_norm = args.role_weight_norm
    if args.role_weight_profile:
        finetune_args.role_weight_profile = os.path.abspath(args.role_weight_profile)
    finetune_args.edge_util_loss_weight = args.edge_util_loss_weight
    finetune_args.edge_util_strength_path = (
        os.path.abspath(args.edge_util_strength_path) if args.edge_util_strength_path else None
    )
    finetune_args.edge_budget_lambda = args.edge_budget_lambda
    finetune_args.edge_budget_util_weight = args.edge_budget_util_weight

    efficient_dataset, _ = gdata.load_graph_dataset(finetune_args, pretrain=False)
    if not efficient_dataset.graph_list:
        print("No finetune data found, skipping finetune.")
        return
    _apply_dataset_role_mapping(finetune_args, efficient_dataset)

    stats = gdata.get_data_statistics(efficient_dataset)
    stats['num_node_labels'] = len(efficient_dataset.role_to_id) + 2
    stats['num_edge_labels'] = 1

    all_graphs = list(efficient_dataset.graph_list)
    rng = random.Random(args.seed)
    val_mode = getattr(args, 'finetune_val_mode', 'train_as_val')
    val_frac = max(0.0, min(float(getattr(args, 'finetune_val_frac', 0.1)), 0.9))

    if val_mode == 'train_as_val' or len(all_graphs) <= 1 or val_frac <= 0.0:
        train_graphs = all_graphs
        val_graphs = all_graphs
    elif val_mode == 'task_grouped':
        groups = defaultdict(list)
        for graph in all_graphs:
            question = graph.graph.get('question', graph.graph.get('source_path', id(graph)))
            groups[question].append(graph)
        group_keys = list(groups.keys())
        rng.shuffle(group_keys)
        n_val_groups = max(1, int(len(group_keys) * val_frac))
        val_keys = set(group_keys[:n_val_groups])
        val_graphs = [graph for key in val_keys for graph in groups[key]]
        train_graphs = [graph for key in group_keys[n_val_groups:] for graph in groups[key]]
        if not train_graphs:
            train_graphs = all_graphs
    else:
        rng.shuffle(all_graphs)
        n_val = max(1, int(len(all_graphs) * val_frac))
        val_graphs = all_graphs[:n_val]
        train_graphs = all_graphs[n_val:]
        if not train_graphs:
            train_graphs = all_graphs

    print(
        f"Finetune split mode={val_mode}: train={len(train_graphs)}, "
        f"val={len(val_graphs)}"
    )

    ds_train = gdata.GraphListDataset(train_graphs, finetune_args)
    ds_val = gdata.GraphListDataset(val_graphs, finetune_args)
    dl = torch.utils.data.DataLoader(ds_train, batch_size=finetune_args.batch_size, shuffle=True, collate_fn=lambda x: x)
    dl_val = torch.utils.data.DataLoader(ds_val, batch_size=finetune_args.batch_size, shuffle=False, collate_fn=lambda x: x)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = COGEN(finetune_args, stats).to(finetune_args.device)
    if args.stage3_init == 'pretrained':
        if not model_path:
            raise ValueError("Stage 3 pretrained initialization requires --load_from_dir or --pretrain.")
        ckpt = torch.load(os.path.join(model_path, 'best_model.pth'))
        model.load_state_dict(ckpt['model_state_dict'])
        print("Loaded pretrained weights, starting finetune...")
    else:
        print("Using fresh random Stage 3 initialization, starting finetune...")
        with open(os.path.join(args.model_output_dir, "configuration.txt"), 'w') as f:
            json.dump(finetune_args.__dict__, f, indent=2)
    train(finetune_args, model, dl, dl_val)
    print("==================== Stage 3 complete ====================")


def find_latest_model_dir(base_dir='output', prefix='efficiency_finetuned_model'):
    dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith(prefix)]
    return os.path.join(base_dir, sorted(dirs)[-1]) if dirs else None


def load_task_split(task_split_file):
    if not os.path.exists(task_split_file):
        raise FileNotFoundError(f"Task split file '{task_split_file}' not found.")
    with open(task_split_file, 'r') as f:
        return json.load(f)


def finetune_indices_from_split(task_split):
    for key in ('finetune_tasks', 'finetune_tasks_indices'):
        if key in task_split:
            return task_split[key]
    raise KeyError(
        "Task split file must contain one of: finetune_tasks, "
        f"finetune_tasks_indices. Found keys: {sorted(task_split.keys())}"
    )


def load_finetune_indices(task_split_file):
    return finetune_indices_from_split(load_task_split(task_split_file))


async def main():
    args = parse_cli_args()
    setup_environment(args)
    adapter = get_role_aware_adapter(args.domain)
    apply_adapter_defaults(args, adapter)
    resolve_runtime_paths(args)
    loop = asyncio.get_running_loop()
    source_model_dir = None
    os.makedirs(args.cold_start_dir, exist_ok=True)
    os.makedirs(args.finetune_data_dir, exist_ok=True)
    os.makedirs(args.preference_cold_start_dir, exist_ok=True)
    os.makedirs(args.preference_finetune_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.task_split_file), exist_ok=True)
    print(f"Domain: {args.domain}")
    print(f"Using run tag: {args.run_tag}")
    print(f"Using cold-start timestamp: {args.cold_start_timestamp or 'legacy-root'}")
    print(f"Using finetune data timestamp: {args.finetune_data_timestamp}")
    print(f"Cold-start data directory: {args.cold_start_dir}")
    print(f"Finetune data directory: {args.finetune_data_dir}")
    print(f"Preference cold-start directory: {args.preference_cold_start_dir}")
    print(f"Preference finetune directory: {args.preference_finetune_dir}")
    print(f"Task split file: {args.task_split_file}")
    print(f"SFT mode: {args.sft_mode}")

    if args.stage3_init == 'random' and not args.pretrain:
        if not args.reuse_finetune_data_dir and not args.reuse_preference_pool_dir:
            raise ValueError(
                "--stage3_init random skips loading Stage 1 weights, so Stage 2 generation must also be skipped. "
                "Provide --reuse_finetune_data_dir or --reuse_preference_pool_dir."
            )

    if args.pretrain:
        timestamp = args.output_timestamp or generate_timestamp_token()
        args.model_output_dir = build_model_output_dir(
            args.model_output_dir, args.model_output_prefix, timestamp
        )
        os.makedirs(args.model_output_dir, exist_ok=True)
        print(f"Starting new run, outputs in: {args.model_output_dir}")
        write_finetune_run_configuration(args, args.model_output_dir)
        pretrained_path, config_path = await loop.run_in_executor(None, run_pretraining, args)
    elif args.stage3_init == 'random':
        source_model_dir = args.load_from_dir
        pretrained_path = source_model_dir
        config_path = None
        if source_model_dir:
            config_path = os.path.join(source_model_dir, "configuration.txt")
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Configuration file '{config_path}' not found in source model directory.")
        timestamp = args.output_timestamp or generate_timestamp_token()
        args.model_output_dir = build_model_output_dir(
            args.model_output_dir, args.model_output_prefix, timestamp
        )
        os.makedirs(args.model_output_dir, exist_ok=True)
        if config_path:
            shutil.copy2(config_path, os.path.join(args.model_output_dir, "configuration.txt"))
        print("Stage 3 will use fresh random initialization.")
        if source_model_dir:
            print(f"Using configuration from: {source_model_dir}")
        print(f"Finetune outputs will be written to: {args.model_output_dir}")
        write_finetune_run_configuration(args, args.model_output_dir, source_model_dir=source_model_dir)
    else:
        source_model_dir = args.load_from_dir or find_latest_model_dir(prefix=args.model_output_prefix)
        if not source_model_dir:
            raise FileNotFoundError("Model directory not found. Run with --pretrain or specify --load_from_dir.")
        pretrained_path = source_model_dir
        config_path = os.path.join(source_model_dir, "configuration.txt")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file '{config_path}' not found in source model directory.")
        timestamp = args.output_timestamp or generate_timestamp_token()
        args.model_output_dir = build_model_output_dir(
            args.model_output_dir, args.model_output_prefix, timestamp
        )
        os.makedirs(args.model_output_dir, exist_ok=True)
        shutil.copy2(config_path, os.path.join(args.model_output_dir, "configuration.txt"))
        print(f"Loading existing model from: {source_model_dir}")
        print(f"Finetune outputs will be written to: {args.model_output_dir}")
        write_finetune_run_configuration(args, args.model_output_dir, source_model_dir=source_model_dir)

    needs_task_subset = not args.reuse_finetune_data_dir and not (
        args.sft_mode == 'weighted' and args.reuse_preference_pool_dir
    )
    finetune_subset = None
    if needs_task_subset:
        task_split = load_task_split(args.task_split_file)
        adapter.configure_from_task_split(task_split)
        finetune_indices = finetune_indices_from_split(task_split)

        # Load dataset via adapter; wrap lists in ListDataset for Subset compatibility
        raw_records = adapter.load_records()
        if isinstance(raw_records, torch.utils.data.Dataset):
            full_dataset = raw_records
        else:
            full_dataset = ListDataset(raw_records)
        finetune_subset = torch.utils.data.Subset(full_dataset, finetune_indices)
        print(f"Loaded {len(finetune_subset)} tasks for finetune data generation.")
    else:
        print("Skipping task split dataset loading because finetune data is reused.")

    if args.reuse_finetune_data_dir:
        if not os.path.isdir(args.reuse_finetune_data_dir):
            raise FileNotFoundError(
                f"Finetune data directory '{args.reuse_finetune_data_dir}' not found."
            )
        print(
            "\n==================== Reusing Existing Finetune Data ===================="
        )
        print(f"Using existing finetune data from: {args.reuse_finetune_data_dir}")
        args.finetune_data_dir = args.reuse_finetune_data_dir
        write_finetune_run_configuration(
            args,
            args.model_output_dir,
            source_model_dir=source_model_dir,
        )
    elif args.sft_mode == 'weighted' and args.reuse_preference_pool_dir:
        if args.reuse_preference_pool_mode == 'baseline_style':
            rebuild_baseline_style_data_from_preference_pool(
                args,
                preference_pool_dir=args.reuse_preference_pool_dir,
                output_dir=args.finetune_data_dir,
            )
        elif args.reuse_preference_pool_mode == 'reliability':
            rebuild_reliability_data_from_preference_pool(
                args,
                preference_pool_dir=args.reuse_preference_pool_dir,
                output_dir=args.finetune_data_dir,
            )
        else:
            rebuild_weighted_data_from_preference_pool(
                args,
                preference_pool_dir=args.reuse_preference_pool_dir,
                output_dir=args.finetune_data_dir,
            )
        generate_replay_data(args, args.finetune_data_dir)
    else:
        await generate_pruned_data(args, finetune_subset, adapter, pretrained_path, args.finetune_data_dir)
        await generate_simple_data(args, finetune_subset, adapter, args.finetune_data_dir)
        generate_replay_data(args, args.finetune_data_dir)

    if args.skip_finetune:
        print("\nSkipping Stage 3 finetuning.")
        print("Pipeline complete. Finetune data at:", args.finetune_data_dir)
        return

    await loop.run_in_executor(None, run_finetuning, pretrained_path, config_path, args.finetune_data_dir, args)
    print("\nPipeline complete. Final model at:", args.model_output_dir)


if __name__ == '__main__':
    asyncio.run(main())
