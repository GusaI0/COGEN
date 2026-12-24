import argparse
import asyncio
import csv
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiment.role_aware_adapters import ADAPTERS, get_role_aware_adapter
from experiment.utils import (
    get_kwargs,
    merge_graph_metadata,
    run_test_graph_with_metrics,
    save_graph_with_features,
    test_graph_runtime_kwargs,
)
from mas_framework.graph.graph import Graph, TestGraph
from mas_framework.llm.embedding_loader import get_sentence_embedding


ROLE_DESCRIPTION = {}
ROLE_NAMES = []
ROLE_ALIASES = {}
GENERIC_TEMPLATES = []
ROLE_EMBEDDING_CACHE = None
DEFAULT_ORIGINAL_CONFIGS = (
    "Chain:2,"
    "Chain:3,Star:3,"
    "Chain:4,Layered:4,Star:4,"
    "Chain:5,Layered:5,Star:5,"
    "Chain:6,Layered:6,Star:6,"
    "FullConnected:3,"
    "FullConnected:4,Mesh:4,"
    "FullConnected:5,Mesh:5,"
    "FullConnected:6,Mesh:6"
)
DEFAULT_BUDGETED_CONFIGS = {
    "sparse": "Chain:2,Chain:3,Star:3",
    "medium": "Chain:4,Star:4,Layered:4",
    "dense": "FullConnected:4,Mesh:4,FullConnected:5",
}
DEFAULT_POLICY_CYCLE = {
    "sparse": "llm_type_biased_sample,random_original,llm_type_biased_sample,random_original",
    "medium": "llm_type_biased_sample,random_original",
    "dense": "llm_type_biased_sample,random_original",
}
DEFAULT_ROLE_FUNCTION_TYPES = {}
DEFAULT_TYPE_ORDER = [
    "domain_specialist",
    "context_specialist",
    "formal_reasoner",
    "general_solver",
    "verifier",
]
TASK_TYPE_DESCRIPTION = "question answering"


META_ROLE_KEYWORDS = (
    "critic",
    "inspector",
    "tester",
    "test",
    "review",
    "verifier",
    "analyst",
    "bug",
    "fix",
)


def first_role_matching(role_names: Iterable[str], keywords: Iterable[str]) -> Optional[str]:
    lowered_keywords = [str(keyword).lower() for keyword in keywords]
    for role in role_names:
        lowered = role.lower()
        if any(keyword in lowered for keyword in lowered_keywords):
            return role
    return None


def build_role_aliases(role_names: Iterable[str]) -> Dict[str, str]:
    roles = list(role_names)
    aliases = {}

    def add_alias(alias: str, target: Optional[str]):
        if not target or target not in roles:
            return
        aliases[str(alias).strip()] = target
        aliases[str(alias).strip().lower()] = target

    for role in roles:
        add_alias(role, role)

    if "Knowlegable Expert" in roles:
        for alias in ("Knowledgeable Expert", "Knowledgable Expert", "Expert", "General Expert"):
            add_alias(alias, "Knowlegable Expert")

    verifier = first_role_matching(roles, ("critic", "inspector", "test analyst", "bug fixer", "verifier", "review"))
    for alias in ("Critic", "Inspector", "Reviewer", "Verifier", "Evaluator", "Test Analyst", "Bug Fixer"):
        add_alias(alias, verifier)

    math_solver = first_role_matching(roles, ("math solver", "mathematician", "mathematical analyst"))
    for alias in ("Mathematician", "Math Solver", "Mathematical Expert", "Math Expert", "Solver"):
        add_alias(alias, math_solver)

    programmer = first_role_matching(roles, ("programming expert", "programmer", "code writer", "codewriting"))
    for alias in ("Programming Expert", "Programmer", "Code Writer", "Developer", "CodeWriting"):
        add_alias(alias, programmer)

    manager = first_role_matching(roles, ("project manager", "manager", "planner", "coordinator"))
    for alias in ("Project Manager", "Planner", "Coordinator", "Manager"):
        add_alias(alias, manager)

    algorithm = first_role_matching(roles, ("algorithm designer", "algorithm", "analyst"))
    for alias in ("Algorithm Designer", "Algorithm Expert", "Analyst", "Reasoner"):
        add_alias(alias, algorithm)

    return aliases


def infer_role_function_type(role_name: str) -> str:
    lowered = role_name.lower()
    if any(keyword in lowered for keyword in ("critic", "inspector", "verifier", "review", "test", "bug", "fix")):
        return "verifier"
    if any(keyword in lowered for keyword in ("math", "algorithm", "analyst", "reason")):
        return "formal_reasoner"
    if any(keyword in lowered for keyword in ("historian", "history", "context")):
        return "context_specialist"
    if any(keyword in lowered for keyword in ("doctor", "psychologist", "domain", "specialist")):
        return "domain_specialist"
    return "general_solver"


def build_default_role_function_types(role_names: Iterable[str]) -> Dict[str, str]:
    return {role: infer_role_function_type(role) for role in role_names}


def unique_present_roles(raw_roles: Iterable[Optional[str]]) -> List[str]:
    roles = []
    for role in raw_roles:
        if role and role in ROLE_DESCRIPTION and role not in roles:
            roles.append(role)
    return roles


def build_generic_templates(role_names: Iterable[str]) -> List[Tuple[str, List[str]]]:
    role_names = list(role_names)
    templates = []

    def add_template(name: str, raw_roles: Iterable[Optional[str]]):
        roles = []
        for role in raw_roles:
            if role and role in role_names and role not in roles:
                roles.append(role)
        if len(roles) >= 2:
            templates.append((name, roles))

    solver = first_role_matching(role_names, ("knowlegable", "knowledgeable", "math solver", "programming expert", "project manager", "solver", "expert"))
    formal = first_role_matching(role_names, ("mathematician", "mathematical analyst", "algorithm designer", "analyst", "algorithm"))
    verifier = first_role_matching(role_names, ("critic", "inspector", "test analyst", "bug fixer", "verifier", "review"))
    context = first_role_matching(role_names, ("historian", "psychologist", "doctor", "domain", "context"))
    programmer = first_role_matching(role_names, ("programming expert", "programmer", "code"))
    manager = first_role_matching(role_names, ("project manager", "manager", "planner"))

    add_template("solver_then_verifier", (solver, verifier))
    add_template("formal_then_verifier", (formal, verifier))
    add_template("planner_solver_verifier", (manager, programmer or solver, verifier))
    add_template("context_solver_verifier", (context, solver, verifier))
    add_template("solver_formal_verifier", (solver, formal, verifier))

    if len(role_names) >= 2:
        add_template("role_order_first2", role_names[:2])
        add_template("role_order_last2", role_names[-2:])
    if len(role_names) >= 3:
        add_template("role_order_first3", role_names[:3])
        add_template("role_order_rotated3", role_names[1:3] + role_names[:1])
    for idx, role in enumerate(role_names):
        if len(role_names) < 2:
            break
        add_template(f"role_pair_{idx}", (role, role_names[(idx + 1) % len(role_names)]))

    seen = set()
    unique_templates = []
    for name, roles in templates:
        key = tuple(roles)
        if key in seen:
            continue
        seen.add(key)
        unique_templates.append((name, roles))
    if not unique_templates and role_names:
        unique_templates.append(("role_fallback", role_names[:1]))
    return unique_templates


def initialize_role_context(adapter):
    global ROLE_DESCRIPTION
    global ROLE_NAMES
    global ROLE_ALIASES
    global GENERIC_TEMPLATES
    global DEFAULT_ROLE_FUNCTION_TYPES
    global TASK_TYPE_DESCRIPTION
    global ROLE_EMBEDDING_CACHE

    ROLE_DESCRIPTION = dict(adapter.role_description)
    ROLE_NAMES = list(ROLE_DESCRIPTION.keys())
    ROLE_ALIASES = build_role_aliases(ROLE_NAMES)
    GENERIC_TEMPLATES = build_generic_templates(ROLE_NAMES)
    DEFAULT_ROLE_FUNCTION_TYPES = build_default_role_function_types(ROLE_NAMES)
    TASK_TYPE_DESCRIPTION = adapter.task_type_description
    ROLE_EMBEDDING_CACHE = None


def apply_adapter_defaults(args, adapter):
    if args.agent_names is None:
        args.agent_names = list(adapter.default_agent_names)
    if args.decision_method is None:
        args.decision_method = adapter.default_decision_method
    if args.num_rounds is None:
        args.num_rounds = adapter.default_num_rounds
    args.domain = adapter.domain


def ensure_runtime_registries(dataset_name: str):
    import mas_framework.agents  # noqa: F401
    import mas_framework.prompt  # noqa: F401

    if dataset_name == "aqua":
        import mas_framework.prompt.AQuA_prompt_set  # noqa: F401


def role_score_schema() -> Dict[str, float]:
    return {role: 0.0 for role in ROLE_NAMES}


def role_function_type_schema() -> Dict[str, str]:
    return dict(DEFAULT_ROLE_FUNCTION_TYPES)


def verifier_role_name() -> str:
    role = first_role_matching(ROLE_NAMES, ("critic", "inspector", "test analyst", "bug fixer", "verifier", "review"))
    return role or (ROLE_NAMES[0] if ROLE_NAMES else "verifier")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a role-aware candidate pool for a supported experiment dataset."
    )
    parser.add_argument("--dataset", type=str, default="mmlu", choices=sorted(ADAPTERS))
    parser.add_argument(
        "--dataset_json",
        type=str,
        default=None,
        help="Optional dataset JSON/JSONL path for adapters that read from a file.",
    )
    parser.add_argument("--llm_name", type=str, default="Qwen3-8B-Mindie")
    parser.add_argument("--planner_llm_name", type=str, default=None)
    parser.add_argument("--agent_names", nargs="+", type=str, default=None)
    parser.add_argument("--decision_method", type=str, default=None)
    parser.add_argument("--num_rounds", type=int, default=None)
    parser.add_argument("--temporal_mode", type=str, default="none",
                        choices=["none", "self", "spatial", "full"])
    parser.add_argument("--final_history_mode", type=str, default="none",
                        choices=["none", "full"])
    parser.add_argument("--include_self_memory", action="store_true")
    parser.add_argument("--run_tag", type=str, default=None)
    parser.add_argument("--task_split_file", type=str, default=None)
    parser.add_argument(
        "--split_name",
        type=str,
        default="finetune_tasks",
        choices=["base_tasks", "finetune_tasks", "base_and_finetune", "all_tasks"],
        help="Task split to run. base_and_finetune/all_tasks preserve split order when both splits exist.",
    )
    parser.add_argument(
        "--task_indices",
        type=str,
        default=None,
        help="Optional comma-separated original dataset indices. Overrides --split_name; useful for targeted supplements.",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--timestamp", type=str, default=None)
    parser.add_argument("--limit_tasks", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--execution_repeats",
        type=int,
        default=1,
        help="Number of repeated executions for each fixed candidate graph.",
    )
    parser.add_argument(
        "--correctness_policy",
        type=str,
        default="single",
        choices=["single", "majority", "any", "all"],
        help="How repeated executions are converted to the saved is_correct label.",
    )
    parser.add_argument(
        "--min_correct_count",
        type=int,
        default=None,
        help="Optional correct-count threshold for repeated execution labels.",
    )
    parser.add_argument(
        "--execution_concurrency",
        type=int,
        default=8,
        help="Maximum number of candidate graph executions running at the same time.",
    )
    parser.add_argument(
        "--node_max_tries",
        type=int,
        default=3,
        help="Maximum retry count for each graph node execution.",
    )
    parser.add_argument(
        "--node_max_time",
        type=int,
        default=600,
        help="Per-node timeout in seconds for graph execution.",
    )
    parser.add_argument(
        "--abort_task_on_timeout",
        action="store_true",
        help="If set, the FIRST node/candidate timeout within a task abandons the WHOLE task: every remaining config is cancelled (freeing the backend).",
    )
    parser.add_argument(
        "--candidate_max_time",
        type=int,
        default=0,
        help="Per-candidate (role+config, one repeat) wall-clock budget in seconds, measured AFTER the execution semaphore is acquired.",
    )
    parser.add_argument(
        "--trace_output_dir",
        type=str,
        default=None,
        help="Optional directory to save per-candidate, per-repeat node input/output traces as JSON.",
    )
    parser.add_argument(
        "--structured_agent_output",
        action="store_true",
        help="Ask intermediate role agents to append a lightweight FINAL_ANSWER marker for trace analysis.",
    )

    parser.add_argument("--planner_mode", type=str, default="heuristic", choices=["heuristic", "llm", "cache_only"])
    parser.add_argument("--planner_granularity", type=str, default="task_role_prior",
                        choices=["task_role_prior", "task_size", "task_config"],
                        help="task_config asks the planner for each question/config pair; task_size asks only for agent_num=2..6 role orders; task_role_prior asks once.")
    parser.add_argument("--planner_cache_file", type=str, default=None)
    parser.add_argument(
        "--planner_seed_cache_file",
        type=str,
        default=None,
        help="Optional read-only JSONL cache used to seed role plans into the current planner cache file.",
    )
    parser.add_argument("--planner_max_tokens", type=int, default=800)
    parser.add_argument("--planner_temperature", type=float, default=0.0)
    parser.add_argument("--planner_concurrency", type=int, default=4)
    parser.add_argument("--role_prior_mix_eps", type=float, default=0.15,
                        help="Uniform exploration mixed into llm_type_biased_sample role probabilities.")
    parser.add_argument("--role_prior_min_prob", type=float, default=0.03,
                        help="Minimum pre-exploration probability floor for each role in llm_type_biased_sample.")
    parser.add_argument("--role_plan_only", action="store_true",
                        help="Stage 1 only: generate/audit per-task role recommendations, without expanding topology candidates.")
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an interrupted run: scan output_dir for completed .pt files and skip those tasks.")
    parser.add_argument("--resume_exact", action="store_true",
                        help="Like --resume but replays the global rng through all completed tasks so that resumed tasks get the same role assignments as the original uninterrupted run.")

    parser.add_argument("--config_source", type=str, default="original_all",
                        choices=["original_all", "custom", "budgeted"],
                        help="original_all reuses the original simple + FullConnected/Mesh config space; "
                             "budgeted keeps the older hand-bucketed config quotas.")
    parser.add_argument("--configs", type=str, default=DEFAULT_ORIGINAL_CONFIGS,
                        help="Comma-separated Mode:N config list used when --config_source is original_all/custom.")
    parser.add_argument("--configs_per_task", type=int, default=0,
                        help="0 means use every config in --configs.")
    parser.add_argument("--config_policy_cycle", type=str, default="llm_type_biased_sample,random_original",
                        help="Role policy cycle used for original_all/custom configs.")
    parser.add_argument("--sparse_configs", type=str, default=DEFAULT_BUDGETED_CONFIGS["sparse"])
    parser.add_argument("--medium_configs", type=str, default=DEFAULT_BUDGETED_CONFIGS["medium"])
    parser.add_argument("--dense_configs", type=str, default=DEFAULT_BUDGETED_CONFIGS["dense"])
    parser.add_argument("--sparse_per_task", type=int, default=4)
    parser.add_argument("--medium_per_task", type=int, default=2)
    parser.add_argument("--dense_per_task", type=int, default=2)
    parser.add_argument("--sparse_policy_cycle", type=str, default=DEFAULT_POLICY_CYCLE["sparse"],
                        help="Role policies cycled over sparse candidates.")
    parser.add_argument("--medium_policy_cycle", type=str, default=DEFAULT_POLICY_CYCLE["medium"])
    parser.add_argument("--dense_policy_cycle", type=str, default=DEFAULT_POLICY_CYCLE["dense"])
    parser.add_argument("--keep_random_layered_for_llm", action="store_true",
                        help="By default llm_by_config Layered candidates use a deterministic layer assignment so node-index role plans have stable topology meaning.")
    args = parser.parse_args()
    # Non-mainline knobs fixed to their mainline defaults.
    args.disallow_llm_role_repeat = False
    args.allow_random_repeat = False
    args.disallow_all_role_repeat = False
    args.mbpp_prompt_signature = True
    return args


def timestamp_token():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def parse_config_list(raw_value: str) -> List[Tuple[str, int]]:
    configs = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid config token '{token}'. Expected Mode:N.")
        mode, num = token.split(":", 1)
        configs.append((mode.strip(), int(num.strip())))
    if not configs:
        raise ValueError("At least one config must be provided.")
    return configs


def parse_policy_cycle(raw_value: str) -> List[str]:
    policies = [token.strip() for token in str(raw_value).split(",") if token.strip()]
    if not policies:
        raise ValueError("At least one role policy must be provided.")
    return policies


def resolve_paths(args, adapter):
    path_config = adapter.run_paths(args)
    args.run_tag = path_config["run_tag"]
    args.task_split_file = os.path.abspath(args.task_split_file or path_config["task_split_file"])
    args.timestamp = args.timestamp or timestamp_token()
    if args.trace_output_dir:
        args.trace_output_dir = os.path.abspath(args.trace_output_dir)
    if args.output_dir:
        args.output_dir = os.path.abspath(args.output_dir)
    elif args.trace_output_dir and os.path.basename(os.path.normpath(args.trace_output_dir)) == "traces":
        args.output_dir = os.path.dirname(os.path.normpath(args.trace_output_dir))
    else:
        args.output_dir = os.path.join(path_config["role_aware_pool_dir"], args.timestamp)
    if args.planner_cache_file:
        args.planner_cache_file = os.path.abspath(args.planner_cache_file)
    else:
        args.planner_cache_file = os.path.join(args.output_dir, "role_plans.jsonl")
    if args.planner_seed_cache_file:
        args.planner_seed_cache_file = os.path.abspath(args.planner_seed_cache_file)


def parse_task_indices(raw_value: Optional[str]) -> List[int]:
    if not raw_value:
        return []
    indices = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if not token:
            continue
        indices.append(int(token))
    return indices


def resolve_task_indices(split: dict, split_name: str, explicit_indices: Optional[str] = None) -> List[int]:
    indices = parse_task_indices(explicit_indices)
    if indices:
        return indices
    if split_name in {"base_and_finetune", "all_tasks"}:
        print(list(split["base_tasks"]) + list(split["finetune_tasks"]))
        return list(split["base_tasks"]) + list(split["finetune_tasks"])
    return list(split[split_name])


def read_jsonl_by_key(path: str, key_name: str) -> Dict[str, dict]:
    records = {}
    if not path or not os.path.exists(path):
        return records
    buffer = ""
    start_line = None

    def try_parse(raw_text: str):
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            return json.loads(raw_text, strict=False)

    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not buffer and not line.strip():
                continue
            if buffer and line.startswith('{"dataset_idx"'):
                print(
                    f"Warning: skipped malformed JSONL record in {path} starting at line {start_line}",
                    file=sys.stderr,
                )
                buffer = ""
                start_line = None
            if not buffer:
                start_line = line_no
            buffer += line
            try:
                record = try_parse(buffer)
            except json.JSONDecodeError:
                continue
            records[str(record[key_name])] = record
            buffer = ""
            start_line = None
    if buffer.strip():
        print(
            f"Warning: skipped trailing malformed JSONL record in {path} starting at line {start_line}",
            file=sys.stderr,
        )
    return records


def sanitize_jsonl_value(value):
    if isinstance(value, str):
        return re.sub(
            r"[\x00-\x1f]",
            lambda match: f"\\u{ord(match.group(0)):04x}",
            value,
        )
    if isinstance(value, dict):
        return {key: sanitize_jsonl_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_jsonl_value(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_jsonl_value(item) for item in value]
    if value.__class__.__module__.startswith("pandas."):
        if value.__class__.__name__ == "DataFrame":
            return sanitize_jsonl_value(value.to_dict(orient="records"))
        if hasattr(value, "to_dict"):
            return sanitize_jsonl_value(value.to_dict())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return sanitize_jsonl_value(value.tolist())
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return sanitize_jsonl_value(value.detach().cpu().tolist())
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def public_trace_record(adapter, record):
    return sanitize_jsonl_value(record)


def append_jsonl(record: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        safe_record = sanitize_jsonl_value(record)
        handle.write(json.dumps(safe_record, ensure_ascii=False, separators=(",", ":")) + "\n")


def graph_signature_from_pyg(pyg_data) -> dict:
    roles = []
    for node in getattr(pyg_data, "x", []) or []:
        if isinstance(node, dict):
            roles.append(node.get("role", "Unknown"))
        else:
            roles.append(str(node))
    edge_index = getattr(pyg_data, "edge_index", None)
    edges = []
    if edge_index is not None:
        try:
            edge_rows = edge_index.cpu().numpy().T.tolist()
        except AttributeError:
            edge_rows = edge_index.T.tolist()
        edges = [[int(src), int(dst)] for src, dst in edge_rows]
    return {
        "roles": roles,
        "edges": edges,
        "node_count": len(roles),
        "edge_count": len(edges),
    }


def save_pool_trace_json(
        args,
        adapter,
        dataset_idx: int,
        candidate_idx: int,
        repeat_idx: int,
        record: dict,
        task_text: str,
        subject: Optional[str],
        spec: dict,
        trace_events,
        execution_result,
        evaluation: dict,
):
    if not args.trace_output_dir:
        return
    os.makedirs(args.trace_output_dir, exist_ok=True)
    trace_record = {
        "dataset": adapter.name,
        "domain": adapter.domain,
        "dataset_idx": int(dataset_idx),
        "candidate_idx": int(candidate_idx),
        "repeat_idx": int(repeat_idx),
        "question": task_text,
        "subject": subject,
        "target_answer": evaluation.get("target_answer"),
        "predicted_answer": evaluation.get("predicted_answer"),
        "is_correct": bool(evaluation.get("is_correct")),
        "llm_name": args.llm_name,
        "decision_method": args.decision_method,
        "num_rounds": args.num_rounds,
        "temporal_mode": args.temporal_mode,
        "final_history_mode": args.final_history_mode,
        "include_self_memory": args.include_self_memory,
        "structured_agent_output": bool(getattr(args, "structured_agent_output", False)),
        "mbpp_prompt_signature": bool(getattr(args, "mbpp_prompt_signature", False)),
        "execution_repeats": max(1, int(args.execution_repeats)),
        "correctness_policy": args.correctness_policy,
        "run_tag": args.run_tag,
        "data_timestamp": args.timestamp,
        "source_stage": "role_aware_candidate_pool",
        "record": public_trace_record(adapter, record),
        "execution_result": sanitize_jsonl_value(execution_result),
        "graph": {
            "mode": spec.get("mode"),
            "agent_num": spec.get("agent_num"),
            "budget": spec.get("budget"),
            "role_policy": spec.get("role_policy"),
            "role_source_name": spec.get("role_source_name"),
            "role_ordering": spec.get("role_ordering"),
            "topology_position_note": spec.get("topology_position_note"),
            "layered_position_policy": spec.get("layered_position_policy"),
            "fixed_layer_assignment": spec.get("fixed_layer_assignment"),
            "role_selection_metadata": spec.get("role_selection_metadata"),
            "selected_roles": spec.get("roles"),
            "graph_signature": graph_signature_from_pyg(spec["flow"]),
        },
        "trace_events": sanitize_jsonl_value(trace_events or []),
    }
    filename = os.path.join(
        args.trace_output_dir,
        f"q{int(dataset_idx):04d}_c{int(candidate_idx):03d}_r{int(repeat_idx):02d}_trace.json",
    )
    with open(filename, "w", encoding="utf-8") as handle:
        json.dump(trace_record, handle, ensure_ascii=False, indent=2)


def write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_csv_row(path: str, row: dict, fieldnames: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def config_key(mode: str, agent_num: int) -> str:
    return f"{mode}:{int(agent_num)}"


def effective_role_orders(plan: dict) -> Dict[str, List[str]]:
    role_scores = normalize_role_scores(plan.get("role_scores"))
    role_orders = sanitize_role_orders(plan.get("role_orders_by_agent_num"))
    allow_repeat = bool(plan.get("allow_role_repeat", False))
    if role_orders:
        return {
            str(agent_num): fit_roles(
                role_orders.get(str(agent_num), []),
                agent_num,
                role_scores,
                allow_repeat=allow_repeat,
            )
            for agent_num in range(2, 7)
        }
    combos = [combo.get("roles", []) for combo in plan.get("recommended_combos", [])]
    return build_role_orders_by_agent_num(combos, role_scores)


def role_plan_audit_row(dataset_idx: int, subject: Optional[str], task_text: str, plan: dict) -> dict:
    role_scores = normalize_role_scores(plan.get("role_scores"))
    orders = effective_role_orders(plan)
    verifier = verifier_role_name()
    combos = plan.get("recommended_combos", [])
    combo_strings = [
        f"{combo.get('name', f'combo_{idx}')}:{'|'.join(sanitize_combo(combo.get('roles', [])))}"
        for idx, combo in enumerate(combos)
    ]
    config_plan_strings = []
    for key, config_plan in sorted((plan.get("config_role_plans") or {}).items()):
        config_plan_strings.append(
            f"{key}:{'|'.join(sanitize_combo(config_plan.get('roles', [])))}"
        )
    role_function_types = normalize_role_function_types(plan.get("role_function_types"))
    type_order = normalize_type_order(plan.get("type_order"), role_function_types)
    row = {
        "dataset_idx": dataset_idx,
        "subject": subject,
        "planner_mode": plan.get("planner_mode"),
        "planner_granularity": plan.get("planner_granularity"),
        "planner_llm_name": plan.get("planner_llm_name"),
        "allow_role_repeat": plan.get("allow_role_repeat"),
        "needs_critic": plan.get("needs_critic"),
        "question": task_text,
        "role_function_types": json.dumps(role_function_types, ensure_ascii=False),
        "type_order": "|".join(type_order),
        "recommended_combos": " ; ".join(combo_strings),
        "config_role_orders": " ; ".join(config_plan_strings),
    }
    for role in ROLE_NAMES:
        row[f"score_{role}"] = role_scores.get(role, 0.0)
    for agent_num in range(2, 7):
        roles = orders.get(str(agent_num), [])
        row[f"order_{agent_num}"] = "|".join(roles)
        row[f"order_{agent_num}_has_critic"] = verifier in roles
        row[f"order_{agent_num}_unique_roles"] = len(set(roles))
    return row


def role_plan_audit_fieldnames() -> List[str]:
    fields = [
        "dataset_idx",
        "subject",
        "planner_mode",
        "planner_granularity",
        "planner_llm_name",
        "allow_role_repeat",
        "needs_critic",
        "question",
        "role_function_types",
        "type_order",
        "recommended_combos",
        "config_role_orders",
    ]
    fields.extend(f"score_{role}" for role in ROLE_NAMES)
    for agent_num in range(2, 7):
        fields.extend([
            f"order_{agent_num}",
            f"order_{agent_num}_has_critic",
            f"order_{agent_num}_unique_roles",
        ])
    return fields


def clamp_score(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def normalize_role_scores(raw_scores: Optional[dict]) -> Dict[str, float]:
    raw_scores = raw_scores or {}
    normalized = {role: clamp_score(raw_scores.get(role, 0.0)) for role in ROLE_NAMES}
    for raw_role, value in raw_scores.items():
        mapped_role = ROLE_ALIASES.get(str(raw_role).strip())
        if mapped_role in normalized:
            normalized[mapped_role] = max(normalized[mapped_role], clamp_score(value))
    return normalized


def normalize_role_probabilities(
    role_scores: Dict[str, float],
    exploration_eps: float,
    min_prob: float,
) -> Dict[str, float]:
    if not ROLE_NAMES:
        return {}
    eps = max(0.0, min(1.0, float(exploration_eps)))
    floor = max(0.0, min(float(min_prob), 1.0 / len(ROLE_NAMES)))
    values = [max(0.0, float(role_scores.get(role, 0.0))) for role in ROLE_NAMES]
    total = sum(values)
    if total <= 0.0:
        base_probs = [1.0 / len(ROLE_NAMES) for _ in ROLE_NAMES]
    else:
        base_probs = [value / total for value in values]
    if floor > 0.0 and floor * len(ROLE_NAMES) < 1.0:
        remaining_mass = 1.0 - floor * len(ROLE_NAMES)
        base_probs = [floor + remaining_mass * prob for prob in base_probs]
    uniform = 1.0 / len(ROLE_NAMES)
    return {
        role: (1.0 - eps) * prob + eps * uniform
        for role, prob in zip(ROLE_NAMES, base_probs)
    }


def is_meta_role(role_name: str) -> bool:
    lowered = role_name.lower()
    return any(keyword in lowered for keyword in META_ROLE_KEYWORDS)


def get_role_embedding_matrix():
    global ROLE_EMBEDDING_CACHE
    if ROLE_EMBEDDING_CACHE is None:
        role_texts = [f"{role}: {ROLE_DESCRIPTION[role].strip()}" for role in ROLE_NAMES]
        embeddings = [get_sentence_embedding(text) for text in role_texts]
        ROLE_EMBEDDING_CACHE = (
            list(ROLE_NAMES),
            torch.tensor(np.asarray(embeddings), dtype=torch.float32),
        )
    return ROLE_EMBEDDING_CACHE


def compute_task_role_logits(task_text: str, temperature: float = 0.8, meta_bias: float = 0.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    role_names, role_matrix = get_role_embedding_matrix()
    task_embedding = torch.tensor(get_sentence_embedding(task_text), dtype=torch.float32)
    role_matrix = F.normalize(role_matrix, dim=-1)
    task_embedding = F.normalize(task_embedding, dim=-1)
    logits = torch.matmul(role_matrix, task_embedding) / temperature
    if meta_bias:
        meta_bonus = torch.tensor(
            [meta_bias if is_meta_role(role_name) else 0.0 for role_name in role_names],
            dtype=torch.float32,
        )
        logits = logits + meta_bonus
    return role_names, logits


def summarize_role_prior(task_text: str, temperature: float = 0.8, meta_bias: float = 0.0) -> Dict[str, dict]:
    role_names, logits = compute_task_role_logits(
        task_text,
        temperature=temperature,
        meta_bias=meta_bias,
    )
    probs = torch.softmax(logits, dim=0)
    return {
        role: {
            "logit": float(logit),
            "prob": float(prob),
            "is_meta_role": is_meta_role(role),
        }
        for role, logit, prob in zip(role_names, logits.cpu().tolist(), probs.cpu().tolist())
    }


def sample_random_roles(agent_num: int, rng=None, return_metadata: bool = False, allow_repeat: bool = True):
    rng = rng or random
    if not ROLE_NAMES:
        raise ValueError("No roles available for random sampling.")
    if allow_repeat:
        selected_indices = [rng.randrange(len(ROLE_NAMES)) for _ in range(agent_num)]
        strategy_name = "random"
    else:
        if agent_num > len(ROLE_NAMES):
            raise ValueError("agent_num cannot exceed number of roles when allow_repeat=False")
        selected_indices = rng.sample(range(len(ROLE_NAMES)), k=agent_num)
        strategy_name = "random_no_repeat"
    roles = [ROLE_NAMES[idx] for idx in selected_indices]
    if not return_metadata:
        return roles
    uniform_prob = 1.0 / len(ROLE_NAMES)
    return roles, {
        "strategy": strategy_name,
        "selected_roles": roles,
        "selected_indices": selected_indices,
        "final_probs": [uniform_prob] * len(ROLE_NAMES),
        "allow_repeat": bool(allow_repeat),
    }


def sanitize_function_type(raw_type: Optional[str]) -> str:
    value = str(raw_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    value = re.sub(r"[^a-z0-9_]+", "", value)
    return value or "general_solver"


def normalize_role_function_types(raw_types: Optional[dict]) -> Dict[str, str]:
    raw_types = raw_types or {}
    normalized = dict(DEFAULT_ROLE_FUNCTION_TYPES)
    for raw_role, raw_type in raw_types.items():
        role = str(raw_role).strip()
        role = ROLE_ALIASES.get(role, role)
        if role in normalized:
            normalized[role] = sanitize_function_type(raw_type)
    return normalized


def normalize_type_order(raw_order: Optional[Iterable[str]], role_function_types: Dict[str, str]) -> List[str]:
    order = []
    for raw_type in raw_order or []:
        type_name = sanitize_function_type(raw_type)
        if type_name and type_name not in order:
            order.append(type_name)
    for type_name in DEFAULT_TYPE_ORDER:
        if type_name not in order:
            order.append(type_name)
    for type_name in role_function_types.values():
        if type_name not in order:
            order.append(type_name)
    return order


def strip_json_fence(raw: str) -> str:
    text = str(raw).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text.strip()).strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else text


def sanitize_combo(raw_roles: Iterable[str]) -> List[str]:
    roles = []
    for role in raw_roles or []:
        role = str(role).strip()
        role = ROLE_ALIASES.get(role, role)
        if role in ROLE_DESCRIPTION:
            roles.append(role)
    return roles


def sanitize_role_orders(raw_orders: Optional[dict]) -> Dict[str, List[str]]:
    orders = {}
    raw_orders = raw_orders or {}
    for agent_num in range(2, 7):
        key = str(agent_num)
        roles = sanitize_combo(raw_orders.get(key, []))
        if roles:
            orders[key] = roles[:agent_num]
    return orders


def ranked_roles_from_scores(role_scores: Dict[str, float]) -> List[str]:
    return [
        role for role, _ in sorted(
            role_scores.items(),
            key=lambda item: (-item[1], ROLE_NAMES.index(item[0])),
        )
    ]


def heuristic_role_plan(task_text: str, dataset_idx: int, subject: Optional[str] = None) -> dict:
    role_prior = summarize_role_prior(task_text, temperature=0.8, meta_bias=0.0)
    role_scores = {role: float(role_prior[role]["prob"]) for role in ROLE_NAMES}
    ranked = ranked_roles_from_scores(role_scores)
    verifier = verifier_role_name()
    role_orders_by_agent_num = build_role_orders_by_agent_num(
        [
            fit_roles(ranked[:2] + [verifier], 3, role_scores, allow_repeat=False),
            fit_roles(ranked[:3], 3, role_scores, allow_repeat=False),
        ],
        role_scores,
    )
    combos = [
        {
            "name": "semantic_top2_plus_critic",
            "roles": role_orders_by_agent_num["3"],
            "confidence": 0.45,
            "rationale": "Embedding prior with an explicit verifier fallback.",
        },
        {
            "name": "semantic_top3",
            "roles": fit_roles(ranked[:3], 3, role_scores, allow_repeat=False),
            "confidence": 0.35,
            "rationale": "Top semantic roles from task-role embedding similarity.",
        },
    ]
    return {
        "dataset_idx": dataset_idx,
        "subject": subject,
        "planner_mode": "heuristic",
        "planner_granularity": "task_role_prior",
        "allow_role_repeat": False,
        "role_scores": role_scores,
        "role_function_types": dict(DEFAULT_ROLE_FUNCTION_TYPES),
        "type_order": list(DEFAULT_TYPE_ORDER),
        "needs_critic": bool(verifier),
        "recommended_combos": combos,
        "role_orders_by_agent_num": role_orders_by_agent_num,
        "raw_response": None,
    }


def heuristic_config_role_plan(task_text: str, dataset_idx: int, subject: Optional[str], configs: List[Tuple[str, int]]) -> dict:
    plan = heuristic_role_plan(task_text, dataset_idx, subject=subject)
    orders = effective_role_orders(plan)
    config_role_plans = {}
    for mode, agent_num in configs:
        key = config_key(mode, agent_num)
        config_role_plans[key] = {
            "mode": mode,
            "agent_num": agent_num,
            "roles": orders[str(agent_num)],
            "confidence": 0.35,
            "rationale": "Heuristic fallback reused by config.",
            "allow_role_repeat": False,
            "raw_response": None,
        }
    plan["planner_granularity"] = "task_config"
    plan["config_role_plans"] = config_role_plans
    return plan


def planner_prompt(task_text: str, subject: Optional[str], allow_repeat: bool) -> List[dict]:
    role_lines = "\n".join(
        f"- {role}: {description.strip()}" for role, description in ROLE_DESCRIPTION.items()
    )
    repeat_instruction = (
        "The same role may appear multiple times in a role order. Do not force all roles to be unique; "
        "repeat a role when multiple agents with the same function would be useful."
        if allow_repeat else
        "Use unique roles whenever possible. Repetition is only allowed if agent_num exceeds the number of roles."
    )
    system = (
        f"You are a role planner for a multi-agent {TASK_TYPE_DESCRIPTION} graph. "
        "You only decide useful agent roles; you must not answer the question."
    )
    score_schema = json.dumps(role_score_schema(), ensure_ascii=False)
    user = f"""
Question subject: {subject or "unknown"}

Question:
{task_text}

Available roles:
{role_lines}

Return strict JSON with this schema:
{{
  "role_scores": {score_schema},
  "needs_critic": true,
  "recommended_combos": [
    {{"name": "top1", "roles": ["role1", "role2"], "confidence": 0.0, "rationale": "short reason"}},
    {{"name": "top2", "roles": ["role1", "role2", "role3"], "confidence": 0.0, "rationale": "short reason"}},
    {{"name": "top3", "roles": ["role1", "role2", "role3", "role4"], "confidence": 0.0, "rationale": "short reason"}},
    {{"name": "top4", "roles": ["role1", "role2", "role3"], "confidence": 0.0, "rationale": "short reason"}}
  ],
  "role_orders_by_agent_num": {{
    "2": ["role_for_node_0", "role_for_node_1"],
    "3": ["role_for_node_0", "role_for_node_1", "role_for_node_2"],
    "4": ["role_for_node_0", "role_for_node_1", "role_for_node_2", "role_for_node_3"],
    "5": ["role_for_node_0", "role_for_node_1", "role_for_node_2", "role_for_node_3", "role_for_node_4"],
    "6": ["role_for_node_0", "role_for_node_1", "role_for_node_2", "role_for_node_3", "role_for_node_4", "role_for_node_5"]
  }}
}}

Guidelines:
- Do not solve the question and do not mention the correct answer.
- Include evaluator or verifier roles when the task has traps, ambiguity, option comparison, tests, or fragile reasoning.
- Return diverse combos, not just domain experts. Include at least one reasoning/checking combo.
- Role names must exactly match the available role names.
- {repeat_instruction}
- Scores must be between 0 and 1.
- Keep each combo between 2 and 5 roles.
- role_orders_by_agent_num is the preferred node-index order. Node 0 is the first/source position in Chain and the hub in Star. For FullConnected/Mesh, use a sensible reasoning order.
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def role_prior_prompt(task_text: str, subject: Optional[str]) -> List[dict]:
    role_lines = "\n".join(
        f"- {role}: {description.strip()}" for role, description in ROLE_DESCRIPTION.items()
    )
    function_types = ", ".join(DEFAULT_TYPE_ORDER)
    system = (
        f"You are a lightweight role-prior estimator for a multi-agent {TASK_TYPE_DESCRIPTION} graph. "
        "You score which roles are useful and define a functional ordering; you must not answer the question."
    )
    score_schema = json.dumps(role_score_schema(), ensure_ascii=False)
    function_type_schema = json.dumps(role_function_type_schema(), ensure_ascii=False)
    type_order_schema = json.dumps(DEFAULT_TYPE_ORDER, ensure_ascii=False)
    user = f"""
Question subject: {subject or "unknown"}

Question:
{task_text}

Available roles:
{role_lines}

Available function types:
{function_types}

Return strict JSON with this schema:
{{
  "role_scores": {score_schema},
  "role_function_types": {function_type_schema},
  "type_order": {type_order_schema},
  "needs_critic": true,
  "rationale": "short reason"
}}

Guidelines:
- Do not solve the question and do not mention the correct answer.
- role_scores must sum to exactly 1.0 across all available roles.
- Score each role by its expected functional contribution to final answer accuracy and stability, not by surface semantic relevance alone.
- Consider marginal utility: domain knowledge, formal calculation, background context, general synthesis, and error checking can all improve the final answer.
- Do not use one-hot or near-one-hot scores unless all other roles would clearly add no value.
- Do not give verifier/checker roles 0.0 merely because they are not domain-relevant; assign a small probability when checking assumptions, tests, options, or traps can help.
- Use 0.0 only when a role is genuinely harmful or completely useless for this question.
- role_function_types maps each role to exactly one function type.
- type_order is the causal reasoning order from early evidence gathering to late verification/aggregation.
- Use only available role names. Prefer the listed function types unless a clearer short type name is necessary.
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def llm_task_role_prior(args, task_text: str, dataset_idx: int, subject: Optional[str]) -> dict:
    from mas_framework.llm.gpt_chat import achat

    model_name = args.planner_llm_name or args.llm_name
    allow_repeat = not args.disallow_llm_role_repeat
    raw = await achat(
        model=model_name,
        msg=role_prior_prompt(task_text, subject),
        max_tokens=args.planner_max_tokens,
        temperature=args.planner_temperature,
    )
    try:
        payload = json.loads(strip_json_fence(raw))
    except json.JSONDecodeError:
        fallback = heuristic_role_plan(task_text, dataset_idx, subject=subject)
        fallback["planner_mode"] = "llm_parse_failed_fallback"
        fallback["raw_response"] = raw
        return fallback

    role_scores = normalize_role_scores(payload.get("role_scores"))
    role_function_types = normalize_role_function_types(payload.get("role_function_types"))
    type_order = normalize_type_order(payload.get("type_order"), role_function_types)
    role_orders_by_agent_num = build_role_orders_by_agent_num(
        [[role for role in ROLE_NAMES if role_scores.get(role, 0.0) > 0.0]],
        role_scores,
    )
    return {
        "dataset_idx": dataset_idx,
        "subject": subject,
        "planner_mode": "llm",
        "planner_granularity": "task_role_prior",
        "planner_llm_name": model_name,
        "allow_role_repeat": allow_repeat,
        "fixed_layered_for_llm": not args.keep_random_layered_for_llm,
        "role_scores": role_scores,
        "role_function_types": role_function_types,
        "type_order": type_order,
        "needs_critic": bool(payload.get("needs_critic", role_scores.get(verifier_role_name(), 0.0) > 0.0)),
        "recommended_combos": [],
        "role_orders_by_agent_num": role_orders_by_agent_num,
        "raw_response": raw,
        "rationale": str(payload.get("rationale", ""))[:500],
    }


async def llm_role_plan(args, task_text: str, dataset_idx: int, subject: Optional[str]) -> dict:
    from mas_framework.llm.gpt_chat import achat

    model_name = args.planner_llm_name or args.llm_name
    allow_repeat = not args.disallow_llm_role_repeat
    raw = await achat(
        model=model_name,
        msg=planner_prompt(task_text, subject, allow_repeat=allow_repeat),
        max_tokens=args.planner_max_tokens,
        temperature=args.planner_temperature,
    )
    try:
        payload = json.loads(strip_json_fence(raw))
    except json.JSONDecodeError:
        fallback = heuristic_role_plan(task_text, dataset_idx, subject=subject)
        fallback["planner_mode"] = "llm_parse_failed_fallback"
        fallback["raw_response"] = raw
        return fallback

    role_scores = normalize_role_scores(payload.get("role_scores"))
    combos = []
    for idx, combo in enumerate(payload.get("recommended_combos", [])):
        roles = sanitize_combo(combo.get("roles", []))
        if len(roles) < 2:
            continue
        combos.append({
            "name": str(combo.get("name", f"llm_combo_{idx}")),
            "roles": roles[:5],
            "confidence": clamp_score(combo.get("confidence", 0.0)),
            "rationale": str(combo.get("rationale", ""))[:300],
        })
    role_orders_by_agent_num = sanitize_role_orders(payload.get("role_orders_by_agent_num"))
    if not combos:
        ranked = ranked_roles_from_scores(role_scores)
        combos.append({
            "name": "llm_scores_fallback",
            "roles": fit_roles(ranked[:3], 3, role_scores, allow_repeat=allow_repeat),
            "confidence": 0.25,
            "rationale": "Fallback from role scores because no valid combo was returned.",
        })
    if not role_orders_by_agent_num:
        role_orders_by_agent_num = build_role_orders_by_agent_num(
            [combo["roles"] for combo in combos],
            role_scores,
        )
    return {
        "dataset_idx": dataset_idx,
        "subject": subject,
        "planner_mode": "llm",
        "planner_granularity": "task_size",
        "planner_llm_name": model_name,
        "allow_role_repeat": allow_repeat,
        "fixed_layered_for_llm": not args.keep_random_layered_for_llm,
        "role_scores": role_scores,
        "needs_critic": bool(payload.get("needs_critic", True)),
        "recommended_combos": combos,
        "role_orders_by_agent_num": role_orders_by_agent_num,
        "raw_response": raw,
    }


def config_planner_prompt(
    task_text: str,
    subject: Optional[str],
    mode: str,
    agent_num: int,
    allow_repeat: bool,
    fixed_layered: bool,
) -> List[dict]:
    role_lines = "\n".join(
        f"- {role}: {description.strip()}" for role, description in ROLE_DESCRIPTION.items()
    )
    repeat_instruction = (
        "Roles may repeat across node indices. Do not force diversity: if two agents should both act as "
        "the same useful role, return that repeated role explicitly."
        if allow_repeat else
        "Use unique roles whenever possible. Only repeat a role if no valid unique role remains."
    )
    role_placeholders = ", ".join(f'"role_for_node_{idx}"' for idx in range(agent_num))
    system = (
        f"You are a topology-aware role planner for a multi-agent {TASK_TYPE_DESCRIPTION} graph. "
        "You only decide which role each node should use; you must not solve the question."
    )
    score_schema = json.dumps(role_score_schema(), ensure_ascii=False)
    user = f"""
Question subject: {subject or "unknown"}

Question:
{task_text}

Topology config:
- mode: {mode}
- agent_num: {agent_num}
- node placement: {topology_position_note(mode, fixed_layered=fixed_layered, agent_num=agent_num)}

Available roles:
{role_lines}

Return strict JSON with this schema:
{{
  "roles": [{role_placeholders}],
  "role_scores": {score_schema},
  "confidence": 0.0,
  "rationale": "short reason"
}}

Guidelines:
- Return exactly {agent_num} roles in node-index order for this topology config.
- Role names must exactly match the available role names.
- {repeat_instruction}
- Do not answer the question and do not mention the correct answer.
- Prefer roles that help solve or verify this specific question, not just roles with similar domain words.
- For Chain, earlier node indices should produce useful initial reasoning and later nodes can refine/check.
- For Star, node 0 is the hub; place the role that should aggregate or coordinate there.
- For Layered, the original implementation randomly assigns layer membership, so use node-index order as a weak placement signal.
- For FullConnected and Mesh, use a sensible reasoning/checking order even though positions are less constrained.
- Scores must be between 0 and 1.
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def aggregate_role_scores(score_maps: Iterable[dict]) -> Dict[str, float]:
    totals = {role: 0.0 for role in ROLE_NAMES}
    count = 0
    for score_map in score_maps:
        normalized = normalize_role_scores(score_map)
        for role in ROLE_NAMES:
            totals[role] += normalized.get(role, 0.0)
        count += 1
    if count == 0:
        return {role: 0.0 for role in ROLE_NAMES}
    return {role: clamp_score(totals[role] / count) for role in ROLE_NAMES}


async def llm_config_role_plan(
    args,
    task_text: str,
    dataset_idx: int,
    subject: Optional[str],
    mode: str,
    agent_num: int,
) -> Tuple[str, dict, Dict[str, float]]:
    from mas_framework.llm.gpt_chat import achat

    model_name = args.planner_llm_name or args.llm_name
    allow_repeat = not args.disallow_llm_role_repeat
    raw = await achat(
        model=model_name,
        msg=config_planner_prompt(
            task_text,
            subject,
            mode,
            agent_num,
            allow_repeat=allow_repeat,
            fixed_layered=(mode == "Layered" and not args.keep_random_layered_for_llm),
        ),
        max_tokens=args.planner_max_tokens,
        temperature=args.planner_temperature,
    )
    key = config_key(mode, agent_num)
    try:
        payload = json.loads(strip_json_fence(raw))
    except json.JSONDecodeError:
        fallback = heuristic_config_role_plan(task_text, dataset_idx, subject, [(mode, agent_num)])
        config_plan = fallback["config_role_plans"][key]
        config_plan.update({
            "planner_mode": "llm_parse_failed_fallback",
            "allow_role_repeat": False,
            "raw_response": raw,
        })
        return key, config_plan, normalize_role_scores(fallback.get("role_scores"))

    role_scores = normalize_role_scores(payload.get("role_scores"))
    roles = fit_roles(
        sanitize_combo(payload.get("roles", [])),
        agent_num,
        role_scores,
        allow_repeat=allow_repeat,
    )
    config_plan = {
        "mode": mode,
        "agent_num": agent_num,
        "roles": roles,
        "confidence": clamp_score(payload.get("confidence", 0.0)),
        "rationale": str(payload.get("rationale", ""))[:300],
        "planner_mode": "llm",
        "planner_llm_name": model_name,
        "allow_role_repeat": allow_repeat,
        "raw_response": raw,
    }
    return key, config_plan, role_scores


async def llm_task_config_role_plan(
    args,
    task_text: str,
    dataset_idx: int,
    subject: Optional[str],
    configs: List[Tuple[str, int]],
) -> dict:
    model_name = args.planner_llm_name or args.llm_name
    allow_repeat = not args.disallow_llm_role_repeat
    semaphore = asyncio.Semaphore(max(1, int(args.planner_concurrency)))

    async def bounded_config_plan(mode: str, agent_num: int):
        async with semaphore:
            return await llm_config_role_plan(args, task_text, dataset_idx, subject, mode, agent_num)

    results = await asyncio.gather(
        *[bounded_config_plan(mode, agent_num) for mode, agent_num in configs]
    )
    config_role_plans = {key: config_plan for key, config_plan, _ in results}
    role_scores = aggregate_role_scores(score_map for _, _, score_map in results)
    recommended_combos = []
    seen_combo_names = set()
    for key, config_plan, _ in results:
        if key in seen_combo_names:
            continue
        seen_combo_names.add(key)
        recommended_combos.append({
            "name": f"config_{key.replace(':', '_')}",
            "roles": config_plan["roles"],
            "confidence": config_plan.get("confidence", 0.0),
            "rationale": config_plan.get("rationale", ""),
        })
        if len(recommended_combos) >= 4:
            break

    role_orders_by_agent_num = {}
    for _, config_plan, _ in results:
        key = str(config_plan["agent_num"])
        if key in role_orders_by_agent_num:
            continue
        role_orders_by_agent_num[key] = fit_roles(
            config_plan.get("roles", []),
            config_plan["agent_num"],
            role_scores,
            allow_repeat=bool(config_plan.get("allow_role_repeat", allow_repeat)),
        )
    for agent_num in range(2, 7):
        key = str(agent_num)
        if key not in role_orders_by_agent_num:
            role_orders_by_agent_num[key] = fit_roles(
                ranked_roles_from_scores(role_scores),
                agent_num,
                role_scores,
                allow_repeat=allow_repeat,
            )

    return {
        "dataset_idx": dataset_idx,
        "subject": subject,
        "planner_mode": "llm",
        "planner_granularity": "task_config",
        "planner_llm_name": model_name,
        "allow_role_repeat": allow_repeat,
        "role_scores": role_scores,
        "needs_critic": any(verifier_role_name() in plan.get("roles", []) for plan in config_role_plans.values()),
        "recommended_combos": recommended_combos,
        "role_orders_by_agent_num": role_orders_by_agent_num,
        "config_role_plans": config_role_plans,
        "num_config_plans": len(config_role_plans),
        "raw_response": None,
    }


def unique_configs(configs: Iterable[Tuple[str, int]]) -> List[Tuple[str, int]]:
    unique = []
    seen = set()
    for mode, agent_num in configs:
        key = config_key(mode, agent_num)
        if key in seen:
            continue
        seen.add(key)
        unique.append((mode, agent_num))
    return unique


def configs_for_role_planning(args, dataset_idx: int) -> List[Tuple[str, int]]:
    if args.config_source != "budgeted":
        return select_original_configs(args, dataset_idx)

    configs = []
    quota_specs = [
        (args.sparse_configs, args.sparse_per_task),
        (args.medium_configs, args.medium_per_task),
        (args.dense_configs, args.dense_per_task),
    ]
    for raw_configs, quota in quota_specs:
        config_list = parse_config_list(raw_configs)
        for quota_idx in range(max(0, int(quota))):
            configs.append(config_list[quota_idx % len(config_list)])
    return unique_configs(configs)


def role_plan_matches_request(args, dataset_idx: int, plan: dict) -> bool:
    if plan.get("planner_granularity", "task_size") != args.planner_granularity:
        return False
    if plan.get("planner_mode") == "llm" and "allow_role_repeat" in plan:
        if bool(plan.get("allow_role_repeat")) != (not args.disallow_llm_role_repeat):
            return False
    if plan.get("planner_mode") == "llm" and args.planner_granularity in {"task_role_prior", "task_config"}:
        if "fixed_layered_for_llm" not in plan:
            return False
        if bool(plan.get("fixed_layered_for_llm")) == bool(args.keep_random_layered_for_llm):
            return False
    if args.planner_granularity == "task_role_prior":
        return bool(plan.get("role_scores")) and bool(plan.get("role_function_types")) and bool(plan.get("type_order"))
    if args.planner_granularity != "task_config":
        return True
    config_plans = plan.get("config_role_plans") or {}
    required_keys = {config_key(mode, agent_num) for mode, agent_num in configs_for_role_planning(args, dataset_idx)}
    return required_keys.issubset(set(config_plans.keys()))


async def get_role_plan(
    args,
    task_text: str,
    dataset_idx: int,
    subject: Optional[str],
    cache: Dict[str, dict],
    materialized_cache_keys: Optional[set] = None,
) -> dict:
    cache_key = str(dataset_idx)
    cached_plan = cache.get(cache_key)
    if cached_plan and role_plan_matches_request(args, dataset_idx, cached_plan):
        if materialized_cache_keys is not None and cache_key not in materialized_cache_keys:
            append_jsonl(cached_plan, args.planner_cache_file)
            materialized_cache_keys.add(cache_key)
        return cached_plan
    if args.planner_mode == "cache_only":
        raise KeyError(
            f"No cached role plan matching planner_granularity={args.planner_granularity} "
            f"and current configs for dataset_idx={dataset_idx}"
        )
    configs = configs_for_role_planning(args, dataset_idx) if args.planner_granularity == "task_config" else None
    if args.planner_mode == "llm":
        if args.planner_granularity == "task_role_prior":
            plan = await llm_task_role_prior(args, task_text, dataset_idx, subject)
        elif args.planner_granularity == "task_config":
            plan = await llm_task_config_role_plan(args, task_text, dataset_idx, subject, configs)
        else:
            plan = await llm_role_plan(args, task_text, dataset_idx, subject)
    else:
        if args.planner_granularity == "task_config":
            plan = heuristic_config_role_plan(task_text, dataset_idx, subject=subject, configs=configs)
        else:
            plan = heuristic_role_plan(task_text, dataset_idx, subject=subject)
    append_jsonl(plan, args.planner_cache_file)
    if materialized_cache_keys is not None:
        materialized_cache_keys.add(cache_key)
    cache[cache_key] = plan
    return plan


def fit_roles(base_roles: Iterable[str], agent_num: int, role_scores: Dict[str, float], allow_repeat: bool) -> List[str]:
    roles = []
    for role in base_roles:
        if role not in ROLE_DESCRIPTION:
            continue
        if allow_repeat or role not in roles:
            roles.append(role)
    ranked = ranked_roles_from_scores(role_scores)
    for role in ranked + ROLE_NAMES:
        if len(roles) >= agent_num:
            break
        if allow_repeat or role not in roles:
            roles.append(role)
    if not roles:
        roles = [ROLE_NAMES[0]]
    while len(roles) < agent_num:
        roles.append(roles[len(roles) % len(roles)])
    return roles[:agent_num]


def build_role_orders_by_agent_num(base_combos: Iterable[Iterable[str]], role_scores: Dict[str, float]) -> Dict[str, List[str]]:
    base_roles = []
    for combo in base_combos:
        for role in combo:
            role = ROLE_ALIASES.get(str(role).strip(), str(role).strip())
            if role in ROLE_DESCRIPTION and role not in base_roles:
                base_roles.append(role)
    if not base_roles:
        base_roles = ranked_roles_from_scores(role_scores)
    return {
        str(agent_num): fit_roles(base_roles, agent_num, role_scores, allow_repeat=False)
        for agent_num in range(2, 7)
    }


def generic_template_roles(dataset_idx: int, candidate_idx: int, agent_num: int, role_scores: Dict[str, float]) -> Tuple[str, List[str]]:
    template_name, template_roles = GENERIC_TEMPLATES[(dataset_idx + candidate_idx) % len(GENERIC_TEMPLATES)]
    return template_name, fit_roles(template_roles, agent_num, role_scores, allow_repeat=False)


def llm_combo_roles(plan: dict, combo_index: int, agent_num: int) -> Tuple[str, List[str]]:
    role_scores = normalize_role_scores(plan.get("role_scores"))
    allow_repeat = bool(plan.get("allow_role_repeat", False))
    combos = plan.get("recommended_combos", [])
    if combo_index < len(combos):
        combo = combos[combo_index]
        return str(combo.get("name", f"llm_top{combo_index + 1}")), fit_roles(
            combo.get("roles", []),
            agent_num,
            role_scores,
            allow_repeat=allow_repeat,
        )
    ranked = ranked_roles_from_scores(role_scores)
    return f"llm_top{combo_index + 1}_fallback", fit_roles(
        ranked[:agent_num],
        agent_num,
        role_scores,
        allow_repeat=allow_repeat,
    )


def llm_sample_roles(plan: dict, candidate_idx: int, agent_num: int) -> Tuple[str, List[str]]:
    combos = plan.get("recommended_combos", [])
    if combos:
        combo_index = candidate_idx % len(combos)
        return llm_combo_roles(plan, combo_index, agent_num)
    return llm_combo_roles(plan, 0, agent_num)


def llm_size_roles(plan: dict, agent_num: int) -> Tuple[str, List[str]]:
    role_orders = sanitize_role_orders(plan.get("role_orders_by_agent_num"))
    role_scores = normalize_role_scores(plan.get("role_scores"))
    allow_repeat = bool(plan.get("allow_role_repeat", False))
    key = str(agent_num)
    if key in role_orders:
        return f"llm_order_{key}", fit_roles(role_orders[key], agent_num, role_scores, allow_repeat=allow_repeat)
    combos = plan.get("recommended_combos", [])
    if combos:
        selected = combos[0].get("roles", [])
        return "llm_order_fallback", fit_roles(selected, agent_num, role_scores, allow_repeat=allow_repeat)
    return "llm_order_fallback", fit_roles(
        ranked_roles_from_scores(role_scores),
        agent_num,
        role_scores,
        allow_repeat=allow_repeat,
    )


def llm_config_roles(plan: dict, mode: str, agent_num: int) -> Tuple[str, List[str]]:
    role_scores = normalize_role_scores(plan.get("role_scores"))
    config_plans = plan.get("config_role_plans") or {}
    key = config_key(mode, agent_num)
    config_plan = config_plans.get(key)
    if config_plan and config_plan.get("roles"):
        allow_repeat = bool(config_plan.get("allow_role_repeat", plan.get("allow_role_repeat", False)))
        return f"llm_config_{mode}_{agent_num}", fit_roles(
            config_plan.get("roles", []),
            agent_num,
            role_scores,
            allow_repeat=allow_repeat,
        )
    source_name, roles = llm_size_roles(plan, agent_num)
    return f"{source_name}_config_fallback", roles


def sample_roles_from_prior(
    plan: dict,
    agent_num: int,
    rng: random.Random,
    exploration_eps: float,
    min_prob: float,
    allow_repeat: bool = True,
) -> List[str]:
    role_scores = normalize_role_scores(plan.get("role_scores"))
    role_probs = normalize_role_probabilities(role_scores, exploration_eps, min_prob)
    weights = [role_probs[role] for role in ROLE_NAMES]
    if allow_repeat or agent_num > len(ROLE_NAMES):
        return rng.choices(ROLE_NAMES, weights=weights, k=agent_num)
    # weighted sampling without replacement: draw iteratively and remove chosen role
    pool = list(zip(ROLE_NAMES, weights))
    selected = []
    for _ in range(agent_num):
        names, w = zip(*pool)
        chosen = rng.choices(list(names), weights=list(w), k=1)[0]
        selected.append(chosen)
        pool = [(n, wt) for n, wt in pool if n != chosen]
    return selected


def reorder_roles_by_type(
    roles: List[str],
    plan: dict,
    mode: str,
    rng: random.Random,
) -> Tuple[List[str], List[str], List[int]]:
    role_function_types = normalize_role_function_types(plan.get("role_function_types"))
    type_order = normalize_type_order(plan.get("type_order"), role_function_types)
    type_rank = {type_name: rank for rank, type_name in enumerate(type_order)}
    typed_roles = [
        {
            "original_idx": idx,
            "role": role,
            "type": role_function_types.get(role, DEFAULT_ROLE_FUNCTION_TYPES.get(role, "general_solver")),
        }
        for idx, role in enumerate(roles)
    ]

    grouped = {}
    for item in typed_roles:
        grouped.setdefault(item["type"], []).append(item)
    for items in grouped.values():
        rng.shuffle(items)

    ordered = []
    for type_name in sorted(grouped.keys(), key=lambda value: (type_rank.get(value, 999), value)):
        ordered.extend(grouped[type_name])

    if mode == "Star" and ordered:
        verifier_idx = next(
            (
                idx for idx, item in enumerate(ordered)
                if item["type"] in {"verifier", "general_solver", "aggregator"}
            ),
            len(ordered) - 1,
        )
        hub_item = ordered.pop(verifier_idx)
        ordered.insert(0, hub_item)

    return (
        [item["role"] for item in ordered],
        [item["type"] for item in ordered],
        [item["original_idx"] for item in ordered],
    )


def llm_type_biased_sample_roles(
    plan: dict,
    mode: str,
    agent_num: int,
    rng: random.Random,
    exploration_eps: float,
    min_prob: float,
    allow_repeat: bool = True,
) -> Tuple[str, List[str], Dict[str, object]]:
    sampled_roles = sample_roles_from_prior(plan, agent_num, rng, exploration_eps, min_prob, allow_repeat=allow_repeat)
    ordered_roles, ordered_types, source_indices = reorder_roles_by_type(sampled_roles, plan, mode, rng)
    role_probs = normalize_role_probabilities(
        normalize_role_scores(plan.get("role_scores")),
        exploration_eps,
        min_prob,
    )
    return "llm_type_biased_sample", ordered_roles, {
        "sampled_roles_before_order": sampled_roles,
        "ordered_function_types": ordered_types,
        "source_sample_indices": source_indices,
        "role_probabilities": role_probs,
        "role_prior_mix_eps": exploration_eps,
        "role_prior_min_prob": min_prob,
        "type_order": normalize_type_order(
            plan.get("type_order"),
            normalize_role_function_types(plan.get("role_function_types")),
        ),
    }


def select_roles_for_policy(
    policy: str,
    plan: dict,
    dataset_idx: int,
    candidate_idx: int,
    mode: str,
    agent_num: int,
    rng: random.Random,
    allow_random_repeat: bool,
    role_prior_mix_eps: float,
    role_prior_min_prob: float,
    disallow_all_role_repeat: bool = False,
) -> Tuple[str, List[str], Dict[str, object]]:
    role_scores = normalize_role_scores(plan.get("role_scores"))
    if policy == "llm_type_biased_sample":
        allow_rep = (not disallow_all_role_repeat) or agent_num > len(ROLE_NAMES)
        source_name, roles, metadata = llm_type_biased_sample_roles(
            plan,
            mode,
            agent_num,
            rng,
            exploration_eps=role_prior_mix_eps,
            min_prob=role_prior_min_prob,
            allow_repeat=allow_rep,
        )
        return source_name, roles, metadata
    if policy == "llm_by_config":
        source_name, roles = llm_config_roles(plan, mode, agent_num)
        return source_name, roles, {}
    if policy == "llm_by_size":
        source_name, roles = llm_size_roles(plan, agent_num)
        return source_name, roles, {}
    if policy == "llm_top1":
        source_name, roles = llm_combo_roles(plan, 0, agent_num)
        return source_name, roles, {}
    if policy == "llm_top2":
        source_name, roles = llm_combo_roles(plan, 1, agent_num)
        return source_name, roles, {}
    if policy == "llm_top3":
        source_name, roles = llm_combo_roles(plan, 2, agent_num)
        return source_name, roles, {}
    if policy == "llm_top4":
        source_name, roles = llm_combo_roles(plan, 3, agent_num)
        return source_name, roles, {}
    if policy == "llm_sample":
        source_name, roles = llm_sample_roles(plan, candidate_idx, agent_num)
        return source_name, roles, {}
    if policy == "generic_template":
        source_name, roles = generic_template_roles(dataset_idx, candidate_idx, agent_num, role_scores)
        return source_name, roles, {}
    if policy == "random_no_repeat":
        roles = sample_random_roles(
            agent_num,
            rng=rng,
            allow_repeat=allow_random_repeat or agent_num > len(ROLE_NAMES),
        )
        return "random_repeat" if allow_random_repeat else "random_no_repeat", roles, {}
    if policy == "random_original":
        allow_rep = (not disallow_all_role_repeat) or agent_num > len(ROLE_NAMES)
        roles = sample_random_roles(agent_num, rng=rng, allow_repeat=allow_rep)
        return "random_original" if not disallow_all_role_repeat else "random_no_repeat", roles, {}
    if policy == "embedding_top":
        ranked = ranked_roles_from_scores(role_scores)
        return "embedding_top", fit_roles(ranked, agent_num, role_scores, allow_repeat=False), {}
    raise ValueError(f"Unknown role policy: {policy}")


def budget_label(mode: str, agent_num: int) -> str:
    if agent_num <= 3 and mode in {"Chain", "Star"}:
        return "sparse"
    if mode in {"FullConnected", "Mesh"} or agent_num >= 5:
        return "dense"
    return "medium"


def deterministic_layered_graph(agent_num: int, layer_num: int = 2) -> Tuple[List[List[int]], List[int]]:
    layers = []
    base = agent_num // layer_num
    rem = agent_num % layer_num
    for layer_idx in range(layer_num):
        size = base + (1 if layer_idx < rem else 0)
        layers.extend([layer_idx] * size)

    adj = [[0] * agent_num for _ in range(agent_num)]
    for src_idx in range(agent_num):
        for dst_idx in range(agent_num):
            if layers[dst_idx] == layers[src_idx] + 1:
                adj[src_idx][dst_idx] = 1
    return adj, layers


def should_fix_layered_positions(args, mode: str, role_policy: str) -> bool:
    return (
        mode == "Layered"
        and role_policy in {"llm_by_config", "llm_type_biased_sample"}
        and not args.keep_random_layered_for_llm
    )


def topology_position_note(mode: str, fixed_layered: bool = False, agent_num: Optional[int] = None) -> str:
    if mode == "Chain":
        return "roles are assigned to node indices 0..N-1 along the chain order"
    if mode == "Star":
        return "roles are assigned to node indices 0..N-1; node 0 is the star hub in the original topology"
    if mode == "Layered":
        if fixed_layered:
            if agent_num is not None:
                _, layers = deterministic_layered_graph(agent_num)
                return (
                    "roles are assigned to node indices 0..N-1 with deterministic Layered membership "
                    f"layers={layers}; edges go from layer k to layer k+1"
                )
            return (
                "roles are assigned to node indices 0..N-1 with deterministic Layered membership; "
                "earlier layer nodes feed later layer nodes"
            )
        return "roles are assigned to node indices 0..N-1; original Layered topology randomly assigns layer membership"
    if mode in {"FullConnected", "Mesh"}:
        return "roles are assigned to node indices 0..N-1; topology has no explicit source-to-sink role positions"
    return "roles are assigned to node indices 0..N-1"


def edge_count(flow) -> int:
    edge_index = getattr(flow, "edge_index", None)
    if edge_index is None:
        return 0
    return int(edge_index.shape[1])


def per_task_seed(global_seed: int, dataset_idx: int) -> int:
    """Deterministic per-task seed so skipping completed tasks doesn't shift other tasks' rng state."""
    return (global_seed ^ (int(dataset_idx) * 2654435761)) & 0xFFFFFFFF


def scan_completed_tasks(output_dir: str, adapter_name: str) -> Dict[int, set]:
    """Scan output_dir for saved .pt files and return {dataset_idx: set_of_candidate_idxs}."""
    completed: Dict[int, set] = {}
    if not os.path.isdir(output_dir):
        return completed
    prefix = f"{adapter_name}_roleaware_q"
    suffix = "_pref.pt"
    for fname in os.listdir(output_dir):
        if not (fname.startswith(prefix) and fname.endswith(suffix)):
            continue
        inner = fname[len(prefix): -len(suffix)]  # "{idx}_c{cidx}_{bool}"
        parts = inner.split("_c", 1)
        if len(parts) != 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        cidx_str = parts[1].split("_")[0]
        try:
            cidx = int(cidx_str)
        except ValueError:
            continue
        completed.setdefault(idx, set()).add(cidx)
    return completed


def load_planned_candidate_counts(candidate_plan_file: str) -> Dict[int, int]:
    """Parse candidate_plan.jsonl to get expected candidate count per dataset_idx."""
    counts: Dict[int, int] = {}
    if not os.path.exists(candidate_plan_file):
        return counts
    records = read_jsonl_by_key(candidate_plan_file, "dataset_idx")
    for key, record in records.items():
        try:
            counts[int(key)] = len(record.get("candidates", []))
        except (ValueError, TypeError):
            pass
    return counts


def build_completed_task_set(
        output_dir: str,
        adapter_name: str,
        candidate_plan_file: str,
        plan_only: bool,
        role_plan_only: bool,
) -> set:
    """Return the set of dataset_idx values that are fully complete and can be skipped."""
    if plan_only or role_plan_only:
        # For plan-only runs, completion is determined by candidate_plan.jsonl presence.
        planned = load_planned_candidate_counts(candidate_plan_file)
        return set(planned.keys())

    completed_candidates = scan_completed_tasks(output_dir, adapter_name)
    planned_counts = load_planned_candidate_counts(candidate_plan_file)

    completed = set()
    for idx, cands in completed_candidates.items():
        expected = planned_counts.get(idx, 0)
        if expected > 0 and len(cands) >= expected:
            completed.add(idx)
    return completed


def simulate_candidate_rng_consumption(
    rng: random.Random,
    role_source_name: str,
    roles: List[str],
    agent_num: int,
    role_function_types: Optional[Dict[str, str]] = None,
) -> None:
    """
    Advance `rng` by exactly the same number of rng.random() calls that were
    made when this candidate's roles were originally sampled.  Used by
    --resume_exact to replay the global rng state for completed tasks.

    Consumption by strategy:
      llm_type_biased_sample : agent_num (choices) + sum(len(g)-1 per type group) (shuffles)
      random_original / random_repeat / random_no_repeat : agent_num (choices or iterative choices)
      LLM-planned / embedding_top / generic_template     : 0
    """
    if role_source_name == "llm_type_biased_sample":
        # sample_roles_from_prior → rng.choices(ROLE_NAMES, k=agent_num)
        for _ in range(agent_num):
            rng.random()
        # reorder_roles_by_type → rng.shuffle(group) for each distinct type group
        eft = role_function_types if role_function_types is not None else DEFAULT_ROLE_FUNCTION_TYPES
        type_groups: Dict[str, int] = {}
        for role in roles:
            t = eft.get(role, DEFAULT_ROLE_FUNCTION_TYPES.get(role, "general_solver"))
            type_groups[t] = type_groups.get(t, 0) + 1
        for count in type_groups.values():
            for _ in range(count - 1):
                rng.random()
    elif role_source_name in ("random_original", "random_repeat", "random_no_repeat"):
        # rng.choices(k=agent_num) or iterative rng.choices(k=1) × agent_num — both = agent_num calls
        for _ in range(agent_num):
            rng.random()
    # llm_by_config / llm_top* / llm_sample / embedding_top / generic_template: no rng usage


def position_rng_for_exact_resume(
    args,
    task_indices: List,
    records_csv_path: str,
    role_plans_jsonl_path: str,
) -> Tuple[random.Random, Set[int]]:
    """
    Create the global rng and fast-forward it through every fully-completed
    task so it is positioned at exactly the same state it would be at in an
    uninterrupted run.

    Returns (positioned_rng, set_of_completed_dataset_idx).

    A task is "fully complete" when records.csv contains a row for every
    expected candidate (derived from candidate_plan.jsonl or the config list).
    Partially-completed tasks are treated as incomplete and will be re-run
    from the correct rng state.
    """
    # ── load records ──────────────────────────────────────────────────────
    task_candidates: Dict[int, List[dict]] = {}
    if os.path.exists(records_csv_path):
        with open(records_csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    idx = int(row["dataset_idx"])
                except (KeyError, ValueError):
                    continue
                task_candidates.setdefault(idx, []).append({
                    "candidate_idx": int(row.get("candidate_idx", 0)),
                    "role_source_name": row.get("role_source_name", ""),
                    "roles": [r for r in row.get("roles", "").split("|") if r],
                    "agent_num": int(row.get("agent_num", 0)),
                })

    # Deduplicate within each task (keep first occurrence per candidate_idx)
    for idx in task_candidates:
        seen: set = set()
        deduped: List[dict] = []
        for c in task_candidates[idx]:
            if c["candidate_idx"] not in seen:
                seen.add(c["candidate_idx"])
                deduped.append(c)
        task_candidates[idx] = sorted(deduped, key=lambda c: c["candidate_idx"])

    # ── load per-task role_function_types from role_plans.jsonl ───────────
    task_role_function_types: Dict[int, Dict[str, str]] = {}
    if os.path.exists(role_plans_jsonl_path):
        with open(role_plans_jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    idx = int(rec.get("dataset_idx", -1))
                    rft = rec.get("role_function_types")
                    if idx >= 0 and rft:
                        task_role_function_types[idx] = normalize_role_function_types(rft)
                except (json.JSONDecodeError, KeyError, ValueError):
                    pass

    # ── expected candidate count per task ─────────────────────────────────
    candidate_plan_file = os.path.join(os.path.dirname(records_csv_path), "candidate_plan.jsonl")
    expected_counts = load_planned_candidate_counts(candidate_plan_file)
    # Fallback: count configs from args
    fallback_count = len(parse_config_list(getattr(args, "configs", DEFAULT_ORIGINAL_CONFIGS)))

    # ── replay rng in task_indices order ──────────────────────────────────
    rng = random.Random(args.seed)
    completed: Set[int] = set()

    for raw_idx in task_indices:
        idx = int(raw_idx)
        candidates = task_candidates.get(idx, [])
        expected = expected_counts.get(idx, fallback_count)

        if len(candidates) < expected:
            # First incomplete task: rng is now correctly positioned
            break

        completed.add(idx)
        rft = task_role_function_types.get(idx)
        for cand in candidates:  # already sorted by candidate_idx
            simulate_candidate_rng_consumption(
                rng,
                cand["role_source_name"],
                cand["roles"],
                cand["agent_num"],
                role_function_types=rft,
            )

    return rng, completed


def candidate_quality(flow, metrics: dict) -> float:
    nodes = float(getattr(flow, "num_nodes", len(getattr(flow, "x", []))) or 0.0)
    edges = float(edge_count(flow))
    tokens = float(metrics.get("total_tokens", 0.0) or 0.0)
    return -(edges + 0.5 * nodes + 1e-4 * tokens)


async def run_with_semaphore(semaphore, coro):
    async with semaphore:
        return await coro


async def run_candidate_with_budget(semaphore, coro, budget: int):
    """Run one candidate execution under the concurrency semaphore.

    The optional wall-clock `budget` (seconds) is measured AFTER the semaphore is
    acquired so queued candidates are not penalised for waiting. On budget timeout
    the inner coroutine is cancelled and a normalized failed-execution dict with
    error=CandidateTimeout is returned, so the candidate is recorded as a failed
    candidate and the enclosing task/run proceeds instead of stalling. budget<=0
    preserves the original run_with_semaphore behaviour exactly.
    """
    async with semaphore:
        if budget and budget > 0:
            try:
                return await asyncio.wait_for(coro, timeout=budget)
            except asyncio.TimeoutError:
                return {
                    "raw_result": None,
                    "error": f"CandidateTimeout: exceeded candidate_max_time={budget}s",
                    "latency": float(budget),
                    "cost": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
        return await coro


def _failed_timeout_result(error: str, latency: float = 0.0) -> dict:
    return {
        "raw_result": None,
        "error": error,
        "latency": float(latency),
        "cost": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def result_indicates_timeout(result) -> bool:
    """True if an execution result reflects a REAL node/candidate timeout (not a
    normal wrong answer, other error, or a sibling-triggered TaskAborted skip).
    Used by --abort_task_on_timeout to decide whether a single candidate timeout
    should abandon the whole task."""
    if not isinstance(result, dict):
        return False
    if result.get("node_timeout"):
        return True
    err = str(result.get("error") or "")
    if err.startswith("TaskAborted"):
        return False
    return ("CandidateTimeout" in err) or ("TimeoutError" in err)


async def run_candidate_with_abort(semaphore, coro, budget: int, abort_event):
    """Like run_candidate_with_budget, but cooperates with a per-task abort_event.

    When abort_event is None this is identical to run_candidate_with_budget.
    When provided:
      * if the task is already aborted, the candidate is skipped immediately
        (no LLM calls) and recorded as a failed/timeout candidate;
      * if this candidate itself times out, it sets abort_event so siblings stop;
      * if a sibling sets abort_event while this candidate is in-flight, this
        candidate is cancelled promptly (freeing the backend) and recorded as a
        skipped/aborted candidate.
    All abandoned candidates still produce a result dict (is_correct will resolve
    to False), so every config of the task is saved as a failed graph marked with
    a Timeout/TaskAborted execution_error.
    """
    if abort_event is None:
        return await run_candidate_with_budget(semaphore, coro, budget)

    if abort_event.is_set():
        coro.close()
        return _failed_timeout_result("TaskAbortedTimeout: skipped before start")
    async with semaphore:
        if abort_event.is_set():
            coro.close()
            return _failed_timeout_result("TaskAbortedTimeout: skipped before start")
        inner = asyncio.wait_for(coro, timeout=budget) if (budget and budget > 0) else coro
        exec_task = asyncio.ensure_future(inner)
        abort_wait = asyncio.ensure_future(abort_event.wait())
        try:
            await asyncio.wait({exec_task, abort_wait}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            abort_wait.cancel()
        if exec_task.done():
            try:
                result = exec_task.result()
            except asyncio.TimeoutError:
                result = _failed_timeout_result(
                    f"CandidateTimeout: exceeded candidate_max_time={budget}s", latency=budget)
            except Exception as exc:  # pragma: no cover - defensive
                result = _failed_timeout_result(f"{type(exc).__name__}: {exc}")
            if result_indicates_timeout(result):
                abort_event.set()
            return result
        # A sibling aborted the task while this candidate was in-flight: cancel it.
        exec_task.cancel()
        try:
            await exec_task
        except BaseException:
            pass
        return _failed_timeout_result("TaskAbortedTimeout: cancelled mid-flight")


def normalize_execution_result(result):
    if isinstance(result, Exception):
        return {
            "raw_result": None,
            "error": f"{type(result).__name__}: {result}",
            "latency": 0.0,
            "cost": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    if not isinstance(result, dict):
        return {
            "raw_result": None,
            "error": None if result is None else f"InvalidResult: {type(result).__name__}",
            "latency": 0.0,
            "cost": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    return result


def repeat_correct_threshold(repeats: int, policy: str, explicit_threshold: Optional[int]) -> int:
    repeats = max(1, int(repeats))
    if explicit_threshold is not None:
        return max(0, min(int(explicit_threshold), repeats))
    if policy == "any":
        return 1
    if policy == "all":
        return repeats
    if policy == "majority":
        return repeats // 2 + 1
    return 1


def aggregate_repeated_executions(results, adapter, record, args) -> dict:
    normalized_results = [normalize_execution_result(result) for result in results]
    evaluations = [
        adapter.evaluate_answer(result.get("raw_result"), record)
        for result in normalized_results
    ]
    correct_count = sum(1 for evaluation in evaluations if evaluation.is_correct)
    repeat_count = len(normalized_results)
    policy = str(getattr(args, "correctness_policy", "single"))
    threshold = repeat_correct_threshold(
        repeat_count,
        policy,
        getattr(args, "min_correct_count", None),
    )
    if policy == "single" or repeat_count <= 1:
        selected_idx = 0
        is_correct = bool(evaluations[0].is_correct) if evaluations else False
    else:
        is_correct = correct_count >= threshold
        if is_correct:
            selected_idx = next(
                (idx for idx, evaluation in enumerate(evaluations) if evaluation.is_correct),
                0,
            )
        else:
            selected_idx = next(
                (idx for idx, evaluation in enumerate(evaluations) if not evaluation.is_correct),
                0,
            )

    selected_result = normalized_results[selected_idx] if normalized_results else normalize_execution_result(None)
    selected_eval = evaluations[selected_idx] if evaluations else adapter.evaluate_answer(None, record)
    answer_counts = Counter(str(evaluation.predicted_answer) for evaluation in evaluations)
    correct_sequence = [bool(evaluation.is_correct) for evaluation in evaluations]
    repeat_records = []
    for idx, (result, evaluation) in enumerate(zip(normalized_results, evaluations)):
        repeat_records.append({
            "repeat_idx": idx,
            "raw_result": result.get("raw_result"),
            "predicted_answer": evaluation.predicted_answer,
            "target_answer": evaluation.target_answer,
            "is_correct": bool(evaluation.is_correct),
            "cost": result.get("cost", 0.0),
            "prompt_tokens": result.get("prompt_tokens", 0),
            "completion_tokens": result.get("completion_tokens", 0),
            "total_tokens": result.get("total_tokens", 0),
            "latency": result.get("latency", 0.0),
            "error": result.get("error"),
        })

    cost_sum = sum(float(result.get("cost", 0.0) or 0.0) for result in normalized_results)
    prompt_sum = sum(int(result.get("prompt_tokens", 0) or 0) for result in normalized_results)
    completion_sum = sum(int(result.get("completion_tokens", 0) or 0) for result in normalized_results)
    total_tokens_sum = sum(int(result.get("total_tokens", 0) or 0) for result in normalized_results)
    latency_sum = sum(float(result.get("latency", 0.0) or 0.0) for result in normalized_results)
    divisor = max(repeat_count, 1)

    metrics = dict(selected_result)
    metrics.update({
        "cost": cost_sum / divisor,
        "prompt_tokens": int(round(prompt_sum / divisor)),
        "completion_tokens": int(round(completion_sum / divisor)),
        "total_tokens": int(round(total_tokens_sum / divisor)),
        "latency": latency_sum / divisor,
        "error": selected_result.get("error"),
        "raw_result": selected_result.get("raw_result"),
    })
    return {
        "metrics": metrics,
        "predicted_answer": selected_eval.predicted_answer,
        "target_answer": selected_eval.target_answer,
        "is_correct": bool(is_correct),
        "correct_count": int(correct_count),
        "execution_repeats": int(repeat_count),
        "correctness_policy": policy,
        "min_correct_count": int(threshold),
        "selected_repeat_idx": int(selected_idx),
        "answer_counts": dict(answer_counts),
        "correct_sequence": correct_sequence,
        "repeat_records": repeat_records,
        "single_run_correct": bool(evaluations[0].is_correct) if evaluations else False,
        "execution_cost_sum": cost_sum,
        "execution_prompt_tokens_sum": prompt_sum,
        "execution_completion_tokens_sum": completion_sum,
        "execution_total_tokens_sum": total_tokens_sum,
        "execution_latency_sum": latency_sum,
    }


def select_original_configs(args, dataset_idx: int) -> List[Tuple[str, int]]:
    configs = parse_config_list(args.configs)
    configs_per_task = int(args.configs_per_task)
    if configs_per_task <= 0 or configs_per_task >= len(configs):
        return configs

    # Rotate instead of taking the first N so reduced runs still cover the
    # original config space across tasks without a hand-crafted budget split.
    start = dataset_idx % len(configs)
    return [configs[(start + offset) % len(configs)] for offset in range(configs_per_task)]


def build_original_candidate_specs(args, plan: dict, dataset_idx: int, input_dict: dict, rng: random.Random) -> List[dict]:
    configs = select_original_configs(args, dataset_idx)
    policies = parse_policy_cycle(args.config_policy_cycle)
    specs = []
    for local_idx, (mode, agent_num) in enumerate(configs):
        policy = policies[local_idx % len(policies)]
        role_source_name, roles, role_selection_metadata = select_roles_for_policy(
            policy=policy,
            plan=plan,
            dataset_idx=dataset_idx,
            candidate_idx=local_idx,
            mode=mode,
            agent_num=agent_num,
            rng=rng,
            allow_random_repeat=args.allow_random_repeat,
            role_prior_mix_eps=args.role_prior_mix_eps,
            role_prior_min_prob=args.role_prior_min_prob,
            disallow_all_role_repeat=args.disallow_all_role_repeat,
        )
        kwargs = get_kwargs(mode, agent_num)
        fixed_layered = should_fix_layered_positions(args, mode, policy)
        fixed_layer_assignment = None
        if fixed_layered:
            kwargs["fixed_spatial_masks"], fixed_layer_assignment = deterministic_layered_graph(agent_num)
        kwargs["node_kwargs"] = [{"role": role} for role in roles]
        graph = Graph(
            domain=args.domain,
            llm_name=args.llm_name,
            agent_names=[args.agent_names[0]] * agent_num,
            decision_method=args.decision_method,
            **kwargs,
        )
        flow = graph.to_pyg_graph(input_dict)
        flow.num_nodes = len(flow.x)
        specs.append({
            "candidate_idx": local_idx,
            "mode": mode,
            "agent_num": agent_num,
            "budget": budget_label(mode, agent_num),
            "role_policy": policy,
            "role_source_name": role_source_name,
            "role_ordering": "node_index_order",
            "topology_position_note": topology_position_note(mode, fixed_layered=fixed_layered, agent_num=agent_num),
            "layered_position_policy": "deterministic" if fixed_layered else "original",
            "fixed_layer_assignment": fixed_layer_assignment,
            "roles": roles,
            "role_selection_metadata": role_selection_metadata,
            "flow": flow,
        })
    return specs


def build_budgeted_candidate_specs(args, plan: dict, dataset_idx: int, input_dict: dict, rng: random.Random) -> List[dict]:
    config_by_budget = {
        "sparse": parse_config_list(args.sparse_configs),
        "medium": parse_config_list(args.medium_configs),
        "dense": parse_config_list(args.dense_configs),
    }
    quota_by_budget = {
        "sparse": max(0, int(args.sparse_per_task)),
        "medium": max(0, int(args.medium_per_task)),
        "dense": max(0, int(args.dense_per_task)),
    }
    policy_by_budget = {
        "sparse": parse_policy_cycle(args.sparse_policy_cycle),
        "medium": parse_policy_cycle(args.medium_policy_cycle),
        "dense": parse_policy_cycle(args.dense_policy_cycle),
    }

    specs = []
    local_idx = 0
    for budget in ("sparse", "medium", "dense"):
        configs = config_by_budget[budget]
        policies = policy_by_budget[budget]
        for quota_idx in range(quota_by_budget[budget]):
            mode, agent_num = configs[quota_idx % len(configs)]
            policy = policies[quota_idx % len(policies)]
            role_source_name, roles, role_selection_metadata = select_roles_for_policy(
                policy=policy,
                plan=plan,
                dataset_idx=dataset_idx,
                candidate_idx=local_idx,
                mode=mode,
                agent_num=agent_num,
                rng=rng,
                allow_random_repeat=args.allow_random_repeat,
                role_prior_mix_eps=args.role_prior_mix_eps,
                role_prior_min_prob=args.role_prior_min_prob,
                disallow_all_role_repeat=args.disallow_all_role_repeat,
            )
            kwargs = get_kwargs(mode, agent_num)
            fixed_layered = should_fix_layered_positions(args, mode, policy)
            fixed_layer_assignment = None
            if fixed_layered:
                kwargs["fixed_spatial_masks"], fixed_layer_assignment = deterministic_layered_graph(agent_num)
            kwargs["node_kwargs"] = [{"role": role} for role in roles]
            graph = Graph(
                domain=args.domain,
                llm_name=args.llm_name,
                agent_names=[args.agent_names[0]] * agent_num,
                decision_method=args.decision_method,
                **kwargs,
            )
            specs.append({
                "candidate_idx": local_idx,
                "mode": mode,
                "agent_num": agent_num,
                "budget": budget_label(mode, agent_num),
                "role_policy": policy,
                "role_source_name": role_source_name,
                "role_ordering": "node_index_order",
                "topology_position_note": topology_position_note(mode, fixed_layered=fixed_layered, agent_num=agent_num),
                "layered_position_policy": "deterministic" if fixed_layered else "original",
                "fixed_layer_assignment": fixed_layer_assignment,
                "roles": roles,
                "role_selection_metadata": role_selection_metadata,
                "flow": graph.to_pyg_graph(input_dict),
            })
            specs[-1]["flow"].num_nodes = len(specs[-1]["flow"].x)
            local_idx += 1
    return specs


def build_candidate_specs(args, plan: dict, dataset_idx: int, input_dict: dict, rng: random.Random) -> List[dict]:
    if args.config_source == "budgeted":
        return build_budgeted_candidate_specs(args, plan, dataset_idx, input_dict, rng)
    return build_original_candidate_specs(args, plan, dataset_idx, input_dict, rng)


def plan_record(dataset_idx: int, record, task_text: str, subject: Optional[str], plan: dict, specs: List[dict]) -> dict:
    return {
        "dataset_idx": dataset_idx,
        "subject": subject,
        "question": task_text,
        "planner_mode": plan.get("planner_mode"),
        "planner_granularity": plan.get("planner_granularity"),
        "allow_role_repeat": plan.get("allow_role_repeat"),
        "role_scores": normalize_role_scores(plan.get("role_scores")),
        "role_function_types": normalize_role_function_types(plan.get("role_function_types")),
        "type_order": normalize_type_order(
            plan.get("type_order"),
            normalize_role_function_types(plan.get("role_function_types")),
        ),
        "recommended_combos": plan.get("recommended_combos", []),
        "config_role_plans": plan.get("config_role_plans", {}),
        "candidates": [
            {
                "candidate_idx": spec["candidate_idx"],
                "mode": spec["mode"],
                "agent_num": spec["agent_num"],
                "budget": spec["budget"],
                "role_policy": spec["role_policy"],
                "role_source_name": spec["role_source_name"],
                "role_ordering": spec["role_ordering"],
                "topology_position_note": spec["topology_position_note"],
                "layered_position_policy": spec["layered_position_policy"],
                "fixed_layer_assignment": spec["fixed_layer_assignment"],
                "roles": spec["roles"],
                "role_selection_metadata": spec["role_selection_metadata"],
            }
            for spec in specs
        ],
    }


async def main():
    args = parse_args()
    if getattr(args, "mbpp_prompt_signature", False):
        os.environ["MBPP_PROMPT_SIGNATURE"] = "1"
    else:
        os.environ["MBPP_PROMPT_SIGNATURE"] = "0"
    adapter = get_role_aware_adapter(args.dataset, dataset_json=args.dataset_json)
    apply_adapter_defaults(args, adapter)
    initialize_role_context(adapter)
    ensure_runtime_registries(adapter.name)
    if len(args.agent_names) != 1:
        raise ValueError("This script expects exactly one agent name.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    resolve_paths(args, adapter)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Role-aware pool output_dir: {args.output_dir}")
    if args.trace_output_dir:
        print(f"Role-aware pool trace_output_dir: {args.trace_output_dir}")

    if args.task_indices:
        task_indices = adapter.resolve_task_indices({}, args.split_name, args.task_indices)
    else:
        if not os.path.exists(args.task_split_file):
            raise FileNotFoundError(f"Task split file '{args.task_split_file}' not found.")
        with open(args.task_split_file, "r", encoding="utf-8") as handle:
            split = json.load(handle)
        task_indices = adapter.resolve_task_indices(split, args.split_name, args.task_indices)
    if args.limit_tasks is not None:
        task_indices = task_indices[:args.limit_tasks]

    records = adapter.load_records()
    seed_plan_cache = read_jsonl_by_key(args.planner_seed_cache_file, "dataset_idx")
    primary_plan_cache = read_jsonl_by_key(args.planner_cache_file, "dataset_idx")
    plan_cache = dict(seed_plan_cache)
    plan_cache.update(primary_plan_cache)
    materialized_cache_keys = set(primary_plan_cache.keys())
    records_csv = os.path.join(args.output_dir, "records.csv")
    candidate_plan_file = os.path.join(args.output_dir, "candidate_plan.jsonl")
    role_plan_audit_file = os.path.join(args.output_dir, "role_plan_audit.csv")

    if args.resume_exact:
        role_plans_jsonl_path = os.path.join(args.output_dir, "role_plans.jsonl")
        rng, completed_tasks = position_rng_for_exact_resume(
            args, task_indices, records_csv, role_plans_jsonl_path,
        )
        print(f"[Resume-Exact] Replayed rng through {len(completed_tasks)} completed tasks. "
              f"Continuing from task {next((int(i) for i in task_indices if int(i) not in completed_tasks), 'END')}.")
    elif args.resume:
        completed_tasks = build_completed_task_set(
            args.output_dir,
            adapter.name,
            candidate_plan_file,
            plan_only=args.plan_only,
            role_plan_only=args.role_plan_only,
        )
        print(f"[Resume] Found {len(completed_tasks)} completed tasks in {args.output_dir}, skipping them.")
        rng = random.Random(args.seed)
    else:
        completed_tasks = set()
        rng = random.Random(args.seed)

    summary = {
        "dataset": adapter.name,
        "domain": adapter.domain,
        "dataset_json": adapter.dataset_json,
        "agent_names": args.agent_names,
        "decision_method": args.decision_method,
        "num_rounds": args.num_rounds,
        "role_names": ROLE_NAMES,
        "run_tag": args.run_tag,
        "timestamp": args.timestamp,
        "task_split_file": args.task_split_file,
        "split_name": args.split_name,
        "task_indices": task_indices,
        "explicit_task_indices": args.task_indices,
        "num_tasks": len(task_indices),
        "planner_mode": args.planner_mode,
        "planner_granularity": args.planner_granularity,
        "planner_concurrency": args.planner_concurrency,
        "allow_llm_role_repeat": not args.disallow_llm_role_repeat,
        "fixed_layered_for_llm": not args.keep_random_layered_for_llm,
        "planner_cache_file": args.planner_cache_file,
        "planner_seed_cache_file": args.planner_seed_cache_file,
        "output_dir": args.output_dir,
        "trace_output_dir": args.trace_output_dir,
        "config_source": args.config_source,
        "configs": args.configs,
        "configs_per_task": args.configs_per_task,
        "config_policy_cycle": args.config_policy_cycle,
        "keep_random_layered_for_llm": args.keep_random_layered_for_llm,
        "role_prior_mix_eps": args.role_prior_mix_eps,
        "role_prior_min_prob": args.role_prior_min_prob,
        "execution_repeats": max(1, int(args.execution_repeats)),
        "execution_concurrency": max(1, int(args.execution_concurrency)),
        "node_max_tries": max(1, int(args.node_max_tries)),
        "node_max_time": max(1, int(args.node_max_time)),
        "structured_agent_output": bool(getattr(args, "structured_agent_output", False)),
        "mbpp_prompt_signature": bool(getattr(args, "mbpp_prompt_signature", False)),
        "correctness_policy": args.correctness_policy,
        "min_correct_count": args.min_correct_count,
        "role_plan_only": args.role_plan_only,
        "plan_only": args.plan_only,
        "num_role_plans": 0,
        "sparse_per_task": args.sparse_per_task,
        "medium_per_task": args.medium_per_task,
        "dense_per_task": args.dense_per_task,
        "num_planned_candidates": 0,
        "num_candidates": 0,
        "num_success": 0,
        "budget_counts": Counter(),
        "budget_success_counts": Counter(),
        "role_policy_counts": Counter(),
        "role_policy_success_counts": Counter(),
        "correct_count_counts": Counter(),
        "single_run_success": 0,
        "unstable_correctness_count": 0,
        "stable_correct_count": 0,
        "majority_success": 0,
    }
    fieldnames = [
        "dataset",
        "dataset_idx",
        "candidate_idx",
        "subject",
        "question",
        "mode",
        "agent_num",
        "budget",
        "role_policy",
        "role_source_name",
        "role_ordering",
        "topology_position_note",
        "layered_position_policy",
        "fixed_layer_assignment",
        "role_selection_metadata",
        "roles",
        "is_correct",
        "correct_count",
        "execution_repeats",
        "correctness_policy",
        "answer_counts",
        "correct_sequence",
        "selected_repeat_idx",
        "predicted_answer",
        "target_answer",
        "cost",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "latency",
        "execution_cost_sum",
        "execution_prompt_tokens_sum",
        "execution_completion_tokens_sum",
        "execution_total_tokens_sum",
        "execution_latency_sum",
        "execution_error",
    ]
    execution_semaphore = asyncio.Semaphore(max(1, int(args.execution_concurrency)))

    for dataset_idx in tqdm(task_indices, desc="Role-aware pool"):
        if int(dataset_idx) in completed_tasks:
            continue

        # Per-task rng when --resume so that skipping completed tasks doesn't shift rng for others.
        # --resume_exact uses the global rng (already positioned by position_rng_for_exact_resume).
        if args.resume and not args.resume_exact:
            task_rng = random.Random(per_task_seed(args.seed, int(dataset_idx)))
        else:
            task_rng = rng

        record = records[dataset_idx]
        input_dict = adapter.record_to_input(record)
        task_text = input_dict["task"]
        subject = adapter.subject_for_record(int(dataset_idx), record)
        plan = await get_role_plan(
            args,
            task_text,
            int(dataset_idx),
            subject,
            plan_cache,
            materialized_cache_keys=materialized_cache_keys,
        )
        write_csv_row(
            role_plan_audit_file,
            role_plan_audit_row(int(dataset_idx), subject, task_text, plan),
            role_plan_audit_fieldnames(),
        )
        summary["num_role_plans"] += 1
        if args.role_plan_only:
            continue

        specs = build_candidate_specs(args, plan, int(dataset_idx), input_dict, task_rng)
        summary["num_planned_candidates"] += len(specs)
        append_jsonl(plan_record(int(dataset_idx), record, task_text, subject, plan, specs), candidate_plan_file)

        if args.plan_only:
            continue

        repeat_count = max(1, int(args.execution_repeats))
        abort_on_timeout = bool(getattr(args, "abort_task_on_timeout", False))
        abort_event = asyncio.Event() if abort_on_timeout else None
        tasks_by_spec = []
        traces_by_spec = []
        for spec in specs:
            spec_tasks = []
            spec_traces = []
            for repeat_idx in range(repeat_count):
                test_graph = TestGraph(
                    domain=args.domain,
                    llm_name=args.llm_name,
                    decision_method=args.decision_method,
                    pyg_data=spec["flow"],
                    **test_graph_runtime_kwargs(args),
                )
                # Fail fast on node timeouts (no per-node retry) when abort_on_timeout is set.
                if abort_on_timeout:
                    test_graph._fail_fast_timeout = True
                trace_events = test_graph.enable_trace() if args.trace_output_dir else None
                spec_traces.append({
                    "repeat_idx": repeat_idx,
                    "trace_events": trace_events,
                })
                spec_tasks.append(run_candidate_with_abort(
                    execution_semaphore,
                    run_test_graph_with_metrics(
                        test_graph,
                        input_dict,
                        args.num_rounds,
                        max_tries=max(1, int(args.node_max_tries)),
                        max_time=max(1, int(args.node_max_time)),
                    ),
                    int(getattr(args, "candidate_max_time", 0) or 0),
                    abort_event,
                ))
            tasks_by_spec.append(spec_tasks)
            traces_by_spec.append(spec_traces)

        flat_tasks = [task for spec_tasks in tasks_by_spec for task in spec_tasks]
        flat_results = await asyncio.gather(*flat_tasks, return_exceptions=True)
        if abort_event is not None and abort_event.is_set():
            n_to = sum(1 for r in flat_results if result_indicates_timeout(r))
            print(f"[abort_task_on_timeout] task {int(dataset_idx)} abandoned after a timeout: "
                  f"{n_to}/{len(flat_results)} executions timed out; all configs saved as "
                  f"failed (timeout) graphs.")
        cursor = 0
        for spec, spec_tasks, spec_traces in zip(specs, tasks_by_spec, traces_by_spec):
            spec_results = flat_results[cursor:cursor + len(spec_tasks)]
            cursor += len(spec_tasks)
            aggregate = aggregate_repeated_executions(spec_results, adapter, record, args)
            for repeat_trace, repeat_result, repeat_record in zip(
                    spec_traces,
                    spec_results,
                    aggregate["repeat_records"],
            ):
                save_pool_trace_json(
                    args=args,
                    adapter=adapter,
                    dataset_idx=int(dataset_idx),
                    candidate_idx=int(spec["candidate_idx"]),
                    repeat_idx=int(repeat_trace["repeat_idx"]),
                    record=record,
                    task_text=task_text,
                    subject=subject,
                    spec=spec,
                    trace_events=repeat_trace["trace_events"],
                    execution_result=normalize_execution_result(repeat_result),
                    evaluation={
                        "predicted_answer": repeat_record.get("predicted_answer"),
                        "target_answer": repeat_record.get("target_answer"),
                        "is_correct": repeat_record.get("is_correct"),
                    },
                )
            result = aggregate["metrics"]
            predicted_answer = aggregate["predicted_answer"]
            target_answer = aggregate["target_answer"]
            is_correct = aggregate["is_correct"]
            quality = candidate_quality(spec["flow"], result)
            metadata = merge_graph_metadata(
                {
                    "dataset": adapter.name,
                    "domain": adapter.domain,
                    "dataset_idx": int(dataset_idx),
                    "subject": subject,
                    "is_correct": is_correct,
                    "single_run_correct": aggregate["single_run_correct"],
                    "correct_count": aggregate["correct_count"],
                    "execution_repeats": aggregate["execution_repeats"],
                    "correctness_policy": aggregate["correctness_policy"],
                    "min_correct_count": aggregate["min_correct_count"],
                    "selected_repeat_idx": aggregate["selected_repeat_idx"],
                    "answer_counts": json.dumps(aggregate["answer_counts"], ensure_ascii=False),
                    "correct_sequence": json.dumps(aggregate["correct_sequence"], ensure_ascii=False),
                    "repeat_records": json.dumps(aggregate["repeat_records"], ensure_ascii=False),
                    "execution_cost_sum": aggregate["execution_cost_sum"],
                    "execution_prompt_tokens_sum": aggregate["execution_prompt_tokens_sum"],
                    "execution_completion_tokens_sum": aggregate["execution_completion_tokens_sum"],
                    "execution_total_tokens_sum": aggregate["execution_total_tokens_sum"],
                    "execution_latency_sum": aggregate["execution_latency_sum"],
                    "is_stable_correct": (
                        aggregate["correct_count"] >= aggregate["min_correct_count"]
                    ),
                    "is_unstable_correctness": (
                        0 < aggregate["correct_count"] < aggregate["execution_repeats"]
                    ),
                    "question": task_text,
                    "mode": spec["mode"],
                    "agent_nums": spec["agent_num"],
                    "budget_label": spec["budget"],
                    "role_policy": spec["role_policy"],
                    "role_source_name": spec["role_source_name"],
                    "role_ordering": spec["role_ordering"],
                    "topology_position_note": spec["topology_position_note"],
                    "layered_position_policy": spec["layered_position_policy"],
                    "fixed_layer_assignment": json.dumps(spec["fixed_layer_assignment"], ensure_ascii=False),
                    "role_selection_metadata": json.dumps(spec["role_selection_metadata"], ensure_ascii=False),
                    "selected_roles": json.dumps(spec["roles"], ensure_ascii=False),
                    "role_plan": plan,
                    "num_rounds": args.num_rounds,
                    "llm_name": args.llm_name,
                    "decision_method": args.decision_method,
                    "run_tag": args.run_tag,
                    "data_timestamp": args.timestamp,
                    "predicted_answer": predicted_answer,
                    "target_answer": target_answer,
                    "source_stage": "role_aware_candidate_pool",
                    "candidate_idx": spec["candidate_idx"],
                    "candidate_quality": quality,
                    "sft_weight": 1.0,
                },
                result,
            )
            stem = f"{adapter.name}_roleaware_q{int(dataset_idx)}_c{spec['candidate_idx']}_{is_correct}_pref"
            save_graph_with_features(spec["flow"], os.path.join(args.output_dir, f"{stem}.pt"), metadata)
            write_csv_row(
                records_csv,
                {
                    "dataset": adapter.name,
                    "dataset_idx": int(dataset_idx),
                    "candidate_idx": spec["candidate_idx"],
                    "subject": subject,
                    "question": task_text,
                    "mode": spec["mode"],
                    "agent_num": spec["agent_num"],
                    "budget": spec["budget"],
                    "role_policy": spec["role_policy"],
                    "role_source_name": spec["role_source_name"],
                    "role_ordering": spec["role_ordering"],
                    "topology_position_note": spec["topology_position_note"],
                    "layered_position_policy": spec["layered_position_policy"],
                    "fixed_layer_assignment": json.dumps(spec["fixed_layer_assignment"], ensure_ascii=False),
                    "role_selection_metadata": json.dumps(spec["role_selection_metadata"], ensure_ascii=False),
                    "roles": "|".join(spec["roles"]),
                    "is_correct": is_correct,
                    "correct_count": aggregate["correct_count"],
                    "execution_repeats": aggregate["execution_repeats"],
                    "correctness_policy": aggregate["correctness_policy"],
                    "answer_counts": json.dumps(aggregate["answer_counts"], ensure_ascii=False),
                    "correct_sequence": json.dumps(aggregate["correct_sequence"], ensure_ascii=False),
                    "selected_repeat_idx": aggregate["selected_repeat_idx"],
                    "predicted_answer": predicted_answer,
                    "target_answer": target_answer,
                    "cost": result.get("cost", 0.0),
                    "prompt_tokens": result.get("prompt_tokens", 0),
                    "completion_tokens": result.get("completion_tokens", 0),
                    "total_tokens": result.get("total_tokens", 0),
                    "latency": result.get("latency", 0.0),
                    "execution_cost_sum": aggregate["execution_cost_sum"],
                    "execution_prompt_tokens_sum": aggregate["execution_prompt_tokens_sum"],
                    "execution_completion_tokens_sum": aggregate["execution_completion_tokens_sum"],
                    "execution_total_tokens_sum": aggregate["execution_total_tokens_sum"],
                    "execution_latency_sum": aggregate["execution_latency_sum"],
                    "execution_error": result.get("error"),
                },
                fieldnames,
            )
            summary["num_candidates"] += 1
            summary["num_success"] += int(is_correct)
            summary["budget_counts"][spec["budget"]] += 1
            summary["role_policy_counts"][spec["role_policy"]] += 1
            summary["correct_count_counts"][str(aggregate["correct_count"])] += 1
            summary["single_run_success"] += int(aggregate["single_run_correct"])
            summary["unstable_correctness_count"] += int(
                0 < aggregate["correct_count"] < aggregate["execution_repeats"]
            )
            summary["stable_correct_count"] += int(
                aggregate["correct_count"] >= aggregate["min_correct_count"]
            )
            summary["majority_success"] += int(is_correct)
            if is_correct:
                summary["budget_success_counts"][spec["budget"]] += 1
                summary["role_policy_success_counts"][spec["role_policy"]] += 1

    summary["success_rate"] = (
        summary["num_success"] / summary["num_candidates"]
        if summary["num_candidates"] else 0.0
    )
    for key in (
        "budget_counts",
        "budget_success_counts",
        "role_policy_counts",
        "role_policy_success_counts",
        "correct_count_counts",
    ):
        summary[key] = dict(summary[key])
    write_json(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved role-aware pool to: {args.output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
