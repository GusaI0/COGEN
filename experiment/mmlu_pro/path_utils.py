import os
import re
from typing import Iterable, Optional


THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
EXPERIMENT_DIR = os.path.join(REPO_ROOT, "experiment")
TASK_SPLIT_DIR = os.path.join(THIS_DIR, "task_splits")


def _sanitize_token(value: Optional[str]) -> str:
    if value is None:
        return "default"
    token = re.sub(r"[^A-Za-z0-9]+", "-", str(value).strip())
    token = re.sub(r"-{2,}", "-", token).strip("-").lower()
    return token or "default"


def build_run_tag(
    llm_name: str,
    num_rounds: int,
    decision_method: str,
    agent_names: Optional[Iterable[str]] = None,
    override: Optional[str] = None,
) -> str:
    if override:
        return _sanitize_token(override)

    agent_names = list(agent_names or [])
    agent_token = "-".join(_sanitize_token(name) for name in agent_names) or "default-agent"
    return "__".join(
        [
            f"llm-{_sanitize_token(llm_name)}",
            f"decision-{_sanitize_token(decision_method)}",
            f"agents-{agent_token}",
            f"rounds-{int(num_rounds)}",
        ]
    )


def get_run_paths(
    llm_name: str,
    num_rounds: int,
    decision_method: str,
    agent_names: Optional[Iterable[str]] = None,
    run_tag: Optional[str] = None,
):
    resolved_run_tag = build_run_tag(
        llm_name=llm_name,
        num_rounds=num_rounds,
        decision_method=decision_method,
        agent_names=agent_names,
        override=run_tag,
    )
    return {
        "run_tag": resolved_run_tag,
        "cold_start_dir": os.path.join(EXPERIMENT_DIR, "ColdStartData_mmlu_pro", resolved_run_tag),
        "finetune_data_dir": os.path.join(EXPERIMENT_DIR, "FinetuneData_mmlu_pro", resolved_run_tag),
        "preference_cold_start_dir": os.path.join(EXPERIMENT_DIR, "PreferencePool_mmlu_pro", "coldstart", resolved_run_tag),
        "preference_finetune_dir": os.path.join(EXPERIMENT_DIR, "PreferencePool_mmlu_pro", "finetune", resolved_run_tag),
        "task_split_file": os.path.join(TASK_SPLIT_DIR, f"task_split_{resolved_run_tag}.json"),
        "model_output_prefix": f"efficiency_finetuned_model__{resolved_run_tag}",
    }


def build_model_output_dir(base_output_dir: str, model_output_prefix: str, timestamp: str) -> str:
    normalized_base = os.path.normpath(base_output_dir)
    parent_dir = os.path.dirname(normalized_base) or "."
    base_name = os.path.basename(normalized_base)
    if base_name == "efficiency_finetuned_model":
        target_prefix = model_output_prefix
    elif model_output_prefix in base_name:
        target_prefix = base_name
    else:
        target_prefix = f"{base_name}__{model_output_prefix}"
    return os.path.join(parent_dir, f"{target_prefix}_{timestamp}")


def build_task_split_file(base_task_split_file: str, timestamp: Optional[str] = None) -> str:
    if not timestamp:
        return base_task_split_file
    root, ext = os.path.splitext(base_task_split_file)
    return f"{root}__{timestamp}{ext}"


def resolve_latest_timestamp_subdir(base_dir: str) -> Optional[str]:
    if not os.path.isdir(base_dir):
        return None
    candidates = [
        name for name in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, name))
    ]
    if not candidates:
        return None
    return sorted(candidates)[-1]
