import glob
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from mas_framework.tools.reader.readers import JSONLReader


EXPERIMENT_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(EXPERIMENT_DIR, ".."))


def sanitize_token(value: Optional[str]) -> str:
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
        return sanitize_token(override)
    agent_token = "-".join(sanitize_token(name) for name in (agent_names or [])) or "default-agent"
    return "__".join([
        f"llm-{sanitize_token(llm_name)}",
        f"decision-{sanitize_token(decision_method)}",
        f"agents-{agent_token}",
        f"rounds-{int(num_rounds)}",
    ])


def parse_task_indices(raw_value: Optional[str]) -> List[int]:
    if not raw_value:
        return []
    return [int(token.strip()) for token in str(raw_value).split(",") if token.strip()]


def first_present(split: dict, keys: Iterable[str]) -> List[int]:
    for key in keys:
        if key in split:
            return list(split[key])
    return []


@dataclass
class AnswerEvaluation:
    predicted_answer: str
    target_answer: str
    is_correct: bool


class RoleAwareDatasetAdapter:
    name = ""
    domain = ""
    task_type_description = "question answering"
    default_dataset_json = None
    default_agent_names = ["AnalyzeAgent"]
    default_decision_method = "FinalRefer"
    default_num_rounds = 3

    def __init__(self, dataset_json: Optional[str] = None):
        self.dataset_json = dataset_json or self.default_dataset_json

    @property
    def role_description(self) -> Dict[str, str]:
        raise NotImplementedError

    def run_paths(self, args) -> Dict[str, str]:
        run_tag = build_run_tag(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            override=args.run_tag,
        )
        return {
            "run_tag": run_tag,
            "task_split_file": os.path.join(
                EXPERIMENT_DIR,
                self.name,
                "task_splits",
                f"task_split_{run_tag}.json",
            ),
            "role_aware_pool_dir": os.path.join(
                EXPERIMENT_DIR,
                f"PreferencePool_{self.name}",
                "role_aware",
                run_tag,
            ),
        }

    def load_records(self):
        raise NotImplementedError

    def configure_from_task_split(self, task_split: dict):
        return None

    def record_to_input(self, record) -> Dict[str, Any]:
        raise NotImplementedError

    def subject_for_record(self, dataset_idx: int, record) -> Optional[str]:
        return None

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        raise NotImplementedError

    def resolve_task_indices(self, split: dict, split_name: str, explicit_indices: Optional[str]) -> List[int]:
        explicit = parse_task_indices(explicit_indices)
        if explicit:
            return explicit
        if split_name in {"base_and_finetune", "all_tasks"}:
            return (
                first_present(split, ("base_tasks", "base_tasks_indices"))
                + first_present(split, ("finetune_tasks", "finetune_tasks_indices"))
            )
        key_aliases = {
            "base_tasks": ("base_tasks", "base_tasks_indices"),
            "finetune_tasks": ("finetune_tasks", "finetune_tasks_indices"),
        }
        indices = first_present(split, key_aliases.get(split_name, (split_name,)))
        if not indices:
            raise KeyError(f"Split '{split_name}' not found in task split file")
        return indices


class MMLURoleAwareAdapter(RoleAwareDatasetAdapter):
    name = "mmlu"
    domain = "mmlu"
    task_type_description = "multiple-choice QA"
    default_agent_names = ["AnalyzeAgent"]
    default_decision_method = "FinalRefer"
    default_num_rounds = 3

    def __init__(self, dataset_json: Optional[str] = None):
        super().__init__(dataset_json=dataset_json)
        self._dataset = None
        self._subject_lookup = None

    @property
    def role_description(self) -> Dict[str, str]:
        from experiment.mmlu.mmlu_prompt_set import ROLE_DESCRIPTION
        return ROLE_DESCRIPTION

    def run_paths(self, args) -> Dict[str, str]:
        from experiment.mmlu.path_utils import get_run_paths
        paths = get_run_paths(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            run_tag=args.run_tag,
        )
        paths["role_aware_pool_dir"] = os.path.join(
            EXPERIMENT_DIR,
            "PreferencePool_mmlu",
            "role_aware",
            paths["run_tag"],
        )
        return paths

    def load_records(self):
        if self._dataset is None:
            from datasets.mmlu_dataset import MMLUDataset
            self._dataset = MMLUDataset("dev")
        return self._dataset

    def record_to_input(self, record) -> Dict[str, Any]:
        return self.load_records().record_to_input(record)

    def _load_subject_lookup(self) -> Dict[int, str]:
        data_dir = os.path.join(REPO_ROOT, "datasets", "MMLU", "data", "dev")
        names = ["question", "A", "B", "C", "D", "correct_answer"]
        frames = []
        for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
            frame = pd.read_csv(path, header=None, names=names, encoding="utf-8")
            frame["subject"] = os.path.basename(path).replace("_dev.csv", "")
            frames.append(frame)
        if not frames:
            return {}
        total = pd.concat(frames).reset_index(drop=True)
        rng = np.random.default_rng(888)
        total = total.reindex(rng.permutation(total.index)).reset_index(drop=True)
        return {int(idx): str(row["subject"]) for idx, row in total.iterrows()}

    def subject_for_record(self, dataset_idx: int, record) -> Optional[str]:
        if self._subject_lookup is None:
            self._subject_lookup = self._load_subject_lookup()
        return self._subject_lookup.get(int(dataset_idx))

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        dataset = self.load_records()
        predicted = dataset.postprocess_answer(raw_answer) if raw_answer is not None else "__execution_failed__"
        target = dataset.record_to_target_answer(record)
        return AnswerEvaluation(str(predicted), str(target), predicted == target)


class MMLUProRoleAwareAdapter(RoleAwareDatasetAdapter):
    # MMLU-Pro shares the MMLU role pool; only the dataset split differs.
    name = "mmlu_pro"
    domain = "mmlu_pro"
    task_type_description = "multiple-choice QA"
    default_agent_names = ["AnalyzeAgent"]
    default_decision_method = "FinalRefer"
    default_num_rounds = 3

    def __init__(self, dataset_json: Optional[str] = None):
        super().__init__(dataset_json=dataset_json)
        self._dataset = None

    @property
    def role_description(self) -> Dict[str, str]:
        from experiment.mmlu.mmlu_prompt_set import ROLE_DESCRIPTION
        return ROLE_DESCRIPTION

    def run_paths(self, args) -> Dict[str, str]:
        from experiment.mmlu_pro.path_utils import get_run_paths
        paths = get_run_paths(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            run_tag=args.run_tag,
        )
        paths["role_aware_pool_dir"] = os.path.join(
            EXPERIMENT_DIR,
            "PreferencePool_mmlu_pro",
            "role_aware",
            paths["run_tag"],
        )
        return paths

    def load_records(self):
        if self._dataset is None:
            from datasets.mmlu_pro_dataset import MMLUProDataset
            self._dataset = MMLUProDataset("train")
        return self._dataset

    def record_to_input(self, record) -> Dict[str, Any]:
        return self.load_records().record_to_input(record)

    def subject_for_record(self, dataset_idx: int, record) -> Optional[str]:
        if isinstance(record, dict):
            return record.get("category")
        return None

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        dataset = self.load_records()
        predicted = dataset.postprocess_answer(raw_answer) if raw_answer is not None else "__execution_failed__"
        target = dataset.record_to_target_answer(record)
        return AnswerEvaluation(str(predicted), str(target), predicted == target)


class GSM8KRoleAwareAdapter(RoleAwareDatasetAdapter):
    name = "gsm8k"
    domain = "gsm8k"
    task_type_description = "grade-school math QA"
    default_dataset_json = os.path.join(REPO_ROOT, "datasets", "gsm8k", "gsm8k.jsonl")
    default_agent_names = ["MathSolver"]
    default_decision_method = "FinalRefer"
    default_num_rounds = 1

    @property
    def role_description(self) -> Dict[str, str]:
        from experiment.gsm8k.gsm8k_prompt_set import ROLE_DESCRIPTION
        return ROLE_DESCRIPTION

    def run_paths(self, args) -> Dict[str, str]:
        from experiment.gsm8k.path_utils import get_run_paths
        paths = get_run_paths(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            run_tag=args.run_tag,
        )
        paths["role_aware_pool_dir"] = os.path.join(
            EXPERIMENT_DIR,
            "PreferencePool_gsm8k",
            "role_aware",
            paths["run_tag"],
        )
        return paths

    def load_records(self):
        from datasets.gsm8k_dataset import gsm_data_process
        return gsm_data_process(JSONLReader.parse_file(self.dataset_json))

    def record_to_input(self, record) -> Dict[str, Any]:
        return {"task": record["task"]}

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        from datasets.gsm8k_dataset import gsm_get_predict
        predicted = gsm_get_predict(str(raw_answer or ""))
        target = str(record["answer"])
        return AnswerEvaluation(str(predicted), target, str(predicted) == target)


class MathRoleAwareAdapter(RoleAwareDatasetAdapter):
    name = "math"
    domain = "math"
    task_type_description = "competition mathematics QA (Hendrycks MATH / MATH-500)"
    default_dataset_json = os.path.join(REPO_ROOT, "datasets", "math", "math.jsonl")
    default_agent_names = ["MathSolver"]
    default_decision_method = "FinalRefer"
    default_num_rounds = 1

    @property
    def role_description(self) -> Dict[str, str]:
        from experiment.math.math_prompt_set import ROLE_DESCRIPTION
        return ROLE_DESCRIPTION

    def run_paths(self, args) -> Dict[str, str]:
        from experiment.math.path_utils import get_run_paths
        paths = get_run_paths(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            run_tag=args.run_tag,
        )
        paths["role_aware_pool_dir"] = os.path.join(
            EXPERIMENT_DIR,
            "PreferencePool_math",
            "role_aware",
            paths["run_tag"],
        )
        return paths

    def load_records(self):
        from datasets.math_dataset import math_data_process
        return math_data_process(JSONLReader.parse_file(self.dataset_json))

    def record_to_input(self, record) -> Dict[str, Any]:
        return {"task": record["task"]}

    def subject_for_record(self, dataset_idx: int, record) -> Optional[str]:
        return record.get("type")

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        from datasets.math_dataset import math_get_predict, compare_math_answers
        predicted = math_get_predict(str(raw_answer or ""))
        target = str(record["answer"])
        return AnswerEvaluation(str(predicted), target, compare_math_answers(str(predicted), target))


class AquaRoleAwareAdapter(RoleAwareDatasetAdapter):
    name = "aqua"
    domain = "aqua"
    task_type_description = "multiple-choice math QA"
    default_dataset_json = os.path.join(REPO_ROOT, "datasets", "AQuA", "AQuA.jsonl")
    default_agent_names = ["MathSolver"]
    default_decision_method = "FinalRefer"
    default_num_rounds = 1

    @property
    def role_description(self) -> Dict[str, str]:
        from experiment.aqua.aqua_prompt_set import ROLE_DESCRIPTION
        return ROLE_DESCRIPTION

    def run_paths(self, args) -> Dict[str, str]:
        run_tag = build_run_tag(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            override=args.run_tag,
        )
        return {
            "run_tag": run_tag,
            "task_split_file": os.path.join(EXPERIMENT_DIR, "aqua", "task_split_aqua.json"),
            "role_aware_pool_dir": os.path.join(
                EXPERIMENT_DIR,
                "PreferencePool_aqua",
                "role_aware",
                run_tag,
            ),
        }

    def load_records(self):
        from datasets.aqua_dataset import aqua_data_process
        return aqua_data_process(JSONLReader.parse_file(self.dataset_json))

    def record_to_input(self, record) -> Dict[str, Any]:
        return {"task": record["task"]}

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        from datasets.aqua_dataset import aqua_get_predict
        predicted = aqua_get_predict(str(raw_answer or ""))
        target = str(record["answer"])
        return AnswerEvaluation(str(predicted), target, str(predicted) == target)


class HumanEvalRoleAwareAdapter(RoleAwareDatasetAdapter):
    name = "humaneval"
    domain = "humaneval"
    task_type_description = "Python code generation"
    default_dataset_json = os.path.join(REPO_ROOT, "datasets", "humaneval", "humaneval-py.jsonl")
    default_agent_names = ["CodeWriting"]
    default_decision_method = "FinalWriteCode"
    default_num_rounds = 1

    @property
    def role_description(self) -> Dict[str, str]:
        from experiment.humaneval.humaneval_prompt_set import ROLE_DESCRIPTION
        return ROLE_DESCRIPTION

    def run_paths(self, args) -> Dict[str, str]:
        run_tag = build_run_tag(
            llm_name=args.llm_name,
            num_rounds=args.num_rounds,
            decision_method=args.decision_method,
            agent_names=args.agent_names,
            override=args.run_tag,
        )
        return {
            "run_tag": run_tag,
            "task_split_file": os.path.join(EXPERIMENT_DIR, "humaneval", "task_split_humaneval.json"),
            "role_aware_pool_dir": os.path.join(
                EXPERIMENT_DIR,
                "PreferencePool_humaneval",
                "role_aware",
                run_tag,
            ),
        }

    def load_records(self):
        return JSONLReader.parse_file(self.dataset_json)

    def record_to_input(self, record) -> Dict[str, Any]:
        return {"task": record["prompt"]}

    def subject_for_record(self, dataset_idx: int, record) -> Optional[str]:
        return record.get("name") or record.get("entry_point")

    def evaluate_answer(self, raw_answer, record) -> AnswerEvaluation:
        from experiment.humaneval.humaneval_adapter import evaluate_humaneval_answer
        is_solved, code, _ = evaluate_humaneval_answer(raw_answer, record, timeout=100)
        target = record.get("entry_point") or "passes_tests"
        return AnswerEvaluation(code[:500], str(target), bool(is_solved))


ADAPTERS = {
    "mmlu": MMLURoleAwareAdapter,
    "mmlu_pro": MMLUProRoleAwareAdapter,
    "gsm8k": GSM8KRoleAwareAdapter,
    "math": MathRoleAwareAdapter,
    "aqua": AquaRoleAwareAdapter,
    "humaneval": HumanEvalRoleAwareAdapter,
}


def get_role_aware_adapter(dataset_name: str, dataset_json: Optional[str] = None) -> RoleAwareDatasetAdapter:
    key = str(dataset_name).lower()
    if key not in ADAPTERS:
        raise ValueError(f"Unsupported role-aware dataset '{dataset_name}'. Available: {sorted(ADAPTERS)}")
    return ADAPTERS[key](dataset_json=dataset_json)
