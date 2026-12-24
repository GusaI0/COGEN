import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datasets.math_dataset import math_get_predict, compare_math_answers


EXTRACTOR_VERSION = "trace-signal-v1"

CHOICE_ANSWER_RE = re.compile(r"(?i)FINAL_ANSWER\s*:\s*[\(\[]?\s*([A-Z])\b")
GENERIC_MARKER_RE = re.compile(r"(?i)FINAL_ANSWER\s*:")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\s*\n?(.*?)```", re.DOTALL)


def extract_code_block(value: Any) -> Optional[str]:
    """Extract the executable code from an agent output (code-mode answer).

    Returns the last fenced ```...``` block if present, otherwise the whole
    normalized text. Returns None when there is nothing usable.
    """
    text = normalize_text(value)
    if not text.strip():
        return None
    matches = [m.strip() for m in CODE_FENCE_RE.findall(text) if m.strip()]
    if matches:
        return matches[-1]
    return text.strip()


class CodeGrader:
    """HumanEval-style per-node grader: runs node code against task tests.
    """

    def __init__(self, data_path: str, timeout: float = 8.0) -> None:
        self.timeout = float(timeout)
        self.by_subject: Dict[str, Dict[str, Any]] = {}
        self.by_entry: Dict[str, Dict[str, Any]] = {}
        with open(data_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                name = rec.get("name")
                entry = rec.get("entry_point")
                if name is not None:
                    self.by_subject[str(name)] = rec
                if entry is not None:
                    self.by_entry.setdefault(str(entry), rec)
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from mas_framework.tools.coding.python_executor import PyExecutor
        self._executor = PyExecutor()
        self._cache: Dict[Tuple[str, str], Optional[bool]] = {}

    def _lookup(self, subject: Any, target_answer: Any) -> Optional[Dict[str, Any]]:
        rec = self.by_subject.get(str(subject)) if subject is not None else None
        if rec is None and target_answer is not None:
            rec = self.by_entry.get(str(target_answer).strip())
        return rec

    def grade(self, code: Optional[str], subject: Any, target_answer: Any) -> Optional[bool]:
        if not code:
            return None
        rec = self._lookup(subject, target_answer)
        if rec is None:
            return None
        key = (str(rec.get("name")), code)
        if key in self._cache:
            return self._cache[key]
        try:
            ok = bool(self._executor.evaluate(
                rec["entry_point"], code, rec["test"], timeout=self.timeout
            ))
        except Exception:
            ok = False
        self._cache[key] = ok
        return ok


# Module-level grader, populated only when --answer_mode code is requested.
_CODE_GRADER: Optional[Any] = None


def set_code_grader(grader: Optional[Any]) -> None:
    global _CODE_GRADER
    _CODE_GRADER = grader


def text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(text_of(item) for item in value)
    if isinstance(value, dict):
        return "\n".join(f"{key}: {text_of(item)}" for key, item in value.items())
    return str(value)


def normalize_text(value: Any) -> str:
    text = text_of(value)
    return (
        text.replace("\\u000a", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def compact_text(value: Any, max_chars: int = 500) -> str:
    text = " ".join(normalize_text(value).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def has_marker(value: Any) -> bool:
    return bool(GENERIC_MARKER_RE.search(normalize_text(value)))


def normalize_numeric_answer(value: str) -> str:
    value = value.replace(",", "").strip()
    if re.fullmatch(r"[-+]?\d+\.0+", value):
        return value.split(".", 1)[0]
    return value


def infer_answer_mode(target_answer: Any, explicit_mode: str) -> str:
    if explicit_mode != "auto":
        return explicit_mode
    target = str(target_answer or "").strip()
    if re.fullmatch(r"[A-Z]", target):
        return "choice"
    if NUMBER_RE.fullmatch(target.replace(",", "")):
        return "numeric"
    return "text"


def parse_answer(value: Any, target_answer: Any = None, answer_mode: str = "auto") -> Optional[str]:
    text = normalize_text(value)
    mode = infer_answer_mode(target_answer, answer_mode)

    if mode in ("code",):
        return extract_code_block(value)

    if mode == "math":
        return math_get_predict(text)

    if mode == "choice":
        match = CHOICE_ANSWER_RE.search(text)
        if match:
            return match.group(1).upper()
        return None

    if mode == "numeric":
        marker_idx = text.upper().find("FINAL_ANSWER")
        search_text = text[marker_idx:] if marker_idx >= 0 else text
        matches = NUMBER_RE.findall(search_text)
        if not matches:
            return None
        return normalize_numeric_answer(matches[-1])

    if mode == "text":
        marker_idx = text.upper().find("FINAL_ANSWER")
        if marker_idx < 0:
            return None
        tail = text[marker_idx:].split(":", 1)
        if len(tail) < 2:
            return None
        return tail[1].strip().splitlines()[0].strip()

    raise ValueError(f"Unsupported answer mode: {answer_mode}")


def is_correct_answer(
    answer: Optional[str],
    target_answer: Any,
    answer_mode: str,
    subject: Any = None,
) -> Optional[bool]:
    if answer is None:
        return None
    mode = infer_answer_mode(target_answer, answer_mode)
    if mode in ("code",):
        if _CODE_GRADER is None:
            return None
        return _CODE_GRADER.grade(answer, subject, target_answer)
    target = str(target_answer or "").strip()
    if mode == "math":
        return compare_math_answers(answer, target)
    if mode == "choice":
        return answer.upper() == target.upper()
    if mode == "numeric":
        return normalize_numeric_answer(answer) == normalize_numeric_answer(target)
    return answer.strip() == target.strip()


def majority_vote(answers: Iterable[Optional[str]]) -> Tuple[Optional[str], int, bool]:
    counts = Counter(answer for answer in answers if answer is not None)
    if not counts:
        return None, 0, False
    max_count = max(counts.values())
    winners = sorted(answer for answer, count in counts.items() if count == max_count)
    return winners[0], max_count, len(winners) > 1


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_trace_files(run_dir: str, trace_dir: Optional[str]) -> List[str]:
    root = trace_dir or os.path.join(run_dir, "traces")
    paths = sorted(glob.glob(os.path.join(root, "*_trace.json")))
    if not paths:
        raise FileNotFoundError(f"No trace files found under {root}")
    return paths


def trace_agent_num(path: str) -> Optional[int]:
    """Read the graph agent_num (falling back to node_count) for a trace file."""
    try:
        record = load_json(path)
    except (OSError, ValueError):
        return None
    graph = record.get("graph") or {}
    value = graph.get("agent_num")
    if value is None:
        signature = graph.get("graph_signature") or {}
        value = signature.get("node_count")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def filter_trace_files_by_agents(paths: List[str], max_agents: int) -> List[str]:
    max_agents = int(max_agents or 0)
    if max_agents <= 0:
        return paths
    kept, dropped = [], 0
    for path in paths:
        agent_num = trace_agent_num(path)
        if agent_num is not None and agent_num > max_agents:
            dropped += 1
            continue
        kept.append(path)
    print(f"[max_agents={max_agents}] dropped {dropped} oversize trace files "
          f"(agent_num > {max_agents}); kept {len(kept)}.")
    return kept


def read_records_csv(path: str) -> Dict[Tuple[int, int], Dict[str, str]]:
    if not os.path.exists(path):
        return {}
    records: Dict[Tuple[int, int], Dict[str, str]] = {}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (int(row.get("dataset_idx", "")), int(row.get("candidate_idx", "")))
            except ValueError:
                continue
            records[key] = row
    return records


def index_node_ids(agent_events: List[Dict[str, Any]]) -> Dict[str, int]:
    node_ids: List[str] = []
    for event in sorted(
        agent_events,
        key=lambda item: (
            int(item.get("round_idx") or 0),
            int(item.get("step_idx") or 0),
            str(item.get("node_id") or ""),
        ),
    ):
        node_id = str(event.get("node_id") or "")
        if node_id and node_id not in node_ids:
            node_ids.append(node_id)
    return {node_id: idx for idx, node_id in enumerate(node_ids)}


def event_source_ids(event: Dict[str, Any], prefix: str) -> List[str]:
    ids: List[str] = []
    for key in (f"{prefix}_source_ids", f"{prefix}_predecessor_ids"):
        value = event.get(key)
        if isinstance(value, list):
            ids.extend(str(item) for item in value)
    seen = set()
    deduped = []
    for item in ids:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def transition_label(prev_correct: Optional[bool], cur_correct: Optional[bool]) -> str:
    if prev_correct is None or cur_correct is None:
        return ""
    return ("R" if prev_correct else "W") + "->" + ("R" if cur_correct else "W")


def weak_gate_label(src_correct: Optional[bool], dst_transition: str) -> str:
    if src_correct is True and dst_transition == "W->R":
        return "helpful"
    if src_correct is False and dst_transition == "R->W":
        return "harmful"
    if dst_transition in {"W->R", "R->W"}:
        return "ambiguous"
    if dst_transition in {"R->R", "W->W"}:
        return "neutral"
    return ""


def graph_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    graph = record.get("graph") or {}
    signature = graph.get("graph_signature") or {}
    return {
        "mode": graph.get("mode"),
        "agent_num": graph.get("agent_num"),
        "budget": graph.get("budget"),
        "role_policy": graph.get("role_policy"),
        "role_source_name": graph.get("role_source_name"),
        "role_ordering": graph.get("role_ordering"),
        "topology_position_note": graph.get("topology_position_note"),
        "layered_position_policy": graph.get("layered_position_policy"),
        "selected_roles": graph.get("selected_roles") or signature.get("roles") or [],
        "graph_roles": signature.get("roles") or [],
        "graph_edges": signature.get("edges") or [],
        "node_count": signature.get("node_count"),
        "edge_count": signature.get("edge_count"),
        "role_selection_metadata": graph.get("role_selection_metadata") or {},
    }


def make_trace_id(record: Dict[str, Any], path: str) -> str:
    dataset_idx = record.get("dataset_idx")
    candidate_idx = record.get("candidate_idx")
    repeat_idx = record.get("repeat_idx")
    if dataset_idx is not None and candidate_idx is not None and repeat_idx is not None:
        return f"q{int(dataset_idx):04d}_c{int(candidate_idx):03d}_r{int(repeat_idx):02d}"
    return os.path.basename(path).replace("_trace.json", "")


def collect_trace_signals(
    path: str,
    records_by_candidate: Dict[Tuple[int, int], Dict[str, str]],
    answer_mode: str,
    include_text: bool,
) -> Dict[str, Any]:
    record = load_json(path)
    trace_id = make_trace_id(record, path)
    target_answer = record.get("target_answer")
    mode = infer_answer_mode(target_answer, answer_mode)
    graph = graph_metadata(record)
    agent_events = [event for event in record.get("trace_events", []) if event.get("phase") == "agent"]
    decision_events = [event for event in record.get("trace_events", []) if event.get("phase") == "decision"]
    node_index_by_id = index_node_ids(agent_events)
    by_node_round: Dict[Tuple[str, int], Dict[str, Any]] = {}
    by_round_answers: Dict[int, List[Optional[str]]] = defaultdict(list)
    marker_counts = Counter()
    node_rows = []

    dataset_idx = int(record.get("dataset_idx")) if record.get("dataset_idx") is not None else None
    candidate_idx = int(record.get("candidate_idx")) if record.get("candidate_idx") is not None else None
    repeat_idx = int(record.get("repeat_idx")) if record.get("repeat_idx") is not None else None
    record_row = records_by_candidate.get((dataset_idx, candidate_idx), {}) if dataset_idx is not None and candidate_idx is not None else {}

    common = {
        "trace_id": trace_id,
        "trace_file": os.path.basename(path),
        "dataset": record.get("dataset"),
        "domain": record.get("domain"),
        "subject": record.get("subject"),
        "dataset_idx": dataset_idx,
        "candidate_idx": candidate_idx,
        "repeat_idx": repeat_idx,
        "target_answer": target_answer,
        "final_predicted_answer": record.get("predicted_answer"),
        "final_is_correct": bool(record.get("is_correct")),
        "answer_mode": mode,
        "num_rounds": record.get("num_rounds"),
        "temporal_mode": record.get("temporal_mode"),
        "final_history_mode": record.get("final_history_mode"),
        "include_self_memory": record.get("include_self_memory"),
        "structured_agent_output": record.get("structured_agent_output"),
        "mode": graph["mode"],
        "agent_num": graph["agent_num"],
        "budget": graph["budget"],
        "role_policy": graph["role_policy"],
        "role_source_name": graph["role_source_name"],
        "node_count": graph["node_count"],
        "edge_count": graph["edge_count"],
    }

    for event_idx, event in enumerate(agent_events):
        node_id = str(event.get("node_id") or "")
        round_idx = int(event.get("round_idx") or 0)
        answer = parse_answer(event.get("outputs"), target_answer, mode)
        is_correct = is_correct_answer(answer, target_answer, mode, subject=record.get("subject"))
        by_round_answers[round_idx].append(answer)

        public_has_marker = has_marker(event.get("public_outputs"))
        spatial_has_marker = has_marker(event.get("spatial_info"))
        temporal_has_marker = has_marker(event.get("temporal_info"))
        marker_counts["agent_output_marker"] += int(has_marker(event.get("outputs")))
        marker_counts["public_output_marker"] += int(public_has_marker)
        marker_counts["spatial_info_marker"] += int(spatial_has_marker)
        marker_counts["temporal_info_marker"] += int(temporal_has_marker)
        marker_counts["missing_answer"] += int(answer is None)

        row = {
            **common,
            "event_idx": event_idx,
            "round_idx": round_idx,
            "step_idx": event.get("step_idx"),
            "node_id": node_id,
            "node_index": node_index_by_id.get(node_id),
            "node_name": event.get("node_name"),
            "agent_name": event.get("agent_name"),
            "role": event.get("role"),
            "agent_answer": answer,
            "agent_is_correct": is_correct,
            "public_output_has_marker": public_has_marker,
            "spatial_info_has_marker": spatial_has_marker,
            "temporal_info_has_marker": temporal_has_marker,
            "spatial_source_ids": event_source_ids(event, "spatial"),
            "temporal_source_ids": event_source_ids(event, "temporal"),
            "spatial_source_count": len(event_source_ids(event, "spatial")),
            "temporal_source_count": len(event_source_ids(event, "temporal")),
            "raw_output_chars": len(normalize_text(event.get("outputs"))),
            "public_output_chars": len(normalize_text(event.get("public_outputs"))),
        }
        if include_text:
            row["raw_output"] = normalize_text(event.get("outputs"))
            row["public_output"] = normalize_text(event.get("public_outputs"))
        else:
            row["raw_output_snippet"] = compact_text(event.get("outputs"))
            row["public_output_snippet"] = compact_text(event.get("public_outputs"))

        by_node_round[(node_id, round_idx)] = row
        node_rows.append(row)

    for row in node_rows:
        node_id = row["node_id"]
        round_idx = row["round_idx"]
        prev = by_node_round.get((node_id, round_idx - 1))
        prev_answer = prev.get("agent_answer") if prev else None
        prev_correct = prev.get("agent_is_correct") if prev else None
        row["prev_round_answer"] = prev_answer
        row["prev_round_is_correct"] = prev_correct
        row["answer_changed_from_prev"] = (
            prev_answer is not None and row["agent_answer"] is not None and prev_answer != row["agent_answer"]
        )
        row["node_transition_from_prev"] = transition_label(prev_correct, row["agent_is_correct"])
        temporal_external_correct = 0
        temporal_external_wrong = 0
        for src_node in row["temporal_source_ids"]:
            if str(src_node) == node_id:
                continue
            src = by_node_round.get((str(src_node), round_idx - 1))
            if src is None or src.get("agent_is_correct") is None:
                continue
            if src["agent_is_correct"]:
                temporal_external_correct += 1
            else:
                temporal_external_wrong += 1
        spatial_correct = 0
        spatial_wrong = 0
        for src_node in row["spatial_source_ids"]:
            src = by_node_round.get((str(src_node), round_idx))
            if src is None or src.get("agent_is_correct") is None:
                continue
            if src["agent_is_correct"]:
                spatial_correct += 1
            else:
                spatial_wrong += 1
        row["temporal_external_correct_source_count"] = temporal_external_correct
        row["temporal_external_wrong_source_count"] = temporal_external_wrong
        row["has_correct_external_temporal_source"] = temporal_external_correct > 0
        row["has_wrong_external_temporal_source"] = temporal_external_wrong > 0
        row["spatial_correct_source_count"] = spatial_correct
        row["spatial_wrong_source_count"] = spatial_wrong

    round_rows = []
    for round_idx in sorted(by_round_answers):
        majority_answer, majority_count, has_tie = majority_vote(by_round_answers[round_idx])
        majority_correct = is_correct_answer(majority_answer, target_answer, mode, subject=record.get("subject"))
        round_rows.append({
            **common,
            "round_idx": round_idx,
            "round_majority_answer": majority_answer,
            "round_majority_count": majority_count,
            "round_majority_has_tie": has_tie,
            "round_majority_is_correct": majority_correct,
            "num_agent_answers": len([answer for answer in by_round_answers[round_idx] if answer is not None]),
            "num_missing_agent_answers": len([answer for answer in by_round_answers[round_idx] if answer is None]),
        })

    edge_rows = []
    for dst in node_rows:
        dst_node = dst["node_id"]
        dst_round = dst["round_idx"]
        dst_transition = dst["node_transition_from_prev"]
        for edge_kind, source_round, source_ids in [
            ("spatial", dst_round, dst["spatial_source_ids"]),
            ("temporal", dst_round - 1, dst["temporal_source_ids"]),
        ]:
            if source_round <= 0:
                continue
            for src_node in source_ids:
                src = by_node_round.get((str(src_node), source_round))
                src_answer = src.get("agent_answer") if src else None
                src_correct = src.get("agent_is_correct") if src else None
                is_self_edge = str(src_node) == dst_node
                label = "self_memory" if is_self_edge and edge_kind == "temporal" else weak_gate_label(
                    src_correct,
                    dst_transition,
                )
                edge_rows.append({
                    **common,
                    "edge_kind": edge_kind,
                    "is_self_edge": is_self_edge,
                    "src_node_id": str(src_node),
                    "src_node_index": node_index_by_id.get(str(src_node)),
                    "src_round_idx": source_round,
                    "src_role": src.get("role") if src else None,
                    "src_answer": src_answer,
                    "src_is_correct": src_correct,
                    "dst_node_id": dst_node,
                    "dst_node_index": dst["node_index"],
                    "dst_round_idx": dst_round,
                    "dst_role": dst["role"],
                    "dst_prev_answer": dst["prev_round_answer"],
                    "dst_prev_is_correct": dst["prev_round_is_correct"],
                    "dst_answer": dst["agent_answer"],
                    "dst_is_correct": dst["agent_is_correct"],
                    "dst_transition_from_prev": dst_transition,
                    "weak_gate_label": label,
                })

    dialogue_output_marker = 0
    dialogue_raw_marker = 0
    for event in decision_events:
        raw_input = event.get("raw_input") or {}
        history = raw_input.get("dialogue_history", []) if isinstance(raw_input, dict) else []
        for item in history:
            dialogue_output_marker += int(has_marker(item.get("outputs")))
            dialogue_raw_marker += int(has_marker(item.get("raw_outputs")))
    marker_counts["dialogue_history_output_marker"] += dialogue_output_marker
    marker_counts["dialogue_history_raw_marker"] += dialogue_raw_marker

    return {
        "trace_record": record,
        "record_row": record_row,
        "common": common,
        "graph": graph,
        "node_rows": node_rows,
        "edge_rows": edge_rows,
        "round_rows": round_rows,
        "marker_counts": dict(marker_counts),
    }


def bool_to_int(value: Optional[bool]) -> Optional[int]:
    if value is None:
        return None
    return int(bool(value))


def summarize_candidates(trace_results: List[Dict[str, Any]], gain_lambda: float) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = defaultdict(list)
    for result in trace_results:
        common = result["common"]
        grouped[(common["dataset_idx"], common["candidate_idx"])].append(result)

    rows = []
    for (dataset_idx, candidate_idx), results in sorted(grouped.items(), key=lambda item: item[0]):
        first = results[0]
        common = first["common"]
        graph = first["graph"]
        repeat_count = len(results)
        round_correct_counts = Counter()
        round_total_counts = Counter()
        round_tie_counts = Counter()

        for result in results:
            for row in result["round_rows"]:
                round_idx = int(row["round_idx"])
                if row["round_majority_is_correct"] is not None:
                    round_total_counts[round_idx] += 1
                    round_correct_counts[round_idx] += int(row["round_majority_is_correct"])
                round_tie_counts[round_idx] += int(row["round_majority_has_tie"])

        r1_correct = round_correct_counts.get(1, 0)
        r3_correct = round_correct_counts.get(3, 0)
        r1_valid = round_total_counts.get(1, 0)
        r2_valid = round_total_counts.get(2, 0)
        r3_valid = round_total_counts.get(3, 0)
        r1_acc = r1_correct / repeat_count if repeat_count else 0.0
        r2_acc = round_correct_counts.get(2, 0) / repeat_count if repeat_count else 0.0
        r3_acc = r3_correct / repeat_count if repeat_count else 0.0
        gain_score = r3_acc - r1_acc
        final_correct_count = sum(int(result["common"]["final_is_correct"]) for result in results)
        reliability = final_correct_count / repeat_count if repeat_count else 0.0
        rows.append({
            "dataset_idx": dataset_idx,
            "candidate_idx": candidate_idx,
            "dataset": common["dataset"],
            "domain": common["domain"],
            "subject": common["subject"],
            "target_answer": common["target_answer"],
            "mode": common["mode"],
            "agent_num": common["agent_num"],
            "budget": common["budget"],
            "role_policy": common["role_policy"],
            "node_count": common["node_count"],
            "edge_count": common["edge_count"],
            "selected_roles": json_dumps(graph["selected_roles"]),
            "graph_roles": json_dumps(graph["graph_roles"]),
            "graph_edges": json_dumps(graph["graph_edges"]),
            "repeat_count": repeat_count,
            "final_correct_count": final_correct_count,
            "reliability": reliability,
            "round1_majority_correct_count": r1_correct,
            "round1_majority_valid_count": r1_valid,
            "round1_majority_accuracy": r1_acc,
            "round2_majority_correct_count": round_correct_counts.get(2, 0),
            "round2_majority_valid_count": r2_valid,
            "round2_majority_accuracy": r2_acc,
            "round3_majority_correct_count": r3_correct,
            "round3_majority_valid_count": r3_valid,
            "round3_majority_accuracy": r3_acc,
            "gain_score": gain_score,
            "gain_correct_count_delta": r3_correct - r1_correct,
            "positive_gain": gain_score > 0,
            "negative_gain": gain_score < 0,
            "round1_tie_count": round_tie_counts.get(1, 0),
            "round2_tie_count": round_tie_counts.get(2, 0),
            "round3_tie_count": round_tie_counts.get(3, 0),
            "sft_weight_signal": reliability + gain_lambda * gain_score,
        })
    return rows


def summarize_roles(node_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[Tuple[str, Any], Dict[str, Any]] = defaultdict(lambda: {
        "total": 0,
        "correct": 0,
        "missing": 0,
        "transitions": Counter(),
    })
    for row in node_rows:
        key = (str(row.get("role") or ""), row.get("round_idx"))
        bucket = buckets[key]
        bucket["total"] += 1
        if row.get("agent_is_correct") is None:
            bucket["missing"] += 1
        else:
            bucket["correct"] += int(row["agent_is_correct"])
        if row.get("node_transition_from_prev"):
            bucket["transitions"][row["node_transition_from_prev"]] += 1

    rows = []
    for (role, round_idx), bucket in sorted(buckets.items(), key=lambda item: (item[0][0], int(item[0][1] or 0))):
        total_answered = bucket["total"] - bucket["missing"]
        rows.append({
            "role": role,
            "round_idx": round_idx,
            "total_events": bucket["total"],
            "answered_events": total_answered,
            "missing_answer_events": bucket["missing"],
            "correct_events": bucket["correct"],
            "accuracy": bucket["correct"] / total_answered if total_answered else 0.0,
            "transition_R_to_R": bucket["transitions"].get("R->R", 0),
            "transition_R_to_W": bucket["transitions"].get("R->W", 0),
            "transition_W_to_R": bucket["transitions"].get("W->R", 0),
            "transition_W_to_W": bucket["transitions"].get("W->W", 0),
        })
    return rows


def summarize_overall(
    run_dir: str,
    trace_files: List[str],
    trace_results: List[Dict[str, Any]],
    candidate_rows: List[Dict[str, Any]],
    node_rows: List[Dict[str, Any]],
    edge_rows: List[Dict[str, Any]],
    answer_mode: str,
) -> Dict[str, Any]:
    marker_counts = Counter()
    for result in trace_results:
        marker_counts.update(result["marker_counts"])

    candidate_gain_counts = Counter(
        "positive" if row["gain_score"] > 0 else "negative" if row["gain_score"] < 0 else "zero"
        for row in candidate_rows
    )
    edge_label_counts = Counter(row.get("weak_gate_label") or "" for row in edge_rows)
    transition_counts = Counter(row.get("node_transition_from_prev") or "" for row in node_rows)
    round_majority = defaultdict(lambda: [0, 0])
    for result in trace_results:
        for row in result["round_rows"]:
            if row["round_majority_is_correct"] is None:
                continue
            round_majority[int(row["round_idx"])][1] += 1
            round_majority[int(row["round_idx"])][0] += int(row["round_majority_is_correct"])

    input_summary_path = os.path.join(run_dir, "summary.json")
    input_summary = load_json(input_summary_path) if os.path.exists(input_summary_path) else {}
    return {
        "extractor_version": EXTRACTOR_VERSION,
        "run_dir": run_dir,
        "trace_dir": os.path.dirname(trace_files[0]) if trace_files else "",
        "answer_mode": answer_mode,
        "input_summary": input_summary,
        "num_trace_files": len(trace_files),
        "num_candidates": len(candidate_rows),
        "num_node_rows": len(node_rows),
        "num_edge_rows": len(edge_rows),
        "marker_counts": dict(marker_counts),
        "candidate_gain_counts": dict(candidate_gain_counts),
        "weak_gate_label_counts": dict(edge_label_counts),
        "node_transition_counts": dict(transition_counts),
        "round_majority": {
            str(round_idx): {
                "correct": counts[0],
                "total": counts[1],
                "accuracy": counts[0] / counts[1] if counts[1] else 0.0,
            }
            for round_idx, counts in sorted(round_majority.items())
        },
    }


def flatten_for_csv(row: Dict[str, Any]) -> Dict[str, Any]:
    flat = {}
    for key, value in row.items():
        if isinstance(value, bool):
            flat[key] = int(value)
        elif isinstance(value, (dict, list, tuple)):
            flat[key] = json_dumps(value)
        else:
            flat[key] = value
    return flat


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    flat_rows = [flatten_for_csv(row) for row in rows]
    fieldnames = sorted({key for row in flat_rows for key in row})
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract reproducible correction, role reliability, and communication gate signals from trace JSON files."
    )
    parser.add_argument("--run_dir", required=True, help="Pool run directory containing summary.json, records.csv, and traces/.")
    parser.add_argument("--trace_dir", default=None, help="Optional trace directory override.")
    parser.add_argument("--output_dir", default=None, help="Defaults to <run_dir>/trace_signals.")
    parser.add_argument("--answer_mode", choices=["auto", "choice", "numeric", "text", "code", "math"], default="auto")
    parser.add_argument("--humaneval_data", default=None,
                        help="Path to humaneval-py.jsonl (with `name`, `entry_point`, `test`).")
    parser.add_argument("--code_timeout", type=float, default=8.0,
                        help="Per-node code execution timeout in seconds (code mode only).")
    parser.add_argument("--gain_lambda", type=float, default=0.5)
    parser.add_argument("--include_text", action="store_true", help="Write full raw/public outputs in node_signals.jsonl.")
    parser.add_argument("--max_agents", type=int, default=0,
                        help="skip trace files whose graph agent_num exceeds this value (0 = no filter).")
    args = parser.parse_args()

    if args.answer_mode == "code":
        if not args.humaneval_data:
            parser.error("--answer_mode code requires --humaneval_data <humaneval-py.jsonl>")
        set_code_grader(CodeGrader(args.humaneval_data, timeout=args.code_timeout))

    run_dir = os.path.abspath(args.run_dir)
    output_dir = os.path.abspath(args.output_dir or os.path.join(run_dir, "trace_signals"))
    trace_files = load_trace_files(run_dir, args.trace_dir)
    trace_files = filter_trace_files_by_agents(trace_files, args.max_agents)
    records_by_candidate = read_records_csv(os.path.join(run_dir, "records.csv"))

    trace_results = [
        collect_trace_signals(path, records_by_candidate, args.answer_mode, args.include_text)
        for path in trace_files
    ]
    node_rows = [row for result in trace_results for row in result["node_rows"]]
    edge_rows = [row for result in trace_results for row in result["edge_rows"]]
    round_rows = [row for result in trace_results for row in result["round_rows"]]
    candidate_rows = summarize_candidates(trace_results, args.gain_lambda)
    role_rows = summarize_roles(node_rows)
    summary = summarize_overall(
        run_dir=run_dir,
        trace_files=trace_files,
        trace_results=trace_results,
        candidate_rows=candidate_rows,
        node_rows=node_rows,
        edge_rows=edge_rows,
        answer_mode=args.answer_mode,
    )

    write_csv(os.path.join(output_dir, "candidate_signals.csv"), candidate_rows)
    write_csv(os.path.join(output_dir, "role_reliability.csv"), role_rows)
    write_csv(os.path.join(output_dir, "round_signals.csv"), round_rows)
    write_jsonl(os.path.join(output_dir, "node_signals.jsonl"), node_rows)
    write_jsonl(os.path.join(output_dir, "edge_signals.jsonl"), edge_rows)
    with open(os.path.join(output_dir, "signal_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)

    print(f"Trace files: {len(trace_files)}")
    print(f"Candidates: {len(candidate_rows)}")
    print(f"Node rows: {len(node_rows)}")
    print(f"Edge rows: {len(edge_rows)}")
    print(f"Output dir: {output_dir}")
    print(f"Marker counts: {summary['marker_counts']}")


if __name__ == "__main__":
    main()
