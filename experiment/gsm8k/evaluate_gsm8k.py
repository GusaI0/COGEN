import os
import csv
import json
import math
import time
import random
import torch
import numpy as np
import argparse
import asyncio
from tqdm import tqdm
from typing import Iterator, List, Any, Dict
import sys
import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from mas_framework.utils.globals import Cost, PromptTokens, CompletionTokens
from mas_framework.llm.embedding_loader import get_sentence_transformer
from mas_framework.tools.reader.readers import JSONLReader
from mas_framework.graph.graph import TestGraph
from experiment.utils import load_model, generate_graph, convert_to_pyg_graph, run_test_graph_with_metrics
from datasets.gsm8k_dataset import gsm_data_process, gsm_get_predict
from experiment.gsm8k.finetune_gsm8k import setup_environment
from experiment.gsm8k.path_utils import get_run_paths
from experiment.gsm8k.gsm8k_prompt_set import ROLE_DESCRIPTION


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model on GSM8K")
    parser.add_argument('--model_path', type=str,
                        default='output/xxxx',
                        help="Path to trained model directory")
    parser.add_argument('--checkpoint_name', type=str, default=None,
                        help="Optional checkpoint filename to load from model_path.")
    parser.add_argument('--dataset_path', type=str,
                        default='../../datasets/gsm8k/gsm8k.jsonl',
                        help="Path to GSM8K dataset JSONL file")
    parser.add_argument('--task_split_path', type=str,
                        default=None,
                        help="Path to task split JSON file")
    parser.add_argument('--llm_name', type=str, default="Qwen3-8B-Mindie",
                        help="Name of the LLM to use")
    parser.add_argument('--decision_method', type=str, default="FinalRefer",
                        help="Decision method for the final node")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['MathSolver'],
                        help='List of agent names used to resolve the run tag')
    parser.add_argument('--num_rounds', type=int, default=3,
                        help="Number of inference rounds during evaluation")
    parser.add_argument('--temporal_mode', type=str, default='spatial',
                        choices=['none', 'self', 'spatial', 'full'],
                        help="Temporal memory mode for TestGraph rounds.")
    parser.add_argument('--final_history_mode', type=str, default='last',
                        choices=['none', 'full', 'last'],
                        help="How much dialogue history to pass to the final decision node (none/full/last).")
    parser.add_argument('--include_self_memory', action=argparse.BooleanOptionalAction, default=True,
                        help="Also feed each agent its own previous-round output.")
    parser.add_argument('--run_tag', type=str, default=None,
                        help="Optional override for the auto-generated run tag")
    parser.add_argument('--output_file', type=str,
                        default='gsm8k_eval_results.jsonl',
                        help="File to save evaluation results")
    parser.add_argument('--summary_log_file', type=str,
                        default='./res_logs/evaluation_summary.jsonl',
                        help="Log file to append evaluation summary")
    parser.add_argument('--limit', type=int, default=None,
                        help="Limit number of samples to evaluate")
    parser.add_argument('--eval_batch_size', type=int, default=48,
                        help="Parallel batch size during evaluation")
    parser.add_argument('--eval_concurrency', type=int, default=None,
                        help="Max concurrent graph executions per batch (None = no cap).")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    parser.add_argument('--execution_mode', type=str, default='metrics',
                        choices=['metrics', 'legacy'],
                        help="Execution mode: 'metrics' or 'legacy'.")
    # --- observability ---
    parser.add_argument('--save_generated_graphs_dir', type=str, default=None,
                        help="Optional directory to save generated PyG graphs (.pt) per question during evaluation")
    parser.add_argument('--trace_output_dir', type=str, default=None,
                        help="Optional directory to save per-question node input/output traces as JSON")
    parser.add_argument('--detail_output_dir', type=str, default='./res_logs/details',
                        help="Directory for per-run detailed CSV files (used when --detail_file is not set)")
    parser.add_argument('--detail_file', type=str, default=None,
                        help="Optional explicit path for the detailed per-question CSV output")
    parser.add_argument('--resume_trace_dir', type=str, default=None,
                        help="Resume a crashed eval from an existing trace dir.")
    parser.add_argument('--resume_execute_from_gidx', type=int, default=None,
                        help="First global_idx to re-execute when resuming (auto-detected if omitted).")
    args = parser.parse_args()
    # Non-mainline knobs fixed to their mainline defaults.
    args.decision_dedup_spatial = False
    return args


def resolve_checkpoint_name(model_path, checkpoint_name=None, prefer_ef=True):
    if checkpoint_name:
        return checkpoint_name
    candidates = (
        ["weighted_ef_best_model.pth", "ef_best_model.pth", "best_model.pth"]
        if prefer_ef else
        ["best_model.pth", "weighted_ef_best_model.pth", "ef_best_model.pth"]
    )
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


def _resume_trace_path(trace_dir, detail_id):
    return os.path.join(trace_dir, f"q{_slugify(str(detail_id))}_trace.json")


def reconstruct_graph_from_trace(trace, role_constraints_dict):
    """Rebuild the exact nx.DiGraph that model.sample produced, from a saved trace.

    Used by the resume path (--resume_trace_dir): the saved graph is reproducible
    run-to-run, so reusing it avoids dependence on RNG state when re-executing a subset.
    """
    import networkx as nx
    g = nx.DiGraph()
    gmeta = trace.get('graph', {})
    roles = list(gmeta.get('generated_roles', []))
    for i, role in enumerate(roles):
        g.add_node(i, role=role, constraint=role_constraints_dict.get(role, ""))
    sig = gmeta.get('graph_signature', '') or ''
    if 'edges=' in sig:
        edge_part = sig.split('edges=', 1)[1]
        for tok in edge_part.split(','):
            tok = tok.strip()
            if not tok:
                continue
            s, d = tok.split('>')
            g.add_edge(int(s), int(d))
    g.graph['mode'] = gmeta.get('generated_mode', 'Generated')
    g.graph['roles'] = roles
    return g


def detect_resume_boundary(trace_dir, test_indices, batch_size, bad_rate=0.5):
    """Auto-detect the crash boundary (first global_idx to re-execute) from a trace dir.
    """
    n = len(test_indices)
    solved = [None] * n
    for gidx in range(n):
        p = _resume_trace_path(trace_dir, test_indices[gidx])
        if os.path.exists(p):
            try:
                with open(p) as f:
                    solved[gidx] = bool(json.load(f).get('is_solved'))
            except Exception:
                solved[gidx] = None
    num_batches = math.ceil(n / batch_size)
    rate = []
    for b in range(num_batches):
        seg = [solved[g] for g in range(b * batch_size, min((b + 1) * batch_size, n))
               if solved[g] is not None]
        rate.append(sum(seg) / len(seg) if seg else 0.0)
    b = num_batches - 1
    if not rate or rate[b] >= bad_rate:
        return None
    while b > 0 and rate[b - 1] < bad_rate:
        b -= 1
    return b * batch_size


def build_detail_file_path(args):
    if args.detail_file:
        return args.detail_file
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    model_slug = _slugify(os.path.basename(os.path.normpath(args.model_path)))
    checkpoint_slug = _slugify(os.path.splitext(args.resolved_checkpoint_name)[0])
    filename = f"{timestamp}__{model_slug}__{checkpoint_slug}.csv"
    return os.path.join(args.detail_output_dir, filename)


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


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_generated_pyg_graph(pyg_data, graph, args, detail_id, task_text):
    if not args.save_generated_graphs_dir:
        return
    os.makedirs(args.save_generated_graphs_dir, exist_ok=True)
    pyg_data.question = task_text
    pyg_data.question_id = detail_id
    pyg_data.model_path = args.model_path
    pyg_data.checkpoint_name = args.resolved_checkpoint_name
    pyg_data.generated_budget = graph_budget_label(graph)
    pyg_data.generated_signature = graph_signature(graph)
    pyg_data.generated_roles = graph.graph.get('roles', [])
    filename = (
        f"q{_slugify(str(detail_id))}"
        f"_n{graph.number_of_nodes()}"
        f"_e{graph.number_of_edges()}.pt"
    )
    torch.save(pyg_data, os.path.join(args.save_generated_graphs_dir, filename))


def save_trace_json(args, detail_id, task_id, task_text, generated_graph,
                    trace_events, execution_result, predicted_answer, true_answer, is_solved):
    if not args.trace_output_dir:
        return
    os.makedirs(args.trace_output_dir, exist_ok=True)
    trace_record = {
        "dataset": "gsm8k",
        "id": detail_id,
        "task_id": task_id,
        "question": task_text,
        "true_answer": true_answer,
        "predicted_answer": predicted_answer,
        "is_solved": bool(is_solved),
        "model_path": args.model_path,
        "checkpoint_name": args.resolved_checkpoint_name,
        "llm_name": args.llm_name,
        "decision_method": args.decision_method,
        "num_rounds": args.num_rounds,
        "temporal_mode": args.temporal_mode,
        "final_history_mode": args.final_history_mode,
        "include_self_memory": args.include_self_memory,
        "decision_dedup_spatial": args.decision_dedup_spatial,
        "execution_result": _json_safe(execution_result),
        "graph": {
            "node_count": generated_graph.number_of_nodes(),
            "edge_count": generated_graph.number_of_edges(),
            "generated_mode": generated_graph.graph.get('mode', 'Generated'),
            "generated_budget": graph_budget_label(generated_graph),
            "generated_roles": generated_graph.graph.get('roles', []),
            "graph_signature": graph_signature(generated_graph),
        },
        "trace_events": _json_safe(trace_events or []),
    }
    filename = os.path.join(args.trace_output_dir, f"q{_slugify(str(detail_id))}_trace.json")
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(trace_record, f, ensure_ascii=False, indent=2)


def write_to_csv(
        data: List[Dict],
        filename: str,
        fieldnames: List[str] = [
            "dataset", "id", "task_id", "question", "mode",
            "true_answer", "predicted_answer", "is_solved",
            "llm_name", "decision_method", "num_rounds",
            "model_path", "checkpoint_name",
            "cost", "prompt_tokens", "completion_tokens", "total_tokens",
            "latency", "execution_error",
            "node_count", "edge_count", "generated_mode", "generated_budget",
            "generated_roles", "graph_signature",
        ],
):
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    file_exists = os.path.isfile(filename)
    with open(filename, mode='a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
        if not file_exists:
            writer.writeheader()
        for row in data:
            writer.writerow(row)


async def main(ef=True):
    args = parse_args()
    setup_environment(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    path_config = get_run_paths(
        llm_name=args.llm_name,
        num_rounds=args.num_rounds,
        decision_method=args.decision_method,
        agent_names=args.agent_names,
        run_tag=args.run_tag,
    )
    args.run_tag = path_config["run_tag"]
    if not args.task_split_path:
        args.task_split_path = path_config["task_split_file"]
    print(f"Using run tag: {args.run_tag}")
    print(f"Using task split file: {args.task_split_path}")

    Cost.instance().reset()
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()

    print("Loading model and tools...")
    args.resolved_checkpoint_name = resolve_checkpoint_name(
        args.model_path,
        checkpoint_name=args.checkpoint_name,
        prefer_ef=ef,
    )
    args.model_name = os.path.splitext(os.path.basename(args.resolved_checkpoint_name))[0]
    print(f"checkpoint_name {args.resolved_checkpoint_name}")
    args.detail_file = build_detail_file_path(args)
    print(f"Detailed CSV will be saved to: {args.detail_file}")

    simple_ar_model = load_model(args.model_path, ef=ef, checkpoint_name=args.resolved_checkpoint_name)
    simple_ar_model.eval()
    sentence_model = get_sentence_transformer()
    role_constraints_dict = ROLE_DESCRIPTION

    full_dataset_raw = JSONLReader.parse_file(args.dataset_path)
    full_dataset = gsm_data_process(full_dataset_raw)

    if not os.path.exists(args.task_split_path):
        raise FileNotFoundError(f"Task split file '{args.task_split_path}' not found. Run cold_start_gsm8k.py first.")
    with open(args.task_split_path, 'r') as f:
        task_split = json.load(f)
    test_indices = task_split.get('test_indices')
    if not test_indices:
        raise ValueError("Task split file does not contain 'test_indices'.")

    dataset = [full_dataset[i] for i in test_indices]
    if args.limit:
        dataset = dataset[:args.limit]
    print(f"Loaded {len(dataset)} GSM8K test samples for evaluation.")

    total_tasks = len(dataset)
    solved_tasks = 0
    results_list = []

    resume_on = args.resume_trace_dir is not None
    resume_boundary = 0
    carry_prompt_tokens = 0
    carry_completion_tokens = 0
    if resume_on:
        if args.resume_execute_from_gidx is not None:
            resume_boundary = args.resume_execute_from_gidx
        else:
            resume_boundary = detect_resume_boundary(
                args.resume_trace_dir, test_indices, args.eval_batch_size)
            if resume_boundary is None:
                raise RuntimeError(
                    f"--resume_trace_dir given but no trailing crash detected in "
                    f"{args.resume_trace_dir}; pass --resume_execute_from_gidx explicitly.")
            print(f"[resume] auto-detected crash boundary global_idx={resume_boundary} "
                  f"(batch {resume_boundary // args.eval_batch_size + 1})")
        print(f"[resume] resume_trace_dir={args.resume_trace_dir} "
              f"re-executing global_idx >= {resume_boundary}")
        for gidx in range(0, min(resume_boundary, total_tasks)):
            detail_id = test_indices[gidx]
            task_id = f"task_{detail_id}"
            old = json.load(open(_resume_trace_path(args.resume_trace_dir, detail_id)))
            er = old.get('execution_result') or {}
            carry_prompt_tokens += er.get('prompt_tokens') or 0
            carry_completion_tokens += er.get('completion_tokens') or 0
            is_solved_old = bool(old.get('is_solved'))
            if is_solved_old:
                solved_tasks += 1
            g_old = old.get('graph', {})
            results_list.append({
                "task_id": task_id,
                "question": old.get('question'),
                "true_answer": old.get('true_answer'),
                "predicted_answer": old.get('predicted_answer'),
                "raw_response": (er.get('raw_result') if isinstance(er, dict) else None),
                "is_solved": is_solved_old,
                "num_nodes": g_old.get('node_count'),
                "num_edges": g_old.get('edge_count'),
                "resumed": True,
            })
        print(f"[resume] carried prefix gidx 0..{min(resume_boundary, total_tasks) - 1}: "
              f"solved={solved_tasks}, prompt_tok={carry_prompt_tokens}, "
              f"completion_tok={carry_completion_tokens}")

    def eval_loader(data: List[Any], batch_size: int) -> Iterator[List[Any]]:
        records = []
        for record in data:
            records.append(record)
            if len(records) >= batch_size:
                yield records
                records = []
        if records:
            yield records

    num_batches = math.ceil(total_tasks / args.eval_batch_size)

    pbar = tqdm(enumerate(eval_loader(dataset, args.eval_batch_size)),
                total=num_batches, desc="Evaluating model")
    for i_batch, record_batch in pbar:
        answer_jobs = []
        metadata_for_tasks = []
        trace_events_batch = []

        for i_record, record in enumerate(record_batch):
            task_text = record["task"]
            true_answer = record["answer"]
            global_idx = i_batch * args.eval_batch_size + i_record
            task_id = f"task_{test_indices[global_idx]}"
            detail_id = test_indices[global_idx]

            # Resume: prefix already carried before the loop -> skip entirely.
            if resume_on and global_idx < resume_boundary:
                continue

            try:
                if resume_on:
                    # Reuse the exact saved graph (roles+edges) instead of model.sample,
                    # so the re-run topology is identical without touching the RNG stream.
                    old = json.load(open(_resume_trace_path(args.resume_trace_dir, detail_id)))
                    generated_graph = reconstruct_graph_from_trace(old, role_constraints_dict)
                    if generated_graph.number_of_nodes() == 0:
                        raise RuntimeError("Resume graph reconstruction failed (no nodes).")
                else:
                    task_embedding = torch.tensor(
                        sentence_model.encode(task_text),
                        device=simple_ar_model.args.device
                    ).float()

                    generated_graphs = generate_graph(
                        simple_ar_model, task_embedding,
                        role_constraints_dict, global_idx
                    )
                    if not generated_graphs:
                        raise RuntimeError("Graph generation failed.")

                    generated_graph = generated_graphs[0]
                pyg_data = convert_to_pyg_graph(generated_graph, task_text)
                save_generated_pyg_graph(pyg_data, generated_graph, args, detail_id, task_text)

                tg = TestGraph(
                    domain="gsm8k",
                    llm_name=args.llm_name,
                    decision_method=args.decision_method,
                    pyg_data=pyg_data,
                    temporal_mode=args.temporal_mode,
                    final_history_mode=args.final_history_mode,
                    include_self_memory=args.include_self_memory,
                    decision_dedup_spatial=args.decision_dedup_spatial,
                )
                trace_events = tg.enable_trace() if args.trace_output_dir else None
                trace_events_batch.append(trace_events)

                if args.execution_mode == 'legacy':
                    answer_jobs.append(
                        lambda tg=tg, task_text=task_text: tg.arun({"task": task_text}, num_rounds=args.num_rounds)
                    )
                else:
                    answer_jobs.append(
                        lambda tg=tg, task_text=task_text: run_test_graph_with_metrics(
                            tg, {"task": task_text}, args.num_rounds
                        )
                    )
                metadata_for_tasks.append({
                    "task_id": task_id,
                    "detail_id": detail_id,
                    "task_text": task_text,
                    "true_answer": true_answer,
                    "generated_graph": generated_graph,
                })

            except Exception as e:
                print(f"Error preparing task {task_id}: {e}")
                results_list.append({
                    "task_id": task_id,
                    "question": task_text,
                    "true_answer": true_answer,
                    "predicted_answer": None,
                    "raw_response": None,
                    "is_solved": False,
                    "error": str(e),
                })

        if not answer_jobs:
            continue

        if args.eval_concurrency is not None and args.eval_concurrency > 0:
            raw_results = []
            for start in range(0, len(answer_jobs), args.eval_concurrency):
                raw_results.extend(
                    await asyncio.gather(
                        *(job() for job in answer_jobs[start:start + args.eval_concurrency])
                    )
                )
        else:
            raw_results = await asyncio.gather(*[job() for job in answer_jobs], return_exceptions=True)

        for i, result in enumerate(raw_results):
            meta = metadata_for_tasks[i]
            task_id = meta["task_id"]
            detail_id = meta["detail_id"]
            task_text = meta["task_text"]
            true_answer = meta["true_answer"]
            generated_graph = meta["generated_graph"]
            trace_events = trace_events_batch[i] if i < len(trace_events_batch) else None

            if isinstance(result, Exception):
                print(f"Error executing task {task_id}: {result}")
                results_list.append({
                    "task_id": task_id,
                    "question": task_text,
                    "true_answer": true_answer,
                    "predicted_answer": None,
                    "raw_response": None,
                    "is_solved": False,
                    "error": str(result),
                })
                write_to_csv([{
                    "dataset": "gsm8k", "id": detail_id, "task_id": task_id,
                    "question": task_text, "mode": "COGEN",
                    "true_answer": true_answer, "predicted_answer": None,
                    "is_solved": False,
                    "llm_name": args.llm_name, "decision_method": args.decision_method,
                    "num_rounds": args.num_rounds, "model_path": args.model_path,
                    "checkpoint_name": args.resolved_checkpoint_name,
                    "cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                    "latency": 0.0, "execution_error": str(result),
                    "node_count": generated_graph.number_of_nodes(),
                    "edge_count": generated_graph.number_of_edges(),
                    "generated_mode": generated_graph.graph.get('mode', 'Generated'),
                    "generated_budget": graph_budget_label(generated_graph),
                    "generated_roles": "|".join(generated_graph.graph.get('roles', [])),
                    "graph_signature": graph_signature(generated_graph),
                }], filename=args.detail_file)
                continue

            if args.execution_mode == 'legacy':
                raw_answer = result[0] if isinstance(result, list) and result else result
                execution_result = {
                    "raw_result": raw_answer, "error": None,
                    "latency": 0.0, "cost": 0.0,
                    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                }
            else:
                raw_answer = result.get("raw_result")
                if isinstance(raw_answer, list) and raw_answer:
                    raw_answer = raw_answer[0]
                execution_result = result

            predict_answer = gsm_get_predict(raw_answer)
            is_solved = False
            try:
                is_solved = float(predict_answer) == float(true_answer)
            except (ValueError, TypeError):
                pass

            if is_solved:
                solved_tasks += 1

            results_list.append({
                "task_id": task_id,
                "question": task_text,
                "true_answer": true_answer,
                "predicted_answer": predict_answer,
                "raw_response": raw_answer,
                "is_solved": is_solved,
                "num_nodes": generated_graph.number_of_nodes(),
                "num_edges": generated_graph.number_of_edges(),
            })

            csv_row = {
                "dataset": "gsm8k",
                "id": detail_id,
                "task_id": task_id,
                "question": task_text,
                "mode": "COGEN",
                "true_answer": true_answer,
                "predicted_answer": predict_answer,
                "is_solved": is_solved,
                "llm_name": args.llm_name,
                "decision_method": args.decision_method,
                "num_rounds": args.num_rounds,
                "model_path": args.model_path,
                "checkpoint_name": args.resolved_checkpoint_name,
                "cost": execution_result.get("cost", 0.0),
                "prompt_tokens": execution_result.get("prompt_tokens", 0),
                "completion_tokens": execution_result.get("completion_tokens", 0),
                "total_tokens": execution_result.get("total_tokens", 0),
                "latency": execution_result.get("latency", 0.0),
                "execution_error": execution_result.get("error"),
                "node_count": generated_graph.number_of_nodes(),
                "edge_count": generated_graph.number_of_edges(),
                "generated_mode": generated_graph.graph.get('mode', 'Generated'),
                "generated_budget": graph_budget_label(generated_graph),
                "generated_roles": "|".join(generated_graph.graph.get('roles', [])),
                "graph_signature": graph_signature(generated_graph),
            }
            write_to_csv([csv_row], filename=args.detail_file)
            save_trace_json(
                args=args,
                detail_id=detail_id,
                task_id=task_id,
                task_text=task_text,
                generated_graph=generated_graph,
                trace_events=trace_events,
                execution_result=execution_result,
                predicted_answer=predict_answer,
                true_answer=true_answer,
                is_solved=is_solved,
            )

        current = len(results_list)
        acc = solved_tasks / current * 100 if current > 0 else 0
        pbar.set_postfix({
            "Accuracy": f"{acc:.2f}% ({solved_tasks}/{current})",
            "Tokens": f"${PromptTokens.instance().value:.4f}"
        })

        with open(args.output_file, 'w', encoding='utf-8') as f:
            for res in results_list:
                f.write(json.dumps(res) + '\n')

    pass_at_1 = solved_tasks / total_tasks * 100 if total_tasks > 0 else 0
    final_cost = Cost.instance().value
    # In resume mode the global counters only count the re-run region; add the carried prefix.
    final_prompt_tokens = PromptTokens.instance().value + carry_prompt_tokens
    final_completion_tokens = CompletionTokens.instance().value + carry_completion_tokens

    print("\n" + "=" * 50 + "\nEvaluation Summary")
    print(f"Model path: {args.model_path}")
    print(f"Total tasks: {total_tasks}, Solved: {solved_tasks}, Pass@1: {pass_at_1:.2f}%")
    print("-" * 50)
    print(f"Total cost: ${final_cost:.6f}")
    print(f"Total Prompt Tokens: {int(final_prompt_tokens)}")
    print(f"Total Completion Tokens: {int(final_completion_tokens)}")
    print("-" * 50)
    print(f"Detailed results saved to: {args.output_file}")
    print(f"Detailed CSV saved to: {args.detail_file}")

    log_record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "dataset": "gsm8k",
        "model_path": os.path.join(args.model_path, args.resolved_checkpoint_name),
        "checkpoint_name": args.resolved_checkpoint_name,
        "llm_name": args.llm_name,
        "total_tasks": total_tasks,
        "solved_tasks": solved_tasks,
        "pass_at_1": pass_at_1,
        "cost": final_cost,
        "prompt_tokens": final_prompt_tokens,
        "completion_tokens": final_completion_tokens,
        "detail_file": args.detail_file,
        "cli_args": vars(args),
    }

    try:
        os.makedirs(os.path.dirname(args.summary_log_file), exist_ok=True)
        with open(args.summary_log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_record) + '\n')
        print(f"Summary appended to: {args.summary_log_file}")
    except Exception as e:
        print(f"Failed to write summary log file: {e}")
    print("=" * 50)


if __name__ == '__main__':
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main(True))
