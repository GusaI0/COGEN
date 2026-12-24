import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from experiment import process_dataset as gdata
from experiment.preference_utils import (
    assign_communication_cost_buckets,
    build_communication_cost_thresholds,
    communication_bucket_from_cost,
    compute_graph_communication_cost,
    graph_size_signature,
    summarize_numeric_values,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build fixed sparse/medium/dense thresholds from graph communication costs."
    )
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['mmlu', 'mmlu_pro', 'gsm8k', 'humaneval', 'aqua', 'math'])
    parser.add_argument('--pool_dir', type=str, required=True,
                        help='Graph pool directory used as the reference distribution.')
    parser.add_argument('--output_json', type=str, required=True,
                        help='Path to write the threshold JSON.')
    parser.add_argument('--dataset_sample_size', type=int, default=0,
                        help='Optional number of graph files to sample from the pool.')
    parser.add_argument('--max_agents', type=int, default=0,
                        help="drop pool graphs whose node count exceeds this value before computing thresholds (0 = no filter).")
    parser.add_argument('--num_rounds', type=int, default=3)
    parser.add_argument('--temporal_mode', type=str,
                        choices=['none', 'self', 'spatial', 'full'], default='spatial')
    parser.add_argument('--final_history_mode', type=str,
                        choices=['none', 'full', 'last'], default='full')
    parser.add_argument('--include_self_memory', action='store_true', default=True)
    parser.add_argument('--no_self_memory', dest='include_self_memory', action='store_false')
    parser.add_argument('--propagation_decay', type=float, default=1.0)
    parser.add_argument('--call_weight', type=float, default=1.0)
    parser.add_argument('--communication_weight', type=float, default=1.0)
    parser.add_argument('--final_weight', type=float, default=1.0)
    parser.add_argument('--quantiles', type=float, nargs='+', default=[1.0 / 3.0, 2.0 / 3.0],
                        help='Boundary quantiles. Default creates three equal-frequency buckets.')
    parser.add_argument('--labels', type=str, nargs='+', default=['sparse', 'medium', 'dense'],
                        help='Bucket labels. Must contain len(quantiles)+1 labels.')
    return parser.parse_args()


def load_graphs(args):
    dataset_args = argparse.Namespace(
        dataset=args.dataset,
        dataset_name=args.dataset,
        data_dir=args.pool_dir,
        data_dir_ef=args.pool_dir,
        dataset_sample_size=args.dataset_sample_size,
    )
    dataset, _ = gdata.load_graph_dataset(dataset_args, pretrain=False)
    return dataset.graph_list


def graph_mode(graph):
    return str(graph.graph.get('mode', 'Unknown'))


def summarize_by_mode_size(graphs, costs, thresholds):
    grouped = defaultdict(list)
    for graph, cost in zip(graphs, costs):
        key = (graph_mode(graph), graph_size_signature(graph))
        grouped[key].append(float(cost))

    rows = []
    for (mode, size), values in sorted(grouped.items()):
        bucket_counts = Counter(
            communication_bucket_from_cost(value, thresholds)
            for value in values
        )
        rows.append({
            'mode': mode,
            'size': size,
            'count': len(values),
            'communication_cost_summary': summarize_numeric_values(values),
            'bucket_counts': dict(bucket_counts),
        })
    return rows


def main():
    args = parse_args()
    graphs = load_graphs(args)
    if not graphs:
        raise ValueError(f"No graphs loaded from {args.pool_dir}")

    max_agents = int(args.max_agents or 0)
    if max_agents > 0:
        kept = [g for g in graphs if g.number_of_nodes() <= max_agents]
        print(f"[max_agents={max_agents}] dropped {len(graphs) - len(kept)} oversize pool graphs "
              f"(node count > {max_agents}); kept {len(kept)}.")
        graphs = kept
        if not graphs:
            raise ValueError(
                f"No graphs left after --max_agents {max_agents} filter from {args.pool_dir}"
            )

    communication_config = {
        'num_rounds': int(args.num_rounds),
        'temporal_mode': args.temporal_mode,
        'final_history_mode': args.final_history_mode,
        'include_self_memory': bool(args.include_self_memory),
        'propagation_decay': float(args.propagation_decay),
        'call_weight': float(args.call_weight),
        'communication_weight': float(args.communication_weight),
        'final_weight': float(args.final_weight),
    }
    costs = [
        float(compute_graph_communication_cost(graph, **communication_config))
        for graph in graphs
    ]
    thresholds = build_communication_cost_thresholds(
        costs,
        quantile_points=args.quantiles,
        labels=args.labels,
    )
    rank_buckets = assign_communication_cost_buckets(costs, labels=args.labels)
    threshold_buckets = [
        communication_bucket_from_cost(cost, thresholds)
        for cost in costs
    ]

    payload = {
        'version': 1,
        'dataset': args.dataset,
        'source_pool_dir': args.pool_dir,
        'num_graphs': len(graphs),
        'communication_cost_config': communication_config,
        'labels': thresholds['labels'],
        'thresholds': thresholds['thresholds'],
        'quantile_points': thresholds.get('quantile_points', list(args.quantiles)),
        'cost_summary': summarize_numeric_values(costs),
        'rank_bucket_counts': dict(Counter(rank_buckets)),
        'threshold_bucket_counts': dict(Counter(threshold_buckets)),
        'mode_counts': dict(Counter(graph_mode(graph) for graph in graphs)),
        'size_counts': dict(Counter(graph_size_signature(graph) for graph in graphs)),
        'by_mode_size': summarize_by_mode_size(graphs, costs, thresholds),
    }

    output_dir = os.path.dirname(os.path.abspath(args.output_json))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(json.dumps({
        'output_json': args.output_json,
        'num_graphs': len(graphs),
        'thresholds': thresholds['thresholds'],
        'threshold_bucket_counts': payload['threshold_bucket_counts'],
        'cost_summary': payload['cost_summary'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
