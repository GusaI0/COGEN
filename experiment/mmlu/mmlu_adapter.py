import os
import glob
import torch
import networkx as nx
import pickle
import random

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from mas_framework.llm.embedding_loader import get_sentence_embedding, get_sentence_transformer
from experiment.mmlu.mmlu_prompt_set import ROLE_DESCRIPTION


def precompute_role_embeddings(save_path="./prompt/precomputed_role_embeddings.pkl"):
    """
    Precompute embeddings for roles defined in ROLE_DESCRIPTION.
    """
    model = get_sentence_transformer()
    role_embeddings = {}

    for role, description in ROLE_DESCRIPTION.items():
        embedding = model.encode(f"{role}: {description.strip()}")
        role_embeddings[role] = torch.tensor(embedding)

    with open(save_path, 'wb') as f:
        pickle.dump(role_embeddings, f)

    print(f"Precomputed {len(role_embeddings)} role embeddings, saved to {save_path}")
    return role_embeddings


class MMLUGraphDataset:
    """
    Adapter for MMLU graph data, converting PyG graphs to NetworkX DAGs.
    """

    def __init__(
        self,
        data_dir,
        sample_size=0,
        pretrain=True,
        data_dir_ef=None,
        role_embedding_cache_path=None,
        role_mapping_source='prompt',
    ):
        self.data_dir = data_dir
        self.data_dir_ef = data_dir_ef
        self.pretrain = pretrain
        self.role_mapping_source = role_mapping_source
        cache_path = (
            os.path.abspath(role_embedding_cache_path)
            if role_embedding_cache_path
            else os.path.join(self.data_dir, 'precomputed_role_embeddings.pkl')
        )
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        if not os.path.exists(cache_path):
            self.precomputed_embeddings = precompute_role_embeddings(cache_path)
        else:
            with open(cache_path, 'rb') as f:
                self.precomputed_embeddings = pickle.load(f)
            print(f"Loaded {len(self.precomputed_embeddings)} precomputed embeddings from {cache_path}")
        self.precomputed_embeddings = {
            role: torch.as_tensor(embedding, dtype=torch.float32).reshape(-1)
            for role, embedding in self.precomputed_embeddings.items()
        }
        self.graph_list = self._load_and_convert_graphs(sample_size)
        self.node_label_list = [0]
        self.edge_label_list = [0]

    def _load_and_convert_graphs(self, sample_size):
        """
        Load PyG graphs from disk, filter and sample, convert to NetworkX DAGs.
        """
        if self.pretrain:
            graph_files = glob.glob(os.path.join(self.data_dir, '*.pt'))
        else:
            graph_files = glob.glob(os.path.join(self.data_dir_ef, '*.pt'))

        if self.pretrain:
            graph_files = [f for f in graph_files if "True" in os.path.basename(f)]

        if not graph_files:
            print("Warning: No graph files found")
            return []

        if sample_size and sample_size > 0 and len(graph_files) > sample_size:
            random.seed(42)
            graph_files = random.sample(graph_files, sample_size)
        else:
            print(f"Using all {len(graph_files)} graph files")

        # Create global role mapping. The default uses the current prompt set;
        # embedding_cache lets legacy 6-role runs stay isolated from newer prompts.
        if self.role_mapping_source == 'prompt':
            role_names = sorted(ROLE_DESCRIPTION.keys())
        elif self.role_mapping_source == 'embedding_cache':
            role_names = list(self.precomputed_embeddings.keys())
        else:
            raise ValueError(f"Unknown role_mapping_source: {self.role_mapping_source}")
        if not role_names:
            raise ValueError("Role mapping is empty.")
        role_to_id = {role: i for i, role in enumerate(role_names)}
        id_to_role = {int(i): role for i, role in enumerate(role_names)}
        self.role_to_id = role_to_id
        self.id_to_role = id_to_role
        print(
            f"Using {self.role_mapping_source} role mapping: "
            f"{len(role_names)} roles"
        )

        nx_graphs = []
        unknown_role_counts = {}
        graph_metadata_fields = [
            'run_tag',
            'num_rounds',
            'llm_name',
            'decision_method',
            'agent_nums',
            'cost',
            'prompt_tokens',
            'completion_tokens',
            'total_tokens',
            'latency',
            'execution_error',
            'predicted_answer',
            'target_answer',
            'source_stage',
            'cold_start_timestamp',
            'finetune_data_timestamp',
            'data_timestamp',
            'artifact_timestamp',
            'candidate_quality',
            'sft_weight',
            'role_prior_info',
            'correct_count',
            'execution_repeats',
            'correctness_policy',
            'min_correct_count',
            'single_run_correct',
            'selected_repeat_idx',
            'is_stable_correct',
            'is_unstable_correctness',
        ]
        for file in graph_files:
            try:
                try:
                    pyg_graph = torch.load(file, weights_only=False)
                except TypeError:
                    pyg_graph = torch.load(file)
                num_nodes = pyg_graph.num_nodes
                nx_graph = nx.DiGraph()
                nx_graph.add_nodes_from(range(num_nodes))
                nx_graph.role_embeddings = {}
                task = getattr(pyg_graph, "question", "")

                for i, node_data in enumerate(pyg_graph.x):
                    role = node_data.get('role')
                    if role not in role_to_id:
                        unknown_role_counts[role] = unknown_role_counts.get(role, 0) + 1
                        role = id_to_role[0]
                    constraint = node_data.get('constraint', '')
                    embedding = self.precomputed_embeddings[role]

                    nx_graph.nodes[i]['role'] = role
                    if constraint:
                        nx_graph.nodes[i]['constraint'] = constraint
                    nx_graph.nodes[i]['role_id'] = role_to_id.get(role, 0)
                    nx_graph.role_embeddings[i] = embedding
                    nx_graph.nodes[i]['label'] = role_to_id.get(role, 0)
                    feature_dim = 10
                    nx_graph.nodes[i]['feat'] = [1.0] * feature_dim

                if hasattr(pyg_graph, 'edge_index'):
                    edge_index = pyg_graph.edge_index.numpy()
                    edges = [(int(edge_index[0, j]), int(edge_index[1, j])) for j in range(edge_index.shape[1])]
                    nx_graph.add_edges_from(edges)
                    nx.set_edge_attributes(nx_graph, 0, "label")

                if not nx.is_directed_acyclic_graph(nx_graph):
                    try:
                        _ = list(nx.topological_sort(nx_graph))
                    except nx.NetworkXUnfeasible:
                        for u, v in list(nx_graph.edges()):
                            nx_graph.remove_edge(u, v)
                        for i in range(num_nodes - 1):
                            nx_graph.add_edge(i, i + 1, label=0)

                mode = getattr(pyg_graph, 'mode', None)
                if mode is None:
                    parts = os.path.basename(file).split('_')
                    mode = parts[2] if len(parts) > 2 else "Unknown"
                nx_graph.graph['mode'] = mode

                is_correct = getattr(pyg_graph, 'is_correct', None)
                if is_correct is None:
                    is_correct = "True" in os.path.basename(file)
                nx_graph.graph['is_correct'] = bool(is_correct)
                nx_graph.graph['question'] = task
                nx_graph.graph['source_path'] = file
                for field_name in graph_metadata_fields:
                    if hasattr(pyg_graph, field_name):
                        nx_graph.graph[field_name] = getattr(pyg_graph, field_name)

                agent_nums = getattr(pyg_graph, 'agent_nums', None)
                if agent_nums is None:
                    parts = os.path.basename(file).split('_')
                    agent_nums = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 1
                nx_graph.graph['agent_nums'] = agent_nums

                task_embedding = get_sentence_embedding(task)
                nx_graph.graph['task_embedding'] = task_embedding
                nx_graph.graph['is_dag'] = True

                nx_graphs.append(nx_graph)

            except Exception as e:
                print(f"Error processing file {file}: {e}")

        if unknown_role_counts:
            print(
                "Warning: Some graph roles are not in the active role mapping "
                f"and were mapped to '{id_to_role[0]}': {unknown_role_counts}"
            )

        dag_count = sum(nx.is_directed_acyclic_graph(g) for g in nx_graphs)
        print(f"DAG check: {dag_count}/{len(nx_graphs)} graphs are DAG")

        return nx_graphs

    def __getitem__(self, index):
        return self.graph_list[index]

    def __len__(self):
        return len(self.graph_list)
