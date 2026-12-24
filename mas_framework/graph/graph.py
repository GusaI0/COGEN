import shortuuid
from typing import Any, List, Optional, Dict, Tuple
from abc import ABC
import numpy as np
import torch
import asyncio
from torch_geometric.data import Data
from tenacity import RetryError

from mas_framework.graph.node import Node
from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from mas_framework.llm.profile_embedding import get_sentence_embedding
from mas_framework.gnn.gcn import GCN, MLP
from torch_geometric.utils import dense_to_sparse


def _format_node_execution_error(exc: Exception) -> str:
    if isinstance(exc, RetryError):
        try:
            inner = exc.last_attempt.exception()
        except Exception:
            inner = None
        if inner is not None:
            return f"{type(exc).__name__}: {type(inner).__name__}: {inner}"
    return f"{type(exc).__name__}: {exc}"


class Graph(ABC):
    """
    A framework for managing and executing a network of nodes using a language model.

    This class enables the creation of a graph structure for processing and analyzing data. Each node
    in the graph can perform specific operations, allowing for complex data processing workflows.
    The graph supports integration with language models, making it suitable for tasks that require
    natural language processing capabilities.

    The communication of the node depends on the node.spatial_predecessors and node.spatial_successors.

    Attributes:
        domain (str): The domain for which this graph is used.
        llm_name (str): The name of the llm that used for processing within the nodes.
        nodes (dict): A collection of nodes, each identified by a unique UUID.

    Methods:
        build_graph(): Method to be implemented for constructing the graph structure.
        add_node(node): Adds a new node to the graph with a unique identifier.
        run(inputs, num_steps=10, single_agent=False): Executes the graph for a specified number of steps, processing provided inputs.
    """

    def __init__(self,
                 domain: str,
                 llm_name: Optional[str],
                 agent_names: List[str],
                 decision_method: str,
                 optimized_spatial: bool = False,
                 initial_spatial_probability: float = 0.5,
                 fixed_spatial_masks: List[List[int]] = None,
                 optimized_temporal: bool = False,
                 initial_temporal_probability: float = 0.5,
                 fixed_temporal_masks: List[List[int]] = None,
                 node_kwargs: List[Dict] = None,
                 ):

        if fixed_spatial_masks is None:
            fixed_spatial_masks = [[1 if i != j else 0 for j in range(len(agent_names))] for i in
                                   range(len(agent_names))]
        if fixed_temporal_masks is None:
            fixed_temporal_masks = [[1 for j in range(len(agent_names))] for i in range(len(agent_names))]
        fixed_spatial_masks = torch.tensor(fixed_spatial_masks).view(-1)
        fixed_temporal_masks = torch.tensor(fixed_temporal_masks).view(-1)
        assert len(fixed_spatial_masks) == len(agent_names) * len(
            agent_names), "The fixed_spatial_masks doesn't match the number of agents"
        assert len(fixed_temporal_masks) == len(agent_names) * len(
            agent_names), "The fixed_temporal_masks doesn't match the number of agents"

        self.id: str = shortuuid.ShortUUID().random(length=4)
        self.domain: str = domain
        self.llm_name: str = llm_name
        self.agent_names: List[str] = agent_names
        self.optimized_spatial = optimized_spatial
        self.optimized_temporal = optimized_temporal
        self.decision_node: Node = AgentRegistry.get(decision_method,
                                                     **{"domain": self.domain, "llm_name": self.llm_name})
        self.nodes: Dict[str, Node] = {}
        self.potential_spatial_edges: List[List[str, str]] = []
        self.potential_temporal_edges: List[List[str, str]] = []
        self.node_kwargs = node_kwargs if node_kwargs is not None else [{} for _ in agent_names]

        self.init_nodes()
        self.init_potential_edges()

        self.prompt_set = PromptSetRegistry.get(domain)
        self.role_adj_matrix = self.construct_adj_matrix()
        self.features = self.construct_features()
        self.gcn = GCN(self.features.size(1) * 2, 16, self.features.size(1))
        self.mlp = MLP(384, 16, 16)

        init_spatial_logit = torch.log(torch.tensor(
            initial_spatial_probability / (1 - initial_spatial_probability))) if optimized_spatial else 10.0
        # self.spatial_logits = torch.nn.Parameter(torch.ones(len(self.potential_spatial_edges), requires_grad=optimized_spatial) * init_spatial_logit,
        #                                          requires_grad=optimized_spatial) # trainable edge logits
        self.spatial_masks = torch.nn.Parameter(fixed_spatial_masks, requires_grad=False)

        init_temporal_logit = torch.log(torch.tensor(
            initial_temporal_probability / (1 - initial_temporal_probability))) if optimized_temporal else 10.0
        self.temporal_logits = torch.nn.Parameter(
            torch.ones(len(self.potential_temporal_edges), requires_grad=optimized_temporal) * init_temporal_logit,
            requires_grad=optimized_temporal)
        self.temporal_masks = torch.nn.Parameter(fixed_temporal_masks, requires_grad=False)

    def construct_adj_matrix(self):
        role_connect: List[Tuple[str, str]] = self.prompt_set.get_role_connection()
        num_nodes = self.num_nodes
        role_adj = torch.zeros((num_nodes, num_nodes))
        role_2_id = {}

        for edge in role_connect:
            in_role, out_role = edge
            role_2_id[in_role] = []
            role_2_id[out_role] = []
        for i, node_id in enumerate(self.nodes):
            role = self.nodes[node_id].role
            role_2_id[role].append(i)

        for edge in role_connect:
            in_role, out_role = edge
            in_ids = role_2_id[in_role]
            out_ids = role_2_id[out_role]
            for in_id in in_ids:
                for out_id in out_ids:
                    role_adj[in_id][out_id] = 1

        edge_index, edge_weight = dense_to_sparse(role_adj)
        return edge_index

    def construct_features(self):
        features = []
        for node_id in self.nodes:
            role = self.nodes[node_id].role
            profile = self.prompt_set.get_description(role)
            feature = get_sentence_embedding(profile)
            features.append(feature)
        features = torch.tensor(np.array(features))
        return features

    def construct_new_features(self, query):
        query_embedding = torch.tensor(get_sentence_embedding(query))
        query_embedding = query_embedding.unsqueeze(0).repeat((self.num_nodes, 1))
        new_features = torch.cat((self.features, query_embedding), dim=1)
        return new_features

    @property
    def spatial_adj_matrix(self):
        matrix = np.zeros((len(self.nodes), len(self.nodes)))
        for i, node1_id in enumerate(self.nodes):
            for j, node2_id in enumerate(self.nodes):
                if self.nodes[node2_id] in self.nodes[node1_id].spatial_successors:
                    matrix[i, j] = 1
        return matrix

    @property
    def temporal_adj_matrix(self):
        matrix = np.zeros((len(self.nodes), len(self.nodes)))
        for i, node1_id in enumerate(self.nodes):
            for j, node2_id in enumerate(self.nodes):
                if self.nodes[node2_id] in self.nodes[node1_id].temporal_successors:
                    matrix[i, j] = 1
        return matrix

    @property
    def num_edges(self):
        num_edges = 0
        for node in self.nodes.values():
            num_edges += len(node.spatial_successors)
        return num_edges

    @property
    def num_nodes(self):
        return len(self.nodes)

    def find_node(self, id: str):
        if id in self.nodes.keys():
            return self.nodes[id]
        raise Exception(f"Node not found: {id} among "
                        f"{[node.id for node in self.nodes.values()]}")

    def add_node(self, node: Node):
        node_id = node.id if node.id is not None else shortuuid.ShortUUID().random(length=4)
        while node_id in self.nodes:
            node_id = shortuuid.ShortUUID().random(length=4)
        node.id = node_id
        self.nodes[node_id] = node
        return node

    def init_nodes(self):
        """
        Creates and adds new nodes to the graph.
        """
        for agent_name, kwargs in zip(self.agent_names, self.node_kwargs):
            if agent_name in AgentRegistry.registry:
                kwargs["domain"] = self.domain
                kwargs["llm_name"] = self.llm_name
                agent_instance = AgentRegistry.get(agent_name, **kwargs)
                self.add_node(agent_instance)

    def init_potential_edges(self):
        """
        Creates and potential edges to the graph.
        """
        for node1_id in self.nodes.keys():
            for node2_id in self.nodes.keys():
                self.potential_spatial_edges.append([node1_id, node2_id])
                self.potential_temporal_edges.append([node1_id, node2_id])

    def clear_spatial_connection(self):
        """
        Clear all the spatial connection of the nodes in the graph.
        """
        for node_id in self.nodes.keys():
            self.nodes[node_id].spatial_predecessors = []
            self.nodes[node_id].spatial_successors = []
        self.decision_node.spatial_predecessors = []
        self.decision_node.spatial_successors = []

    def clear_temporal_connection(self):
        """
        Clear all the temporal connection of the nodes in the graph.
        """
        for node_id in self.nodes.keys():
            self.nodes[node_id].temporal_predecessors = []
            self.nodes[node_id].temporal_successors = []

    def connect_decision_node(self):
        for node_id in self.nodes.keys():
            self.nodes[node_id].add_successor(self.decision_node)

    def construct_spatial_connection(self, temperature: float = 1.0,
                                     threshold: float = None, ):
        self.clear_spatial_connection()
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_spatial)]

        for potential_connection, edge_logit, edge_mask in zip(self.potential_spatial_edges, self.spatial_logits,
                                                               self.spatial_masks):
            out_node: Node = self.find_node(potential_connection[0])
            in_node: Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                continue
            elif edge_mask == 1.0 and self.optimized_spatial == False:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node, 'spatial')
                continue
            if not self.check_cycle(in_node, {out_node}):
                edge_prob = torch.sigmoid(edge_logit / temperature)
                if threshold:
                    edge_prob = torch.tensor(1 if edge_prob > threshold else 0)
                if torch.rand(1) < edge_prob:
                    out_node.add_successor(in_node, 'spatial')
                    log_probs.append(torch.log(edge_prob))
                else:
                    log_probs.append(torch.log(1 - edge_prob))

        return torch.sum(torch.stack(log_probs))

    def construct_spatial_connection_all(self, temperature: float = 1.0,
                                         threshold: float = None, ):  # temperature must >= 1.0
        self.clear_spatial_connection()
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_spatial)]

        for potential_connection, edge_logit, edge_mask in zip(self.potential_spatial_edges, self.spatial_logits,
                                                               self.spatial_masks):
            out_node: Node = self.find_node(potential_connection[0])
            in_node: Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                continue
            elif edge_mask == 1.0 and self.optimized_spatial == False:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node, 'spatial')
                continue
            if not self.check_cycle(in_node, {out_node}):
                out_node.add_successor(in_node, 'spatial')

    def construct_temporal_connection(self, round: int = 0, temperature: float = 1.0,
                                      threshold: float = None, ):  # temperature must >= 1.0
        self.clear_temporal_connection()
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_temporal)]
        if round == 0:
            return torch.sum(torch.stack(log_probs))
        for potential_connection, edge_logit, edge_mask in zip(self.potential_temporal_edges, self.temporal_logits,
                                                               self.temporal_masks):
            out_node: Node = self.find_node(potential_connection[0])
            in_node: Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                continue
            elif edge_mask == 1.0 and self.optimized_temporal == False:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node, 'temporal')
                continue

            edge_prob = torch.sigmoid(edge_logit / temperature)
            if threshold:
                edge_prob = torch.tensor(1 if edge_prob > threshold else 0)
            if torch.rand(1) < edge_prob:
                out_node.add_successor(in_node, 'temporal')
                log_probs.append(torch.log(edge_prob))
            else:
                log_probs.append(torch.log(1 - edge_prob))

        return torch.sum(torch.stack(log_probs))

    def run(self, inputs: Any,
            num_rounds: int = 3,
            max_tries: int = 3,
            max_time: int = 600, ) -> List[Any]:
        log_probs = 0
        for round in range(num_rounds):
            log_probs += self.construct_spatial_connection()
            log_probs += self.construct_temporal_connection(round)

            in_degree = {node_id: len(node.spatial_predecessors) for node_id, node in self.nodes.items()}
            zero_in_degree_queue = [node_id for node_id, deg in in_degree.items() if deg == 0]

            while zero_in_degree_queue:
                current_node_id = zero_in_degree_queue.pop(0)
                tries = 0
                while tries < max_tries:
                    try:
                        self.nodes[current_node_id].execute(inputs)  # output is saved in the node.outputs
                        break
                    except Exception as e:
                        print(f"Error during execution of node {current_node_id}: {_format_node_execution_error(e)}")
                    tries += 1
                for successor in self.nodes[current_node_id].spatial_successors:
                    if successor.id not in self.nodes.keys():
                        continue
                    in_degree[successor.id] -= 1
                    if in_degree[successor.id] == 0:
                        zero_in_degree_queue.append(successor.id)

            self.update_memory()

        self.connect_decision_node()
        self.decision_node.execute(inputs)
        final_answers = self.decision_node.outputs
        if len(final_answers) == 0:
            final_answers.append("No answer of the decision node")

        return final_answers, log_probs

    def to_pyg_graph(self, input: Dict[str, Any], keep_all_edge=True) -> Data:
        agent_nodes = [node for node in self.nodes.values() if node != self.decision_node]
        node_id_to_idx = {node.id: idx for idx, node in enumerate(agent_nodes)}
        node_features = []
        for node in agent_nodes:
            role = node.role
            constraint = node.constraint if hasattr(node, 'constraint') else "No constraint"
            feature = {'role': role, 'constraint': constraint}
            node_features.append(feature)

        if keep_all_edge:
            self.spatial_logits = torch.ones(len(agent_nodes) ** 2)
            self.construct_spatial_connection_all()
        else:
            new_features = self.construct_new_features(input['task'])
            logits = self.gcn(new_features, self.role_adj_matrix)
            logits = self.mlp(logits)
            self.spatial_logits = logits @ logits.t()
            self.spatial_logits = min_max_norm(torch.flatten(self.spatial_logits))
            self.construct_spatial_connection()

        edge_indices = []
        edge_weights = []
        for src_node in agent_nodes:
            src_idx = node_id_to_idx[src_node.id]
            for dst_node in src_node.spatial_successors:
                if dst_node.id in node_id_to_idx:
                    dst_idx = node_id_to_idx[dst_node.id]
                    edge_indices.append([src_idx, dst_idx])
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1)
        return Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=input['task']
        )

    async def arun(self, input: Dict[str, str],
                   num_rounds: int = 3,
                   max_tries: int = 3,
                   max_time: int = 600, ) -> List[Any]:
        log_probs = 0
        new_features = self.construct_new_features(input['task'])
        logits = self.gcn(new_features, self.role_adj_matrix)
        logits = self.mlp(logits)
        self.spatial_logits = logits @ logits.t()
        self.spatial_logits = min_max_norm(torch.flatten(self.spatial_logits))
        for round in range(num_rounds):
            log_probs += self.construct_spatial_connection()
            log_probs += self.construct_temporal_connection(round)
            in_degree = {node_id: len(node.spatial_predecessors) for node_id, node in self.nodes.items()}
            zero_in_degree_queue = [node_id for node_id, deg in in_degree.items() if
                                    deg == 0]  # no in degree -> start node!

            while zero_in_degree_queue:
                current_node_id = zero_in_degree_queue.pop(0)
                tries = 0
                while tries < max_tries:
                    try:
                        await asyncio.wait_for(self.nodes[current_node_id].async_execute(input),
                                               timeout=max_time)
                        break
                    except Exception as e:
                        print(f"Error during execution of node {current_node_id}: {_format_node_execution_error(e)}")
                    tries += 1
                for successor in self.nodes[current_node_id].spatial_successors:
                    if successor.id not in self.nodes.keys():
                        continue
                    in_degree[successor.id] -= 1
                    if in_degree[successor.id] == 0:
                        zero_in_degree_queue.append(successor.id)

            self.update_memory()
        self.connect_decision_node()
        # Bound the decision node like agent nodes so a stalled LLM call cannot hang forever.
        decision_tries = 0
        while decision_tries < max_tries:
            try:
                await asyncio.wait_for(self.decision_node.async_execute(input), timeout=max_time)
                break
            except Exception as e:
                print(f"Error during execution of decision node: {_format_node_execution_error(e)}")
            decision_tries += 1
        final_answers = self.decision_node.outputs
        if len(final_answers) == 0:
            final_answers.append("No answer of the decision node")
        return final_answers, log_probs, self

    def update_memory(self):
        for id, node in self.nodes.items():
            node.update_memory()

    def check_cycle(self, new_node, target_nodes):
        if new_node in target_nodes:
            return True
        for successor in new_node.spatial_successors:
            if self.check_cycle(successor, target_nodes):
                return True
        return False

    def update_masks(self, pruning_rate: float) -> torch.Tensor:
        if self.optimized_spatial:
            num_edges = (self.spatial_masks > 0).sum()
            num_masks = (self.spatial_masks == 0).sum()
            prune_num_edges = torch.round(num_edges * pruning_rate) if torch.round(num_edges * pruning_rate) > 0 else 1
            _edge_logits = self.spatial_logits.clone()
            min_edge_logit = _edge_logits.min()
            _edge_logits[self.spatial_masks == 0] = min_edge_logit - 1.0
            sorted_edges_idx = torch.argsort(_edge_logits)
            prune_idx = sorted_edges_idx[:int(prune_num_edges + num_masks)]
            self.spatial_masks[prune_idx] = 0

        if self.optimized_temporal:
            num_edges = (self.temporal_masks > 0).sum()
            num_masks = (self.temporal_masks == 0).sum()
            prune_num_edges = torch.round(num_edges * pruning_rate) if torch.round(num_edges * pruning_rate) > 0 else 1
            _edge_logits = self.temporal_logits.clone()
            min_edge_logit = _edge_logits.min()
            _edge_logits[self.temporal_masks == 0] = min_edge_logit - 1.0
            sorted_edges_idx = torch.argsort(_edge_logits)
            prune_idx = sorted_edges_idx[:int(prune_num_edges + num_masks)]
            self.temporal_masks[prune_idx] = 0
        return self.spatial_masks, self.temporal_masks


class TestGraph(ABC):
    def __init__(
            self,
            domain: str,
            llm_name: Optional[str],
            decision_method: str,
            pyg_data: Data,
            node_kwargs: List[Dict] = None,
            temporal_mode: str = "none",
            final_history_mode: str = "none",
            include_self_memory: bool = False,
            structured_agent_output: bool = False,
            anti_cascade_reconcile: bool = False,
            belief_revision_guard: bool = False,
            analyze_full_constraint: bool = False,
            analyze_brevity_words: int = 0,
            quarantine_failed_code: bool = False,
            quarantine_keep_error: bool = False,
            decision_dedup_spatial: bool = False,
    ):
        self.domain = domain
        self.llm_name = llm_name
        self.temporal_mode = temporal_mode
        self.final_history_mode = final_history_mode
        self.include_self_memory = include_self_memory
        self.structured_agent_output = structured_agent_output
        self.anti_cascade_reconcile = anti_cascade_reconcile
        self.belief_revision_guard = belief_revision_guard
        self.analyze_full_constraint = analyze_full_constraint
        self.analyze_brevity_words = int(analyze_brevity_words or 0)
        self.quarantine_failed_code = bool(quarantine_failed_code)
        self.quarantine_keep_error = bool(quarantine_keep_error)
        self.decision_dedup_spatial = bool(decision_dedup_spatial)
        self.decision_node = AgentRegistry.get(
            decision_method, **{"domain": domain, "llm_name": llm_name}
        )
        self.decision_node.quarantine_failed_code = self.quarantine_failed_code
        self.decision_node.quarantine_keep_error = self.quarantine_keep_error
        self.decision_node.decision_dedup_spatial = self.decision_dedup_spatial
        self.nodes = {}
        self.trace_events = None
        self.dynamic_rounds = False
        self.dynamic_rounds_log = []
        self._build_from_pyg(pyg_data)

    def enable_trace(self):
        self.trace_events = []
        self.decision_node.trace_events = self.trace_events
        for node in self.nodes.values():
            node.trace_events = self.trace_events
        return self.trace_events

    def _build_from_pyg(self, pyg_data: Data):

        roles = [d['role'] for d in pyg_data.x]
        constraints = [d.get('constraint') for d in pyg_data.x]
        if self.domain in ('mmlu', 'mmlu_pro'):
            agent_type = 'AnalyzeAgent'
        elif self.domain in ('humaneval',):
            agent_type = 'CodeWriting'
        elif self.domain == 'gsm8k':
            agent_type = 'MathSolver'
        elif self.domain == 'math':
            agent_type = 'MathSolver'
        elif self.domain == 'aqua':
            agent_type = 'MathSolver'
        prompt_set = PromptSetRegistry.get(self.domain)

        is_mmlu_family = self.domain in ('mmlu', 'mmlu_pro')
        is_code_domain = self.domain in ('humaneval',)
        brevity_n = getattr(self, "analyze_brevity_words", 0)
        for idx, (role, constraint) in enumerate(zip(roles, constraints)):
            if is_mmlu_family and getattr(self, "analyze_full_constraint", False):
                actual_constraint = prompt_set.get_analyze_constraint(role)
            elif is_mmlu_family:
                # MMLU family: agent's base system prompt is just the role description.
                actual_constraint = prompt_set.get_description(role)
            else:
                # gsm8k/math/aqua/humaneval: agent's base system prompt is
                # get_constraint(role) (what the agent would compute itself).
                actual_constraint = prompt_set.get_constraint(role)

            if brevity_n and brevity_n > 0:
                if is_code_domain:
                    actual_constraint = (
                        actual_constraint
                        + f"\nKeep any explanation or commentary concise, ideally under {brevity_n} words, "
                        "but never shorten or omit the required code."
                    )
                elif is_mmlu_family:
                    actual_constraint = (
                        actual_constraint
                        + f"\nKeep your reply concise and to the point, ideally under {brevity_n} words, "
                        "while still giving your answer and a brief justification."
                    )
                else:
                    actual_constraint = (
                        actual_constraint
                        + f"\nKeep your reply concise and to the point, ideally under {brevity_n} words, "
                        "while still giving your full step-by-step solution and the final answer."
                    )

            agent_kwargs = {
                'role': role,
                'domain': self.domain,
                'llm_name': self.llm_name,
                'structured_output': self.structured_agent_output,
            }
            if is_mmlu_family:
                agent_kwargs['constraint'] = actual_constraint
                agent_kwargs['anti_cascade_reconcile'] = self.anti_cascade_reconcile
                agent_kwargs['belief_revision_guard'] = self.belief_revision_guard
            elif brevity_n and brevity_n > 0:
                agent_kwargs['constraint'] = actual_constraint
            agent = AgentRegistry.get(
                agent_type,
                **agent_kwargs
            )
            agent.quarantine_failed_code = getattr(self, "quarantine_failed_code", False)
            agent.quarantine_keep_error = getattr(self, "quarantine_keep_error", False)
            self.add_node(agent)

        edge_index = pyg_data.edge_index.cpu().numpy().T
        node_list = list(self.nodes.values())

        for src_idx, dst_idx in edge_index:
            src_node = node_list[src_idx]
            dst_node = node_list[dst_idx]
            src_node.add_successor(dst_node, "spatial")

    def add_node(self, node: Node):
        node_id = node.id if node.id else shortuuid.ShortUUID().random(length=4)
        self.nodes[node_id] = node
        return node

    async def arun(self, inputs: Dict[str, Any], num_rounds=1, max_tries: int = 3, max_time: int = 600) -> List[Any]:

        dialogue_history = []
        for round in range(num_rounds):
            self.construct_temporal_connection(round)

            in_degree = {node_id: len(node.spatial_predecessors) for node_id, node in self.nodes.items()}
            zero_in_degree_queue = [node_id for node_id, deg in in_degree.items() if
                                    deg == 0]

            while zero_in_degree_queue:
                current_node_id = zero_in_degree_queue.pop(0)
                node = self.nodes[current_node_id]
                node._current_round = round + 1
                node.set_trace_context(
                    phase="agent",
                    round_idx=round + 1,
                    step_idx=len(dialogue_history) + 1,
                    zero_in_degree_queue=list(zero_in_degree_queue),
                    pending_in_degree=dict(in_degree),
                    temporal_mode=self.temporal_mode,
                    final_history_mode=self.final_history_mode,
                    include_self_memory=self.include_self_memory,
                )
                execute_kwargs = {}
                if self.temporal_mode == "spatial":
                    execute_kwargs["spatial_info_override"] = {}
                tries = 0
                last_error = None
                succeeded = False
                while tries < max_tries:
                    try:
                        await asyncio.wait_for(node.async_execute(inputs, **execute_kwargs),
                                               timeout=max_time)
                        succeeded = True
                        break
                    except Exception as e:
                        last_error = _format_node_execution_error(e)
                        print(f"Error during execution of node {current_node_id}: {last_error}")
                        if getattr(self, "_fail_fast_timeout", False) and isinstance(
                            e, (asyncio.TimeoutError, TimeoutError)
                        ):
                            raise
                    tries += 1
                self.record_dialogue_history(
                    dialogue_history,
                    round,
                    node,
                    error=None if succeeded else last_error,
                )
                for successor in self.nodes[current_node_id].spatial_successors:
                    if successor.id not in self.nodes.keys():
                        continue
                    in_degree[successor.id] -= 1
                    if in_degree[successor.id] == 0:
                        zero_in_degree_queue.append(successor.id)

            self.update_memory()

            if self.dynamic_rounds and round < num_rounds - 1:
                if await self._dynamic_should_stop(inputs, round + 1):
                    break

        self.connect_decision_node()
        decision_inputs = self.build_decision_inputs(inputs, dialogue_history)
        self.decision_node.set_trace_context(
            phase="decision",
            round_idx=None,
            step_idx=len(dialogue_history) + 1,
            dialogue_history_count=len(dialogue_history),
            temporal_mode=self.temporal_mode,
            final_history_mode=self.final_history_mode,
            include_self_memory=self.include_self_memory,
        )
        # Bound the decision node the same way as agent nodes: a stalled LLM call here
        # would otherwise block arun (and the enclosing asyncio.gather) forever with no
        # error. On timeout/error we fall through to the empty-answer guard below.
        decision_tries = 0
        while decision_tries < max_tries:
            try:
                await asyncio.wait_for(self.decision_node.async_execute(decision_inputs),
                                       timeout=max_time)
                break
            except Exception as e:
                print(f"Error during execution of decision node: {_format_node_execution_error(e)}")
                if getattr(self, "_fail_fast_timeout", False) and isinstance(
                    e, (asyncio.TimeoutError, TimeoutError)
                ):
                    raise
            decision_tries += 1
        final_answers = self.decision_node.outputs
        if len(final_answers) == 0:
            final_answers.append("No answer of the decision node")
        return final_answers

    def _collect_round_outputs(self) -> List[Tuple[str, str]]:
        """Latest public output per agent node this round, as (role, text)."""
        pairs: List[Tuple[str, str]] = []
        for node in self.nodes.values():
            try:
                outs = node.get_public_outputs()
            except Exception:
                outs = []
            if outs:
                pairs.append((getattr(node, "role", "") or "", str(outs[-1])))
        return pairs

    async def _dynamic_should_stop(self, inputs: Dict[str, Any], round_idx: int) -> bool:
        pairs = self._collect_round_outputs()
        if len(pairs) < 2:
            return False
        stop = await self._judge_consensus(inputs, pairs)
        self.dynamic_rounds_log.append(
            {"round": int(round_idx), "stop": bool(stop), "agents": len(pairs)}
        )
        return bool(stop)

    async def _judge_consensus(self, inputs: Dict[str, Any], pairs: List[Tuple[str, str]]) -> bool:
        """Conservative LLM judge: STOP only on a clear, stable consensus."""
        question = ""
        if isinstance(inputs, dict):
            question = str(inputs.get("task") or inputs.get("question") or "")
        question = question[:2000]
        answers = "\n\n".join(
            f"Agent {i + 1} ({role or 'agent'}):\n{text[:1500]}"
            for i, (role, text) in enumerate(pairs)
        )
        system_prompt = (
            "You are a conservative coordinator deciding whether a group of agents has "
            "reached a clear, stable consensus on the final answer to a question. "
            "Read the question and each agent's current answer. "
            "If the agents clearly agree on the same final answer, reply STOP. "
            "If there is any meaningful disagreement, ambiguity, or you are unsure, "
            "reply CONTINUE so they get another round. When in doubt, prefer CONTINUE. "
            "Reply with exactly one word: STOP or CONTINUE."
        )
        user_prompt = (
            f"Question:\n{question}\n\nCurrent agent answers:\n{answers}\n\n"
            "Decision (STOP or CONTINUE):"
        )
        from mas_framework.llm.llm_registry import LLMRegistry
        llm = LLMRegistry.get(self.llm_name)
        try:
            resp = await llm.agen([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ])
        except Exception:
            return False  # judge failed -> conservative, keep running
        if isinstance(resp, list):
            resp = resp[0] if resp else ""
        text = str(resp).strip().upper()
        # Conservative parse: stop only on an unambiguous STOP.
        return ("STOP" in text) and ("CONTINUE" not in text)

    def record_dialogue_history(
            self,
            dialogue_history: List[Dict[str, Any]],
            round_idx: int,
            node: Node,
            error: Optional[str] = None,
    ):
        if self.final_history_mode == "none":
            return
        if self.final_history_mode not in {"full", "last"}:
            raise ValueError(f"Unknown final_history_mode: {self.final_history_mode}")
        raw_outputs = node.outputs if isinstance(node.outputs, list) else [node.outputs]
        outputs = node.get_public_outputs()
        dialogue_history.append({
            "round": round_idx + 1,
            "step": len(dialogue_history) + 1,
            "node_id": node.id,
            "node_name": node.node_name,
            "agent_name": node.agent_name,
            "role": node.role,
            "outputs": list(outputs),
            "raw_outputs": list(raw_outputs),
            "error": error,
        })

    def build_decision_inputs(self, inputs: Dict[str, Any], dialogue_history: List[Dict[str, Any]]):
        if self.final_history_mode == "none":
            return inputs
        if self.final_history_mode not in {"full", "last"}:
            raise ValueError(f"Unknown final_history_mode: {self.final_history_mode}")
        decision_inputs = dict(inputs)
        if self.final_history_mode == "last":
            last_round = max(
                (int(event.get("round", 0)) for event in dialogue_history if isinstance(event, dict)),
                default=0,
            )
            decision_inputs["dialogue_history"] = [
                event for event in dialogue_history
                if isinstance(event, dict) and int(event.get("round", 0)) == last_round
            ]
        else:
            decision_inputs["dialogue_history"] = dialogue_history
        return decision_inputs

    def connect_decision_node(self):
        for node in self.nodes.values():
            node.add_successor(self.decision_node)

    def update_memory(self):
        for id, node in self.nodes.items():
            node.update_memory()

    def construct_temporal_connection(self, round: int = 0, temperature: float = 1.0,
                                      threshold: float = None, ):  # temperature must >= 1.0
        self.clear_temporal_connection()
        if round == 0 or self.temporal_mode == "none":
            return 0
        if self.temporal_mode == "self":
            for node in self.nodes.values():
                node.add_predecessor(node, 'temporal')
            return 0
        if self.temporal_mode == "spatial":
            for node in self.nodes.values():
                if self.include_self_memory:
                    node.add_predecessor(node, 'temporal')
                for predecessor in list(node.spatial_predecessors):
                    if predecessor.id in self.nodes:
                        node.add_predecessor(predecessor, 'temporal')
            return 0
        if self.temporal_mode == "full":
            for predecessor in self.nodes.values():
                for node in self.nodes.values():
                    if predecessor is not node:
                        node.add_predecessor(predecessor, 'temporal')
            if self.include_self_memory:
                for node in self.nodes.values():
                    node.add_predecessor(node, 'temporal')
            return 0
        raise ValueError(f"Unknown temporal_mode: {self.temporal_mode}")
        return 0

    def clear_temporal_connection(self):
        """
        Clear all the temporal connection of the nodes in the graph.
        """
        for node_id in self.nodes.keys():
            self.nodes[node_id].temporal_predecessors = []
            self.nodes[node_id].temporal_successors = []


def min_max_norm(tensor: torch.Tensor):
    min_val = tensor.min()
    max_val = tensor.max()
    normalized_0_to_1 = (tensor - min_val) / (max_val - min_val)
    normalized_minus1_to_1 = normalized_0_to_1 * 2 - 1
    return normalized_minus1_to_1
