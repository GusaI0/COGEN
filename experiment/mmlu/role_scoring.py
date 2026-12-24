import math
from collections import Counter


ROLE_TO_FUNCTION = {
    "Critic": "Verifier",
    "Knowlegable Expert": "Knowledge-Provider",
    "Mathematician": "Domain-Specialist",
    "Psychologist": "Domain-Specialist",
    "Historian": "Domain-Specialist",
    "Doctor": "Domain-Specialist",
}


def extract_graph_roles(graph):
    if graph is None:
        return []

    roles = []
    if hasattr(graph, "x"):
        for node_data in graph.x:
            if isinstance(node_data, dict):
                role = node_data.get("role")
                if role:
                    roles.append(role)
        if roles:
            return roles

    if hasattr(graph, "nodes"):
        try:
            for _, node_data in graph.nodes(data=True):
                role = node_data.get("role")
                if role:
                    roles.append(role)
        except TypeError:
            pass
    return roles


def compute_role_diversity_score_from_roles(roles):
    function_labels = [ROLE_TO_FUNCTION.get(role, "Other") for role in roles if role]
    if not function_labels:
        return 0.0

    unique_functions = sorted(set(function_labels))
    max_supported = min(len(function_labels), len(unique_functions))
    if max_supported <= 1:
        return 0.0

    counts = Counter(function_labels)
    total = float(sum(counts.values()))
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        entropy -= prob * math.log(prob)
    return float(entropy / math.log(max_supported))


def compute_role_diversity_score(graph):
    return compute_role_diversity_score_from_roles(extract_graph_roles(graph))
