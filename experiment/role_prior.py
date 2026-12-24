"""
Domain-agnostic role prior utilities for COGEN.
"""
import random
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from mas_framework.llm.embedding_loader import get_sentence_embedding


META_ROLE_KEYWORDS = (
    "critic",
    "inspector",
    "tester",
    "test",
    "bug",
    "review",
    "analyst",
)


def get_role_description(domain: str) -> Dict[str, str]:
    """Return ROLE_DESCRIPTION for the given domain via the adapter registry."""
    from experiment.role_aware_adapters import get_role_aware_adapter
    return get_role_aware_adapter(domain).role_description


def is_meta_role(role_name: str) -> bool:
    lowered = role_name.lower()
    return any(keyword in lowered for keyword in META_ROLE_KEYWORDS)


@lru_cache(maxsize=8)
def _get_role_embedding_matrix_cached(role_names_tuple: tuple, role_texts_tuple: tuple):
    """LRU-cached embedding matrix keyed on (role_names, role_texts) tuples."""
    embeddings = [get_sentence_embedding(text) for text in role_texts_tuple]
    role_matrix = torch.tensor(np.asarray(embeddings), dtype=torch.float32)
    return list(role_names_tuple), role_matrix


def get_role_embedding_matrix(role_description: Dict[str, str]):
    """Return (role_names, role_matrix) for the given role_description dict."""
    role_names = list(role_description.keys())
    role_texts = [f"{role}: {role_description[role].strip()}" for role in role_names]
    return _get_role_embedding_matrix_cached(tuple(role_names), tuple(role_texts))


def compute_task_role_logits(
    task_text: str,
    role_description: Dict[str, str],
    temperature: float = 0.8,
    meta_bias: float = 0.2,
):
    role_names, role_matrix = get_role_embedding_matrix(role_description)
    task_embedding = torch.tensor(get_sentence_embedding(task_text), dtype=torch.float32)
    role_matrix_n = F.normalize(role_matrix, dim=-1)
    task_embedding_n = F.normalize(task_embedding, dim=-1)
    logits = torch.matmul(role_matrix_n, task_embedding_n)
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = logits / temperature
    if meta_bias:
        meta_bonus = torch.tensor(
            [meta_bias if is_meta_role(r) else 0.0 for r in role_names],
            dtype=torch.float32,
        )
        logits = logits + meta_bonus
    return role_names, logits


def _normalize_probs(probs: torch.Tensor) -> torch.Tensor:
    probs = probs.clamp_min(0.0)
    total = probs.sum()
    if total.item() <= 0:
        return torch.full_like(probs, 1.0 / len(probs))
    return probs / total


def build_random_role_metadata(
    role_names: List[str],
    selected_indices: List[int],
    strategy_name: str = "random",
    allow_repeat: bool = True,
) -> dict:
    uniform_prob = 1.0 / len(role_names)
    steps = []
    counts = {r: 0 for r in role_names}
    for step_idx, idx in enumerate(selected_indices):
        selected_role = role_names[idx]
        steps.append({
            "step_index": step_idx,
            "selected_role": selected_role,
            "counts_before": dict(counts),
            "semantic_probs": [uniform_prob] * len(role_names),
            "final_probs": [uniform_prob] * len(role_names),
        })
        counts[selected_role] += 1
    return {
        "strategy": strategy_name,
        "selected_roles": [role_names[idx] for idx in selected_indices],
        "steps": steps,
        "temperature": None,
        "meta_bias": 0.0,
        "exploration_eps": 1.0,
        "repeat_penalty": 0.0,
        "allow_repeat": allow_repeat,
    }


def sample_random_roles(
    role_description: Dict[str, str],
    agent_num: int,
    rng=None,
    return_metadata: bool = False,
    allow_repeat: bool = True,
) -> List[str]:
    """Sample agent_num roles uniformly at random from role_description."""
    rng = rng or random
    role_names = list(role_description.keys())
    if allow_repeat:
        selected_indices = [rng.randrange(len(role_names)) for _ in range(agent_num)]
        strategy_name = "random"
    else:
        if agent_num > len(role_names):
            raise ValueError("agent_num cannot exceed number of roles when allow_repeat=False")
        selected_indices = rng.sample(range(len(role_names)), k=agent_num)
        strategy_name = "random_no_repeat"
    roles = [role_names[idx] for idx in selected_indices]
    if not return_metadata:
        return roles
    return roles, build_random_role_metadata(
        role_names, selected_indices, strategy_name=strategy_name, allow_repeat=allow_repeat
    )


def sample_roles_for_task(
    task_text: str,
    role_description: Dict[str, str],
    agent_num: int,
    temperature: float = 0.8,
    meta_bias: float = 0.2,
    exploration_eps: float = 0.0,
    repeat_penalty: float = 0.0,
    allow_repeat: bool = True,
    rng=None,
    return_metadata: bool = False,
):
    rng = rng or random
    if not 0.0 <= exploration_eps <= 1.0:
        raise ValueError("exploration_eps must be in [0, 1]")
    if repeat_penalty < 0.0:
        raise ValueError("repeat_penalty must be non-negative")

    role_names, logits = compute_task_role_logits(
        task_text, role_description, temperature=temperature, meta_bias=meta_bias
    )
    role_count = len(role_names)
    semantic_probs = torch.softmax(logits, dim=0)
    uniform_probs = torch.full_like(semantic_probs, 1.0 / role_count)

    counts = {r: 0 for r in role_names}
    selected_roles = []
    steps = []

    for step_idx in range(agent_num):
        adjusted_logits = logits.clone()
        if repeat_penalty:
            penalties = torch.tensor(
                [repeat_penalty * counts[r] for r in role_names], dtype=torch.float32
            )
            adjusted_logits = adjusted_logits - penalties
        if not allow_repeat:
            for role_idx, r in enumerate(role_names):
                if counts[r] > 0:
                    adjusted_logits[role_idx] = -1e9

        step_semantic_probs = torch.softmax(adjusted_logits, dim=0)
        mixed_probs = (1.0 - exploration_eps) * step_semantic_probs + exploration_eps * uniform_probs
        mixed_probs = _normalize_probs(mixed_probs)

        sampled_idx = rng.choices(range(role_count), weights=mixed_probs.cpu().numpy().tolist(), k=1)[0]
        selected_role = role_names[sampled_idx]
        steps.append({
            "step_index": step_idx,
            "selected_role": selected_role,
            "counts_before": dict(counts),
            "semantic_probs": [float(v) for v in step_semantic_probs.cpu().tolist()],
            "final_probs": [float(v) for v in mixed_probs.cpu().tolist()],
        })
        selected_roles.append(selected_role)
        counts[selected_role] += 1

    if not return_metadata:
        return selected_roles
    return selected_roles, {
        "strategy": "semantic_explore",
        "selected_roles": selected_roles,
        "steps": steps,
        "temperature": float(temperature),
        "meta_bias": float(meta_bias),
        "exploration_eps": float(exploration_eps),
        "repeat_penalty": float(repeat_penalty),
        "allow_repeat": bool(allow_repeat),
        "base_semantic_probs": [float(v) for v in semantic_probs.cpu().tolist()],
    }


def summarize_role_prior(
    task_text: str,
    role_description: Dict[str, str],
    temperature: float = 0.8,
    meta_bias: float = 0.2,
) -> dict:
    role_names, logits = compute_task_role_logits(
        task_text, role_description, temperature=temperature, meta_bias=meta_bias
    )
    probs = torch.softmax(logits, dim=0).cpu().numpy().tolist()
    return {
        r: {
            "prob": float(p),
            "logit": float(l.item() if hasattr(l, "item") else l),
            "is_meta_role": is_meta_role(r),
        }
        for r, p, l in zip(role_names, probs, logits)
    }
