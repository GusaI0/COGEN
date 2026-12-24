import contextvars
import random
import sys
from contextlib import contextmanager
from typing import Dict, List, Literal, Union

class Singleton:
    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def reset(self):
        self.value = 0.0

class Cost(Singleton):
    def __init__(self):
        self.value = 0.0

class PromptTokens(Singleton):
    def __init__(self):
        self.value = 0.0

class CompletionTokens(Singleton):
    def __init__(self):
        self.value = 0.0

class Time(Singleton):
    def __init__(self):
        self.value = ""

class Mode(Singleton):
    def __init__(self):
        self.value = ""


_UsageScope = contextvars.ContextVar("usage_scope", default=None)


def _new_usage_stats() -> Dict[str, float]:
    return {
        "cost": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }


@contextmanager
def usage_tracking_scope():
    usage_stats = _new_usage_stats()
    token = _UsageScope.set(usage_stats)
    try:
        yield usage_stats
    finally:
        _UsageScope.reset(token)


def record_scoped_usage(cost: float, prompt_tokens: int, completion_tokens: int):
    usage_stats = _UsageScope.get()
    if usage_stats is None:
        return

    usage_stats["cost"] += float(cost)
    usage_stats["prompt_tokens"] += int(prompt_tokens)
    usage_stats["completion_tokens"] += int(completion_tokens)
