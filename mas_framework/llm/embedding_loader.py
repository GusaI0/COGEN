import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = os.getenv(
    "SENTENCE_TRANSFORMER_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEFAULT_EMBEDDING_CACHE_DIR = os.getenv(
    "SENTENCE_TRANSFORMER_CACHE_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models_cache")),
)
LOCAL_EMBEDDING_DIR = os.getenv("SENTENCE_TRANSFORMER_LOCAL_DIR", "").strip()


def _is_exported_sentence_transformer_dir(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    modules_file = os.path.join(path, "modules.json")
    transformer_config = os.path.join(path, "0_Transformer", "config.json")
    return os.path.exists(modules_file) or os.path.exists(transformer_config)


def _resolve_model_source(model_name: str | None = None) -> str:
    if _is_exported_sentence_transformer_dir(LOCAL_EMBEDDING_DIR):
        return LOCAL_EMBEDDING_DIR
    return model_name or DEFAULT_EMBEDDING_MODEL


@lru_cache(maxsize=4)
def get_sentence_transformer(model_name: str | None = None) -> SentenceTransformer:
    model_source = _resolve_model_source(model_name)
    os.makedirs(DEFAULT_EMBEDDING_CACHE_DIR, exist_ok=True)
    return SentenceTransformer(model_source, cache_folder=DEFAULT_EMBEDDING_CACHE_DIR)


def get_sentence_embedding(text: str, model_name: str | None = None):
    model = get_sentence_transformer(model_name)
    return model.encode(text)
