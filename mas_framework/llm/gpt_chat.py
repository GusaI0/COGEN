import aiohttp
from typing import List, Union, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
from typing import Dict, Any
from dataclasses import asdict, is_dataclass
from dotenv import load_dotenv, find_dotenv
import os
from functools import lru_cache
import httpx

from mas_framework.llm.format import Message
from mas_framework.llm.price import cost_count, record_usage
from mas_framework.llm.llm import LLM
from mas_framework.llm.llm_registry import LLMRegistry


load_dotenv()
_ENV_FILE_OVERLAY = os.getenv("ENV_FILE")
if _ENV_FILE_OVERLAY:
    _overlay = _ENV_FILE_OVERLAY
    if not os.path.exists(_overlay):
        _overlay = find_dotenv(os.path.basename(_ENV_FILE_OVERLAY), usecwd=True)
    if _overlay and os.path.exists(_overlay):
        load_dotenv(_overlay, override=True)
    else:
        # Fail loudly rather than silently falling back to .env (wrong backend).
        raise FileNotFoundError(
            f"ENV_FILE={_ENV_FILE_OVERLAY!r} was set but not found (cwd={os.getcwd()}); "
            "give a path resolvable from the current directory or an absolute path."
        )


def _normalize_base_url(base_url: str) -> str:
    base_url = (base_url or "").strip().rstrip("/")
    suffix = "/chat/completions"
    if base_url.endswith(suffix):
        base_url = base_url[:-len(suffix)]
    return base_url


MINE_BASE_URL = _normalize_base_url(os.getenv("BASE_URL", ""))
MINE_API_KEY = os.getenv("API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
LLM_TRUST_ENV = os.getenv("LLM_TRUST_ENV", "0").lower() in {"1", "true", "yes"}
LLM_DEBUG_REQUESTS = os.getenv("LLM_DEBUG_REQUESTS", "0").lower() in {"1", "true", "yes"}
from openai import OpenAI, AsyncOpenAI


def _http_timeout() -> "httpx.Timeout":
    read = float(os.getenv("LLM_READ_TIMEOUT", "600"))
    connect = float(os.getenv("LLM_CONNECT_TIMEOUT", "30"))
    return httpx.Timeout(read, connect=connect, read=read, write=read, pool=connect)


def _http_limits():
    disable_ka = os.getenv("LLM_DISABLE_KEEPALIVE", "0").lower() in {"1", "true", "yes"}
    max_conn = os.getenv("LLM_MAX_CONNECTIONS")
    if not disable_ka and max_conn is None:
        return None
    kwargs = {}
    if max_conn is not None:
        kwargs["max_connections"] = int(max_conn)
    kwargs["max_keepalive_connections"] = 0 if disable_ka else (
        int(max_conn) if max_conn is not None else 20
    )
    return httpx.Limits(**kwargs)


def _httpx_client_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "headers": _http_headers(),
        "trust_env": LLM_TRUST_ENV,
        "timeout": _http_timeout(),
    }
    limits = _http_limits()
    if limits is not None:
        kwargs["limits"] = limits
    return kwargs


_LLM_MAX_ATTEMPTS = max(1, int(os.getenv("LLM_MAX_ATTEMPTS", "3")))


_GEN_DISABLE_THINKING = os.getenv("LLM_DISABLE_THINKING", "0").lower() in {"1", "true", "yes"}
_GEN_QWEN_DISABLE_THINKING = os.getenv("LLM_QWEN_DISABLE_THINKING", "0").lower() in {"1", "true", "yes"}
_env_max_comp = os.getenv("LLM_MAX_COMPLETION_TOKENS")
_GEN_MAX_COMPLETION_TOKENS = int(_env_max_comp) if _env_max_comp not in (None, "") else None
_env_temp = os.getenv("LLM_TEMPERATURE")
_GEN_TEMPERATURE = float(_env_temp) if _env_temp not in (None, "") else None


def configure_generation(disable_thinking: Optional[bool] = None,
                         max_completion_tokens: Optional[int] = None,
                         temperature: Optional[float] = None) -> None:
    """Set process-wide generation overrides. Pass None to leave a field unchanged."""
    global _GEN_DISABLE_THINKING, _GEN_MAX_COMPLETION_TOKENS, _GEN_TEMPERATURE
    if disable_thinking is not None:
        _GEN_DISABLE_THINKING = bool(disable_thinking)
    if max_completion_tokens is not None:
        _GEN_MAX_COMPLETION_TOKENS = int(max_completion_tokens) if int(max_completion_tokens) > 0 else None
    if temperature is not None:
        _GEN_TEMPERATURE = float(temperature)


def _resolve_create_kwargs(max_tokens: Optional[int]) -> "tuple[Optional[int], Dict[str, Any]]":
    effective_max = max_tokens if max_tokens is not None else _GEN_MAX_COMPLETION_TOKENS
    extra: Dict[str, Any] = {}
    extra_body: Dict[str, Any] = {}
    if _GEN_DISABLE_THINKING:
        # vLLM/local-serving form: non-standard param -> nested chat_template_kwargs.
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
    if _GEN_QWEN_DISABLE_THINKING:
        # DashScope OpenAI-compatible form: top-level enable_thinking (required for
        # non-streaming Qwen calls, otherwise the server 400s).
        extra_body["enable_thinking"] = False
    if extra_body:
        extra["extra_body"] = extra_body
    return effective_max, extra


def _http_headers() -> Dict[str, str]:
    # Avoid optional Brotli decoding paths in httpx when brotli is not installed.
    return {"Accept-Encoding": "gzip, deflate"}


@lru_cache(maxsize=1)
def _get_sync_client() -> OpenAI:
    return OpenAI(
        base_url=MINE_BASE_URL,
        api_key=MINE_API_KEY,
        http_client=httpx.Client(**_httpx_client_kwargs()),
    )


@lru_cache(maxsize=1)
def _get_async_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=MINE_BASE_URL,
        api_key=MINE_API_KEY,
        http_client=httpx.AsyncClient(**_httpx_client_kwargs()),
    )


def _normalize_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    normalized = []
    for message in messages:
        if is_dataclass(message):
            normalized.append(asdict(message))
        elif isinstance(message, dict):
            normalized.append(message)
        else:
            normalized.append({"role": getattr(message, "role", "user"), "content": getattr(message, "content", str(message))})
    return normalized


def _record_chat_usage(model: str, messages: List[Dict[str, Any]], response_text: str, usage: Any) -> None:
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None

    if prompt_tokens is not None and completion_tokens is not None:
        record_usage(model, prompt_tokens, completion_tokens)
        return

    prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
    cost_count(prompt_text, response_text or "", model)


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(_LLM_MAX_ATTEMPTS))
async def achat(
        model: str,
        msg: List[Dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = 0.2,
        num_comps: Optional[int] = 1,
):
    client = _get_async_client()
    normalized_msg = _normalize_messages(msg)
    effective_max, extra_kwargs = _resolve_create_kwargs(max_tokens)
    if _GEN_TEMPERATURE is not None:
        temperature = _GEN_TEMPERATURE
    if LLM_DEBUG_REQUESTS:
        print(f"[LLM request] async model={model} temperature={temperature} max_tokens={effective_max} "
              f"disable_thinking={_GEN_DISABLE_THINKING} qwen_disable_thinking={_GEN_QWEN_DISABLE_THINKING}")
    chat_completion = await client.chat.completions.create(messages=normalized_msg, model=model,
                                                           max_tokens=effective_max,
                                                           temperature=temperature, **extra_kwargs)

    response = chat_completion.choices[0].message.content
    _record_chat_usage(model, normalized_msg, response, getattr(chat_completion, "usage", None))
    return response


@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(_LLM_MAX_ATTEMPTS))
def chat(
        model: str,
        msg: List[Dict],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = 0.2,
        num_comps: Optional[int] = 1,
):
    client = _get_sync_client()
    normalized_msg = _normalize_messages(msg)
    effective_max, extra_kwargs = _resolve_create_kwargs(max_tokens)
    if _GEN_TEMPERATURE is not None:
        temperature = _GEN_TEMPERATURE
    if LLM_DEBUG_REQUESTS:
        print(f"[LLM request] sync model={model} temperature={temperature} max_tokens={effective_max} "
              f"disable_thinking={_GEN_DISABLE_THINKING} qwen_disable_thinking={_GEN_QWEN_DISABLE_THINKING}")
    chat_completion = client.chat.completions.create(
        messages=normalized_msg,
        model=model,
        max_tokens=effective_max,
        temperature=temperature,
        **extra_kwargs,
    )

    response = chat_completion.choices[0].message.content
    _record_chat_usage(model, normalized_msg, response, getattr(chat_completion, "usage", None))
    return response


@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_name: str):
        self.model_name = model_name

    async def agen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:

        request_max_tokens = max_tokens
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        self.last_request_options = {
            "model": self.model_name,
            "max_tokens": request_max_tokens,
            "temperature": temperature,
            "num_comps": num_comps,
        }
        return await achat(
            self.model_name,
            messages,
            max_tokens=request_max_tokens,
            temperature=temperature,
            num_comps=num_comps,
        )

    def gen(
            self,
            messages: List[Message],
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        request_max_tokens = max_tokens
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS

        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        self.last_request_options = {
            "model": self.model_name,
            "max_tokens": request_max_tokens,
            "temperature": temperature,
            "num_comps": num_comps,
        }
        return chat(
            self.model_name,
            messages,
            max_tokens=request_max_tokens,
            temperature=temperature,
            num_comps=num_comps,
        )
