from mas_framework.utils.globals import Cost, PromptTokens, CompletionTokens, record_scoped_usage
import tiktoken

def cal_token(model:str, text:str):
    try:
        encoder = tiktoken.encoding_for_model(model)
    except KeyError:
        encoder = tiktoken.get_encoding("cl100k_base")
    num_tokens = len(encoder.encode(text))
    return num_tokens

def cost_count(prompt, response, model_name):
    branch: str
    prompt_len: int
    completion_len: int
    price: float

    prompt_len = cal_token(model_name, prompt)
    completion_len = cal_token(model_name, response)
    # print('before', model_name)
    if "dall-e" in model_name:
        branch = "dall-e"
        price = 0.0
        prompt_len = 0
        completion_len = 0
    else:
        price = price_from_usage(model_name, prompt_len, completion_len)
        if price is None:
            price = 0.0

    record_usage(model_name, prompt_len, completion_len, price=price)

    # print(f"Prompt Tokens: {prompt_len}, Completion Tokens: {completion_len}")
    return price, prompt_len, completion_len


def _resolve_model_pricing(model_name: str):
    normalized_name = (model_name or "").strip()
    alias_groups = [
        ("gpt-4", ["gpt-4o-mini", "gpt-4o-2024-08-06", "gpt-4o"]),
        ("gpt-3.5", ["gpt-3.5-turbo"]),
    ]

    for branch, aliases in alias_groups:
        for alias in aliases:
            if normalized_name == alias or normalized_name.startswith(f"{alias}-"):
                if alias in OPENAI_MODEL_INFO.get(branch, {}):
                    return OPENAI_MODEL_INFO[branch][alias]

    for branch in ("gpt-4", "gpt-3.5", "dall-e"):
        if normalized_name in OPENAI_MODEL_INFO.get(branch, {}):
            return OPENAI_MODEL_INFO[branch][normalized_name]

    return None


def price_from_usage(model_name: str, prompt_tokens: int, completion_tokens: int):
    pricing = _resolve_model_pricing(model_name)
    if pricing is None:
        return None
    return prompt_tokens * pricing["input"] / 1000 + completion_tokens * pricing["output"] / 1000


def record_usage(model_name: str, prompt_tokens: int, completion_tokens: int, price=None):
    if price is None:
        price = price_from_usage(model_name, prompt_tokens, completion_tokens)
        if price is None:
            price = 0.0

    Cost.instance().value += float(price)
    PromptTokens.instance().value += int(prompt_tokens)
    CompletionTokens.instance().value += int(completion_tokens)
    record_scoped_usage(price, prompt_tokens, completion_tokens)
    return price

OPENAI_MODEL_INFO ={
    "gpt-4": {
        "current_recommended": "gpt-4-1106-preview",
        "gpt-4-0125-preview": {
            "context window": 128000, 
            "training": "Jan 2024", 
            "input": 0.01, 
            "output": 0.03
        },      
        "gpt-4-1106-preview": {
            "context window": 128000, 
            "training": "Apr 2023", 
            "input": 0.01, 
            "output": 0.03
        },
        "gpt-4-vision-preview": {
            "context window": 128000, 
            "training": "Apr 2023", 
            "input": 0.01, 
            "output": 0.03
        },
        "gpt-4": {
            "context window": 8192, 
            "training": "Sep 2021", 
            "input": 0.03, 
            "output": 0.06
        },
        "gpt-4-0314": {
            "context window": 8192, 
            "training": "Sep 2021", 
            "input": 0.03, 
            "output": 0.06
        },
        "gpt-4-32k": {
            "context window": 32768, 
            "training": "Sep 2021", 
            "input": 0.06, 
            "output": 0.12
        },
        "gpt-4-32k-0314": {
            "context window": 32768, 
            "training": "Sep 2021", 
            "input": 0.06, 
            "output": 0.12
        },
        "gpt-4-0613": {
            "context window": 8192, 
            "training": "Sep 2021", 
            "input": 0.06, 
            "output": 0.12
        },
        "gpt-4o": {
            "context window": 128000, 
            "training": "Jan 2024", 
            "input": 0.005, 
            "output": 0.015
        },
        "gpt-4o-2024-08-06": {
            "context window": 128000,
            "training": "Jan 2024",
            "input": 0.005,
            "output": 0.015
        },
        "gpt-4o-mini": {
            "context window": 128000,
            "training": "Jul 2024",
            "input": 0.00015,
            "output": 0.0006
        }, 
    },
    "gpt-3.5": {
        "current_recommended": "gpt-3.5-turbo-1106",
        "gpt-3.5-turbo-0125": {
            "context window": 16385, 
            "training": "Jan 2024", 
            "input": 0.0010, 
            "output": 0.0020
        },
        "gpt-3.5-turbo-1106": {
            "context window": 16385, 
            "training": "Sep 2021", 
            "input": 0.0010, 
            "output": 0.0020
        },
        "gpt-3.5-turbo-instruct": {
            "context window": 4096, 
            "training": "Sep 2021", 
            "input": 0.0015, 
            "output": 0.0020
        },
        "gpt-3.5-turbo": {
            "context window": 4096, 
            "training": "Sep 2021", 
            "input": 0.0015, 
            "output": 0.0020
        },
        "gpt-3.5-turbo-0301": {
            "context window": 4096, 
            "training": "Sep 2021", 
            "input": 0.0015, 
            "output": 0.0020
        },
        "gpt-3.5-turbo-0613": {
            "context window": 16384, 
            "training": "Sep 2021", 
            "input": 0.0015, 
            "output": 0.0020
        },
        "gpt-3.5-turbo-16k-0613": {
            "context window": 16384, 
            "training": "Sep 2021", 
            "input": 0.0015, 
            "output": 0.0020
        }
    },
    "dall-e": {
        "current_recommended": "dall-e-3",
        "dall-e-3": {
            "release": "Nov 2023",
            "standard": {
                "1024×1024": 0.040,
                "1024×1792": 0.080,
                "1792×1024": 0.080
            },
            "hd": {
                "1024×1024": 0.080,
                "1024×1792": 0.120,
                "1792×1024": 0.120
            }
        },
        "dall-e-2": {
            "release": "Nov 2022",
            "1024×1024": 0.020,
            "512×512": 0.018,
            "256×256": 0.016
        }
    }
}
