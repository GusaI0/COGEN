"""Loader for the MATH mathematical reasoning benchmark."""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Union


DEFAULT_MATH_DIR = "datasets/MATH"
MATH_SPLITS = ("train", "test")


def load_math(
    split: Union[Literal["train"], Literal["test"], Literal["all"]] = "test",
    data_dir: Union[str, Path] = DEFAULT_MATH_DIR,
) -> List[Dict[str, Any]]:
    """Load MATH records from the original directory layout or JSONL/JSON files."""
    data_dir = Path(data_dir)
    if split == "all":
        records: List[Dict[str, Any]] = []
        for split_name in MATH_SPLITS:
            records.extend(load_math(split_name, data_dir))
        return records
    if split not in MATH_SPLITS:
        raise ValueError(f"Unsupported MATH split: {split}")

    split_path = data_dir / split
    if not split_path.exists():
        jsonl_path = data_dir / f"{split}.jsonl"
        json_path = data_dir / f"{split}.json"
        if jsonl_path.exists():
            return math_data_process(_read_jsonl(jsonl_path), split=split, source_path=str(jsonl_path))
        if json_path.exists():
            return math_data_process(_read_json(json_path), split=split, source_path=str(json_path))
        raise FileNotFoundError(
            f"MATH split not found under {data_dir}. Expected {split_path}, "
            f"{jsonl_path}, or {json_path}."
        )

    raw_records: List[Dict[str, Any]] = []
    source_paths: List[str] = []
    for path in sorted(split_path.rglob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        raw_records.append(raw)
        source_paths.append(str(path))
    if not raw_records:
        raise FileNotFoundError(f"No MATH JSON files found under {split_path}.")
    return math_data_process(raw_records, split=split, source_path=source_paths)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return records


def _read_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "records", "examples", "math"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"MATH JSON must contain a record list: {path}")


def math_data_process(
    records: Iterable[Dict[str, Any]],
    split: str = "",
    source_path: Union[str, List[str]] = "",
) -> List[Dict[str, Any]]:
    processed = []
    source_paths = source_path if isinstance(source_path, list) else None
    common_source_path = "" if source_paths is not None else str(source_path)

    for index, raw in enumerate(records):
        problem = str(raw.get("problem", raw.get("question", ""))).strip()
        if not problem:
            raise ValueError(f"MATH record {index} is missing 'problem'.")
        solution = str(raw.get("solution", raw.get("answer", ""))).strip()
        if not solution:
            raise ValueError(f"MATH record {index} is missing 'solution'.")

        record_source_path = source_paths[index] if source_paths is not None else common_source_path
        item = dict(raw)
        item.update(
            {
                "problem": problem,
                "solution": solution,
                "level": raw.get("level", ""),
                "type": raw.get("type", raw.get("subject", "")),
                "answer": extract_math_answer(solution),
                "split": raw.get("split", split),
                "_benchmark": "math",
                "_source_path": record_source_path,
                "_source_index": index,
                "task": math_record_to_task({"problem": problem}),
            }
        )
        processed.append(item)
    return processed


def math_record_to_task(record: Dict[str, Any]) -> str:
    return str(record["problem"]).strip()


def math_record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
    return {"task": math_record_to_task(record)}


def math_record_to_target_answer(record: Dict[str, Any]) -> str:
    answer = record.get("answer")
    if answer is None:
        answer = extract_math_answer(str(record["solution"]))
    return normalize_math_answer(answer)


def extract_math_answer(solution: str) -> str:
    boxed_text_answer = re.findall(
        r"\\(?:boxed|fbox)\{\\text\{(?:[Tt]he\s+answer\s+is\s*)?\}\s*([^{}]+)\}",
        solution,
    )
    if boxed_text_answer:
        return normalize_math_answer(boxed_text_answer[-1])

    boxed = _last_boxed_content(solution)
    if boxed is not None:
        return normalize_math_answer(boxed)

    patterns = (
        r"(?:the\s+)?answer\s+is\s*:?\s*(.+?)(?:\.|$)",
        r"answer\s*:\s*(.+?)(?:\.|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, solution, re.I | re.S)
        if match:
            return normalize_math_answer(match.group(1))
    return ""


def _last_boxed_content(text: str) -> Union[str, None]:
    markers = ("\\boxed{", "\\fbox{")
    last_start = -1
    marker_len = 0
    for marker in markers:
        start = text.rfind(marker)
        if start > last_start:
            last_start = start
            marker_len = len(marker)
    if last_start < 0:
        return None

    index = last_start + marker_len
    depth = 1
    chars: List[str] = []
    while index < len(text):
        char = text[index]
        if char == "{":
            depth += 1
            chars.append(char)
        elif char == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars).strip()
            chars.append(char)
        else:
            chars.append(char)
        index += 1
    return None


def normalize_math_answer(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    boxed = _last_boxed_content(text)
    if boxed is not None:
        text = boxed
    text = text.strip("$")
    text = text.strip()
    text = re.sub(r"^\\\((.*)\\\)$", r"\1", text)
    text = re.sub(r"^\\\[(.*)\\\]$", r"\1", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\,", "").replace("\\!", "")
    text = re.sub(r"\\text\{(?:[Tt]he\s+answer\s+is\s*)?([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"^(?:[Tt]he\s+)?answer\s+is\s*:?", "", text)
    text = re.sub(r"\s+", "", text)
    text = text.rstrip(".")
    text = text.rstrip("$")
    return text


def normalize_math_answer_for_compare(value: Any) -> str:
    """Normalize common MATH answer formatting variants for exact-string scoring."""
    text = normalize_math_answer(value)
    if not text:
        return ""
    text = text.rstrip(".")
    text = text.replace("π", "\\pi").replace("∞", "\\infty")
    text = text.replace("−", "-").replace("°", "")
    text = text.replace("\\$", "").replace("$", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = _strip_assignment_or_membership_prefix(text)
    text = _strip_ordinal_suffix(text)
    text = _repair_malformed_latex_fraction(text)
    text = _strip_math_compare_suffixes(text)
    text = _strip_numeric_commas(text)
    text = _normalize_single_choice_answer(text)
    text = _normalize_latex_fraction_shorthand(text)
    text = _strip_math_compare_suffixes(text)
    return text


def math_answers_equal(prediction: Any, gold: Any) -> bool:
    prediction = normalize_math_answer_for_compare(prediction)
    gold = normalize_math_answer_for_compare(gold)
    if not prediction or not gold:
        return False
    if prediction == gold:
        return True
    if _math_unordered_comma_lists_equal(prediction, gold):
        return True
    return _math_symbolically_equal(prediction, gold)


def _strip_assignment_or_membership_prefix(text: str) -> str:
    """Treat simple answer decorations like x=5 or x in [a,b] as formatting."""
    match = re.fullmatch(r"[A-Za-z]=(.+)", text)
    if match:
        return match.group(1)
    match = re.fullmatch(r"[A-Za-z](?:\\in|∈)([\[\(].+[\]\)])", text)
    if match:
        return match.group(1)
    return text


def _strip_ordinal_suffix(text: str) -> str:
    match = re.fullmatch(r"([+-]?\d+)(?:\^\{?(?:st|nd|rd|th)\}?|(?:st|nd|rd|th))", text, re.I)
    return match.group(1) if match else text


def _repair_malformed_latex_fraction(text: str) -> str:
    atom = r"([+-]?(?:\d+(?:\.\d+)?|[A-Za-z]|\\pi))"
    replacements = (
        (rf"\\frac\{{{atom}\)\{{{atom}\}}", r"\\frac{\1}{\2}"),
        (rf"\\frac\{{{atom}\){atom}\)", r"\\frac{\1}{\2}"),
        (rf"\\frac\({atom}\)\({atom}\)", r"\\frac{\1}{\2}"),
        (rf"\\frac\({atom}\)\{{{atom}\}}", r"\\frac{\1}{\2}"),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    return text


def _strip_math_compare_suffixes(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"(?i)(?:degrees?|deg)\.?$", "", text)
        text = re.sub(r"(?:\^\{?\\circ\}?|\\degree)$", "", text)
        text = re.sub(r"(?:\\%|%)$", "", text)
        text = re.sub(r"(?i)(?<=[0-9}])(?:cents?|dollars?|units?)\.?$", "", text)
    return text


def _strip_numeric_commas(text: str) -> str:
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return text.replace(",", "")
    return text


def _normalize_single_choice_answer(text: str) -> str:
    match = re.fullmatch(r"\(([A-Za-z])\)", text)
    return match.group(1) if match else text


def _normalize_latex_fraction_shorthand(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
        text = re.sub(r"\\frac\{([^{}]+)\}([+-]?(?:\d+|[A-Za-z]|\\pi))", r"\1/\2", text)
        text = re.sub(r"\\frac([+-]?(?:\d|[A-Za-z]|\\pi))\{([^{}]+)\}", r"\1/\2", text)
        text = re.sub(r"\\frac([+-]?\d)([+-]?\d)", r"\1/\2", text)
        text = re.sub(r"\\frac([A-Za-z])([A-Za-z0-9])", r"\1/\2", text)
    return text


def _math_unordered_comma_lists_equal(prediction: str, gold: str) -> bool:
    pred_parts = _split_bare_comma_answer(prediction)
    gold_parts = _split_bare_comma_answer(gold)
    if len(pred_parts) < 2 or len(pred_parts) != len(gold_parts):
        return False

    unmatched = list(gold_parts)
    for pred_part in pred_parts:
        match_index = next(
            (
                index
                for index, gold_part in enumerate(unmatched)
                if pred_part == gold_part or _math_symbolically_equal(pred_part, gold_part)
            ),
            None,
        )
        if match_index is None:
            return False
        unmatched.pop(match_index)
    return True


def _split_bare_comma_answer(text: str) -> List[str]:
    if not text or text[0] in "([{" or text[-1] in ")]}":
        return []
    if any(token in text for token in ("=", "<", ">", "\\in", "∈", "|", ":")):
        return []

    parts: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                return []
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    if not parts:
        return []
    parts.append(text[start:])
    if any(not part for part in parts):
        return []
    return parts


def _math_symbolically_equal(prediction: str, gold: str) -> bool:
    if not (_looks_like_single_algebraic_expression(prediction) and _looks_like_single_algebraic_expression(gold)):
        return False

    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except ImportError:
        return False

    transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
    try:
        lhs = parse_expr(_to_sympy_expression(prediction), transformations=transformations, evaluate=True)
        rhs = parse_expr(_to_sympy_expression(gold), transformations=transformations, evaluate=True)
        return bool(sympy.simplify(lhs - rhs) == 0)
    except Exception:
        return False


def _looks_like_single_algebraic_expression(text: str) -> bool:
    if not text or re.fullmatch(r"[A-Za-z]", text):
        return False
    if any(token in text for token in (",", "=", "<", ">", "[", "]", "|", ":")):
        return False
    commands = re.findall(r"\\[A-Za-z]+", text)
    allowed_commands = {"\\pi", "\\sqrt", "\\cdot", "\\times"}
    if any(command not in allowed_commands for command in commands):
        return False
    plain = re.sub(r"\\(?:pi|sqrt|cdot|times)", "", text)
    return bool(re.search(r"[0-9A-Za-z]", plain))


def _to_sympy_expression(text: str) -> str:
    expr = text
    expr = expr.replace("\\pi", "pi")
    expr = expr.replace("\\cdot", "*").replace("\\times", "*")
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
    expr = re.sub(r"\\sqrt([A-Za-z0-9])", r"sqrt(\1)", expr)
    expr = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", expr)
    return expr


def math_postprocess_answer(answer: Union[str, List[str]]) -> str:
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    if not isinstance(answer, str):
        raise TypeError(f"Expected str, got {type(answer)}")
    extracted = extract_math_answer(answer)
    if extracted:
        return extracted
    candidates = []
    for line in answer.splitlines():
        match = re.search(r"(?:the\s+)?answer\s+is\s*:?\s*(.+)$", line, re.I)
        if match:
            candidates.append(match.group(1).strip())
    for candidate in candidates:
        extracted = extract_math_answer(candidate)
        processed = extracted or normalize_math_answer(candidate)
        if processed:
            return processed
    return ""


# --- Public API used across the pipeline -------------------------------------
# The rest of the codebase imports `math_get_predict` (raw text -> predicted
# answer string) and `compare_math_answers` (pred, gold -> bool). Expose them as
# thin wrappers over this parser's `math_postprocess_answer` / `math_answers_equal`.
def math_get_predict(text):
    if text is None:
        return ""
    return math_postprocess_answer(text)


def compare_math_answers(pred, target):
    return bool(math_answers_equal(pred, target))
