import json
import os
from typing import Union, List, Literal, Any, Dict


OPTION_LETTERS = list("ABCDEFGHIJ")


class MMLUProDataset:
    """
    Dataset adapter for MMLU-Pro (JSONL format, 10-option multiple choice).
    Provides the same interface as MMLUDataset so it can be dropped in
    anywhere MMLUDataset is used.

    split: 'train' → mmlu_pro_train.jsonl
           'val'   → mmlu_pro_val.jsonl
    """

    DATA_DIR = os.path.join(os.path.dirname(__file__), "MMLU-pro", "b4_i10")

    def __init__(self, split: Union[Literal["train"], Literal["val"]]) -> None:
        self._split = split
        filename = f"mmlu_pro_{split}.jsonl"
        path = os.path.join(self.DATA_DIR, filename)
        self._records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self._records.append(json.loads(line))
        print(f"[MMLUProDataset] Loaded {len(self._records)} records from {path}")

    @staticmethod
    def get_domain() -> str:
        return "mmlu_pro"

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._records[index]

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, Any]:
        options = record["options"]
        lines = [record["question"]]
        for i, opt in enumerate(options):
            letter = OPTION_LETTERS[i] if i < len(OPTION_LETTERS) else str(i)
            lines.append(f"Option {letter}: {opt}")
        task_text = "\n".join(lines) + "\n"
        return {"task": task_text}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        return str(record["answer"])

    @staticmethod
    def postprocess_answer(answer: Union[str, List[str]]) -> str:
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        if not isinstance(answer, str):
            raise Exception("Expected string")
        if answer:
            pos = answer.find("answer is")
            if pos != -1:
                answer = answer[pos + len("answer is"):].strip(":").strip().strip("Option").strip()
            # Strip surrounding parentheses e.g. "(A)" → "A"
            answer = answer.strip("()")
            answer = answer[0].upper() if answer else ""
        return answer
