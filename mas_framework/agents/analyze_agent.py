from typing import List, Any, Dict, Optional
import re

from mas_framework.graph.node import Node
from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.llm.llm_registry import LLMRegistry
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from mas_framework.tools.search.wiki import search_wiki_main


def find_strings_between_pluses(text):
    return re.findall(r'\@(.*?)\@', text)


def _domain_choice_letters(domain: str) -> str:
    """Allowed option letters per domain. Default 'ABCD' keeps non-MMLU-type behavior."""
    if domain == "mmlu_pro":
        return "ABCDEFGHIJ"
    return "ABCD"


def _extract_choice_letter(answer: Any, letters: str = "ABCD") -> str:
    if isinstance(answer, list):
        answer = answer[0] if answer else ""
    text = str(answer or "").strip()
    if not text:
        return ""
    cls = f"[{letters}]"

    explicit_match = re.search(rf"(?im)^\s*FINAL_ANSWER\s*:\s*({cls})\b", text)
    if explicit_match:
        return explicit_match.group(1).upper()

    private_match = re.search(rf"(?im)^\s*PRIVATE_ANSWER\s*:\s*({cls})\b", text)
    if private_match:
        return private_match.group(1).upper()

    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if re.fullmatch(cls, first_line, flags=re.I):
        return first_line.upper()

    patterns = [
        rf"(?i)\b(?:final\s+answer|correct\s+answer|answer|option)\s*[:\-]?\s*(?:option\s*)?({cls})\b",
        rf"(?i)\b({cls})\s*[:\.\)]\s",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).upper()

    first_char = text[0].upper()
    return first_char if first_char in set(letters) else ""


def _extract_labeled_choice(text: str, label: str, letters: str = "ABCD") -> str:
    match = re.search(rf"(?im)^\s*{re.escape(label)}\s*:\s*(?:Option\s*)?([{letters}])\b", text or "")
    return match.group(1).upper() if match else ""


def _extract_labeled_section(text: str, label: str, next_labels: List[str]) -> str:
    if not text:
        return ""
    label_pattern = re.escape(label)
    next_pattern = "|".join(re.escape(item) for item in next_labels)
    pattern = rf"(?ims)^\s*{label_pattern}\s*:\s*(.*?)(?=^\s*(?:{next_pattern})\s*:|\Z)"
    match = re.search(pattern, text)
    return match.group(1).strip() if match else ""


def _cites_source_id(text: str, source_id: str) -> bool:
    escaped = re.escape(str(source_id))
    patterns = [
        rf"(?i)\bAgent\s+{escaped}\b",
        rf"(?i)(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])",
    ]
    return any(re.search(pattern, text or "") for pattern in patterns)


def _rewrite_final_answer(response: str, final_answer: str, guard_note: str) -> str:
    kept_lines = [
        line for line in str(response or "").splitlines()
        if not re.match(r"(?i)^\s*FINAL_ANSWER\s*:", line)
        and not re.match(r"(?i)^\s*BELIEF_REVISION_GUARD\s*:", line)
    ]
    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()
    kept_lines.append(f"BELIEF_REVISION_GUARD: {guard_note}")
    kept_lines.append(f"FINAL_ANSWER: {final_answer}")
    return "\n".join(kept_lines)


@AgentRegistry.register('AnalyzeAgent')
class AnalyzeAgent(Node):
    def __init__(self, id: Optional[str] = None, role: str = None, domain: str = "", llm_name: str = "",
                 constraint: str = None, structured_output: bool = False,
                 anti_cascade_reconcile: bool = False,
                 belief_revision_guard: bool = False):
        super().__init__(id, "AnalyzeAgent", domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.prompt_set.get_analyze_constraint(self.role) if constraint is None else constraint
        self.structured_output = structured_output
        self.anti_cascade_reconcile = anti_cascade_reconcile
        self.belief_revision_guard = belief_revision_guard
        self._last_belief_revision_guard = None
        self.wiki_summary = ""

    async def _process_inputs(self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Dict],
                              temporal_info: Dict[str, Dict], **kwargs) -> List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """
        system_prompt = f"{self.constraint}"
        if self.domain == "mmlu_pro":
            choice_hint = "A/B/C/D/E/F/G/H/I/J"
        else:
            choice_hint = "A/B/C/D"
        if self.belief_revision_guard and self.domain in ("mmlu", "mmlu_pro"):
            system_prompt += f"""

Use this belief-revision contract while preserving your assigned role and the directed graph context.
You must first solve the task from the question itself, then audit only the agent outputs provided to you.
Repeated claims from the same source and your own previous answer are dependent evidence, not new votes.
Your final answer may differ from your private answer only when accepted evidence cites a specific provided Agent id and gives a concrete fact, rule, calculation, or option-level contradiction.
Do not revise because of confidence, repetition, agreement, or majority alone.

Use exactly these machine-readable fields:
PRIVATE_ANSWER: <{choice_hint}>
PRIVATE_REASON: <brief reason>
ACCEPTED_EVIDENCE: <NONE, or Agent id(s) plus concrete evidence that defeats your private reasoning>
REJECTED_EVIDENCE: <NONE, or weak/repeated/social evidence you rejected>
FINAL_ANSWER: <{choice_hint}>
Do not put text after the FINAL_ANSWER line.
"""
        elif self.anti_cascade_reconcile and self.domain in ("mmlu", "mmlu_pro"):
            system_prompt += f"""

Use this anti-cascade protocol while preserving your assigned role and the directed graph context:
1. First form an independent answer from the task itself. Write it as: PRIVATE_ANSWER: <{choice_hint}>.
2. Then audit only the agent outputs provided to you. Treat repeated claims from the same source or your own previous answer as dependent evidence, not as new votes.
3. Change your answer only if another agent provides a concrete fact, rule, calculation, or option-level contradiction that defeats your private reasoning. Mere confidence, repetition, or agreement is not sufficient.
4. Briefly state which predecessor evidence you accepted or rejected.
5. End with exactly one machine-readable line: FINAL_ANSWER: <{choice_hint}>. Do not put text after that line.
"""
        if self.structured_output and self.domain in ("mmlu", "mmlu_pro"):
            system_prompt += f"""

Keep your normal role-specific reasoning and response style. At the very end of your response, add one extra machine-readable line with your final option preference:
FINAL_ANSWER: <{choice_hint}>
Do not put any text after this line.
"""
        user_prompt = f"The task is: {raw_inputs['task']}\n" if self.role != 'Fake' else self.prompt_set.get_adversarial_answer_prompt(
            raw_inputs['task'])
        spatial_str = ""
        temporal_str = ""
        for id, info in spatial_info.items():
            if self.role == 'Wiki Searcher' and info['role'] == 'Knowlegable Expert':
                queries = find_strings_between_pluses(info['output'])
                wiki = await search_wiki_main(queries)
                if len(wiki):
                    self.wiki_summary = ".\n".join(wiki)
                    user_prompt += f"The key entities of the problem are explained in Wikipedia as follows:{self.wiki_summary}"
            spatial_str += f"Agent {id}, role is {info['role']}, output is:\n\n {info['output']}\n\n"
        for id, info in temporal_info.items():
            temporal_str += f"Agent {id}, role is {info['role']}, output is:\n\n {info['output']}\n\n"

        user_prompt += f"At the same time, the outputs of other agents are as follows:\n\n{spatial_str} \n\n" if len(
            spatial_str) else ""
        user_prompt += f"In the last round of dialogue, the outputs of other agents were: \n\n{temporal_str}" if len(
            temporal_str) else ""
        return system_prompt, user_prompt

    def _apply_belief_revision_guard(
            self,
            response: str,
            spatial_info: Dict[str, Dict],
            temporal_info: Dict[str, Dict],
    ) -> str:
        guard_record = {
            "enabled": bool(self.belief_revision_guard and self.domain in ("mmlu", "mmlu_pro")),
            "status": "disabled",
            "private_answer": "",
            "final_answer": "",
            "accepted_evidence": "",
            "cited_source_ids": [],
            "supporting_source_ids": [],
            "applied": False,
        }
        self._last_belief_revision_guard = guard_record
        if not guard_record["enabled"]:
            return response

        response_text = str(response or "")
        letters = _domain_choice_letters(self.domain)
        private_answer = _extract_labeled_choice(response_text, "PRIVATE_ANSWER", letters)
        final_answer = _extract_labeled_choice(response_text, "FINAL_ANSWER", letters) or _extract_choice_letter(response_text, letters)
        accepted_evidence = _extract_labeled_section(
            response_text,
            "ACCEPTED_EVIDENCE",
            ["REJECTED_EVIDENCE", "FINAL_ANSWER", "PRIVATE_ANSWER", "PRIVATE_REASON"],
        )
        guard_record.update({
            "status": "parsed",
            "private_answer": private_answer,
            "final_answer": final_answer,
            "accepted_evidence": accepted_evidence,
        })

        valid_letters = set(letters)
        if private_answer not in valid_letters or final_answer not in valid_letters:
            guard_record["status"] = "unparseable"
            return response
        if private_answer == final_answer:
            guard_record["status"] = "unchanged_private_equals_final"
            return response

        accepted_lower = accepted_evidence.strip().lower()
        has_accepted_evidence = bool(accepted_lower) and accepted_lower not in {
            "none", "n/a", "na", "no", "no accepted evidence"
        }
        source_infos = {}
        for source_id, info in (spatial_info or {}).items():
            if source_id != self.id:
                source_infos[source_id] = info
        for source_id, info in (temporal_info or {}).items():
            if source_id != self.id:
                source_infos[source_id] = info

        cited_source_ids = [
            source_id for source_id in source_infos
            if _cites_source_id(accepted_evidence, source_id)
        ]
        supporting_source_ids = [
            source_id for source_id in cited_source_ids
            if _extract_choice_letter(source_infos[source_id].get("output", ""), letters) == final_answer
        ]
        guard_record["cited_source_ids"] = list(cited_source_ids)
        guard_record["supporting_source_ids"] = list(supporting_source_ids)

        if has_accepted_evidence and supporting_source_ids:
            guard_record["status"] = "revision_allowed"
            return response

        guard_record["status"] = "revision_blocked_no_supported_evidence"
        guard_record["applied"] = True
        reason_parts = []
        if not has_accepted_evidence:
            reason_parts.append("no_accepted_evidence")
        if not cited_source_ids:
            reason_parts.append("no_cited_source")
        elif not supporting_source_ids:
            reason_parts.append("cited_sources_do_not_support_final")
        reason = ",".join(reason_parts) or "unsupported_revision"
        return _rewrite_final_answer(
            response_text,
            private_answer,
            f"revision_rejected; reason={reason}; original_final={final_answer}; guarded_final={private_answer}",
        )

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict], **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """

        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}]
        self.record_trace_messages(message)
        response = self.llm.gen(message)
        response = self._apply_belief_revision_guard(response, spatial_info, temporal_info)
        return response

    async def _async_execute(self, input: Dict[str, str], spatial_info: Dict[str, Dict], temporal_info: Dict[str, Dict],
                             **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        system_prompt, user_prompt = await self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_prompt}]
        self.record_trace_messages(message)
        # print(f"################system prompt:{system_prompt}")
        # print(f"################user prompt:{user_prompt}")
        response = await self.llm.agen(message)
        if self.wiki_summary != "":
            response += f"\n\n{self.wiki_summary}"
            self.wiki_summary = ""
        response = self._apply_belief_revision_guard(response, spatial_info, temporal_info)
        # print(f"################system prompt:{system_prompt}")
        # print(f"################user prompt:{user_prompt}")
        # print(f"################response:{response}")
        return response
