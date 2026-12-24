from typing import List, Any, Dict, Optional
from collections import Counter
import re

from mas_framework.graph.node import Node
from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.llm.llm_registry import LLMRegistry
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry


def _format_dialogue_history(raw_inputs: Dict[str, Any]) -> str:
    history = raw_inputs.get("dialogue_history") if isinstance(raw_inputs, dict) else None
    if not history:
        return ""

    lines = []
    for event in history:
        if not isinstance(event, dict):
            lines.append(str(event))
            continue
        round_idx = event.get("round", "?")
        step_idx = event.get("step", "?")
        node_id = event.get("node_id", "unknown")
        agent_name = event.get("agent_name") or event.get("node_name") or "unknown"
        role = event.get("role", "unknown")
        outputs = event.get("outputs", [])
        if not isinstance(outputs, list):
            outputs = [outputs]
        output_text = "\n".join(str(output) for output in outputs) if outputs else "(no output)"
        header = f"Round {round_idx}, Step {step_idx}, Agent {node_id} ({agent_name}), role is {role}"
        error = event.get("error")
        if error:
            header += f", error is {error}"
        lines.append(f"{header}, output is:\n\n{output_text}")
    return "\n\n".join(lines)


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

    explicit_match = re.search(rf"(?im)^\s*FINAL_ANSWER\s*:\s*({cls})\s*$", text)
    if explicit_match:
        return explicit_match.group(1).upper()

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


def _majority_choice(choices: List[str], tie_break_order: List[str] = None, letters: str = "ABCD") -> str:
    filtered = [choice for choice in choices if choice in set(letters)]
    if not filtered:
        return ""
    counts = Counter(filtered)
    max_count = max(counts.values())
    winners = [choice for choice, count in counts.items() if count == max_count]
    if len(winners) == 1:
        return winners[0]
    for choice in tie_break_order or []:
        if choice in winners:
            return choice
    return sorted(winners)[0]


@AgentRegistry.register('FinalWriteCode')
class FinalWriteCode(Node):
    def __init__(self, id: Optional[str] =None, domain: str = "", llm_name: str = "", ):
        super().__init__(id, "FinalWriteCode" ,domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def _process_inputs(self, raw_inputs:Dict[str,str], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """
        self.role = self.prompt_set.get_decision_role()
        self.constraint = self.prompt_set.get_decision_constraint()          
        system_prompt = f"{self.role}.\n {self.constraint}"
        spatial_str = ""
        for id, info in spatial_info.items():
            if info['output'].startswith("```python") and info['output'].endswith("```"):  # is python code
                spatial_str += f"Agent {id} as a {info['role']} provides the following code:\n\n{info['output']}\n\n"
            else:
                spatial_str += f"Agent {id} as a {info['role']} provides the following info: {info['output']}\n\n"
        history_str = _format_dialogue_history(raw_inputs)
        user_prompt = f"The task is:\n\n{raw_inputs['task']}.\n At the same time, the outputs and feedbacks of other agents are as follows:\n\n{spatial_str}\n\n"
        if history_str:
            user_prompt += f"The full dialogue history across all communication rounds is as follows:\n\n{history_str}\n\n"
        return system_prompt, user_prompt
                
    def _execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
  
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        self.record_trace_messages(message)
        response = self.llm.gen(message)
        return response
    
    async def _async_execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
  
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        self.record_trace_messages(message)
        response = await self.llm.agen(message)
        return response


@AgentRegistry.register('FinalRefer')
class FinalRefer(Node):
    def __init__(self, id: Optional[str] =None, domain: str = "", llm_name: str = "", ):
        super().__init__(id, "FinalRefer" ,domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def _process_inputs(self, raw_inputs:Dict[str,str], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """
        self.role = self.prompt_set.get_decision_role()
        self.constraint = self.prompt_set.get_decision_constraint()          
        system_prompt = f"{self.role}.\n {self.constraint}"
        
        history_str = _format_dialogue_history(raw_inputs)
        dedup = getattr(self, "decision_dedup_spatial", False) and bool(history_str)
        decision_few_shot = self.prompt_set.get_decision_few_shot()
        user_prompt = f"{decision_few_shot} The task is:\n\n {raw_inputs['task']}."
        if not dedup:
            spatial_str = ""
            for id, info in spatial_info.items():
                spatial_str += id + ": " + info['output'] + "\n\n"
            user_prompt += f"\n At the same time, the output of other agents is as follows:\n\n{spatial_str}"
        if history_str:
            user_prompt += f"\n\nThe full dialogue history across all communication rounds is as follows:\n\n{history_str}"
        return system_prompt, user_prompt
                
    def _execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
  
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        self.record_trace_messages(message)
        response = self.llm.gen(message)
        return response

    async def _async_execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """

        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        self.record_trace_messages(message)
        response = await self.llm.agen(message)
        # print(f"################system prompt:{system_prompt}")
        # print(f"################user prompt:{user_prompt}")
        # print(f"################response:{response}")
        return response


@AgentRegistry.register('FinalStructuredVote')
class FinalStructuredVote(Node):
    def __init__(self, id: Optional[str] = None, domain: str = "", llm_name: str = "", ):
        super().__init__(id, "FinalStructuredVote", domain, llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    def _vote_from_inputs(self, raw_inputs: Dict[str, Any], spatial_info: Dict[str, Any]) -> str:
        letters = _domain_choice_letters(self.domain)
        history = raw_inputs.get("dialogue_history") if isinstance(raw_inputs, dict) else None
        if history:
            records = []
            for event in history:
                if not isinstance(event, dict):
                    continue
                outputs = event.get("outputs", [])
                if not isinstance(outputs, list):
                    outputs = [outputs]
                choices = [_extract_choice_letter(output, letters) for output in outputs]
                choice = next((value for value in choices if value), "")
                if not choice:
                    continue
                records.append({
                    "round": int(event.get("round") or 0),
                    "step": int(event.get("step") or 0),
                    "choice": choice,
                })
            if records:
                max_round = max(record["round"] for record in records)
                last_round_choices = [
                    record["choice"] for record in records
                    if record["round"] == max_round
                ]
                first_round_choices = [
                    record["choice"] for record in records
                    if record["round"] == min(item["round"] for item in records)
                ]
                all_choices = [record["choice"] for record in records]
                first_round_vote = _majority_choice(first_round_choices, letters=letters)
                all_vote = _majority_choice(all_choices, tie_break_order=[first_round_vote], letters=letters)
                return _majority_choice(
                    last_round_choices,
                    tie_break_order=[all_vote, first_round_vote],
                    letters=letters,
                )

        spatial_choices = [
            _extract_choice_letter(info.get("output", ""), letters)
            for info in spatial_info.values()
            if isinstance(info, dict)
        ]
        return _majority_choice(spatial_choices, letters=letters)

    def _process_inputs(self, raw_inputs: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs) -> List[Any]:
        return None

    def _execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        return self._vote_from_inputs(input, spatial_info)

    async def _async_execute(self, input: Dict[str, str], spatial_info: Dict[str, Any], temporal_info: Dict[str, Any], **kwargs):
        return self._vote_from_inputs(input, spatial_info)

@AgentRegistry.register('FinalDirect')
class FinalDirect(Node):
    def __init__(self, id: Optional[str] =None, domain: str = "", llm_name: str = "", ):
        """ Used for Directed IO """
        super().__init__(id, "FinalDirect")
        self.prompt_set = PromptSetRegistry.get(domain)
        
    def _process_inputs(self, raw_inputs:Dict[str,str], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """
        return None
                
    def _execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        output = ""
        info_list = []
        for info in spatial_info.values():
            info_list.append(info['output'])
        if len(info_list):
            output = info_list[-1]
        return output
    
    async def _async_execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        output = ""
        info_list = []
        for info in spatial_info.values():
            info_list.append(info['output'])
        if len(info_list):
            output = info_list[-1]
        return output


@AgentRegistry.register('FinalMajorVote')
class FinalMajorVote(Node):
    def __init__(self, id: Optional[str] =None, domain: str = "", llm_name: str = "", ):
        """ Used for Directed IO """
        super().__init__(id, "FinalMajorVote")
        self.prompt_set = PromptSetRegistry.get(domain)
        
    def _process_inputs(self, raw_inputs:Dict[str,str], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """
        return None
    
    def _execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        output_num = {}
        max_output = ""
        max_output_num = 0
        for info in spatial_info.values():
            processed_output = self.prompt_set.postprocess_answer(info['output'])
            if processed_output in output_num:
                output_num[processed_output] += 1
            else:
                output_num[processed_output] = 1
            if output_num[processed_output] > max_output_num:
                max_output = processed_output
                max_output_num = output_num[processed_output]
        return max_output
    
    async def _async_execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        output_num = {}
        max_output = ""
        max_output_num = 0
        for info in spatial_info.values():
            processed_output = self.prompt_set.postprocess_answer(info['output'])
            # print(processed_output)
            if processed_output in output_num:
                output_num[processed_output] += 1
            else:
                output_num[processed_output] = 1
            if output_num[processed_output] > max_output_num:
                max_output = processed_output
                max_output_num = output_num[processed_output]
        return max_output
