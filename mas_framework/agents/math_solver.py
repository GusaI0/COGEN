from typing import List, Any, Dict, Optional

from mas_framework.graph.node import Node
from mas_framework.agents.agent_registry import AgentRegistry
from mas_framework.llm.llm_registry import LLMRegistry
from mas_framework.prompt.prompt_set_registry import PromptSetRegistry
from mas_framework.tools.coding.python_executor import execute_code_get_return
from mas_framework.graph.node import strip_structured_answer_markers
from datasets.gsm8k_dataset import gsm_get_predict
from datasets.math_dataset import math_get_predict


def _code_execution_failed(answer: Any) -> bool:
    """True iff the Programming Expert's generated code raised or timed out at
    execution. A plain ``None`` (code ran but never assigned ``answer``) is NOT
    treated as failure, to avoid quarantining merely-uninformative-but-valid runs.
    Mirrors execute_code_get_return's failure sentinels."""
    if isinstance(answer, str):
        a = answer.strip()
        return a == "TIMEOUT" or a.startswith("Error occurred:")
    return False


def _code_failure_summary(answer: Any) -> str:
    s = "" if answer is None else str(answer)
    first = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
    if first.startswith("Error occurred:"):
        first = first[len("Error occurred:"):].strip()
    return first[:160]


@AgentRegistry.register('MathSolver')
class MathSolver(Node):
    def __init__(self, id: Optional[str] =None, role:str = None, domain: str = "", llm_name: str = "",
                 structured_output: bool = False, constraint: str = None):
        super().__init__(id, "MathSolver" ,domain, llm_name)
        self.llm = LLMRegistry.get(llm_name)
        self.prompt_set = PromptSetRegistry.get(domain)
        self.role = self.prompt_set.get_role() if role is None else role
        self.constraint = self.prompt_set.get_constraint(self.role) if constraint is None else constraint
        self.structured_output = structured_output
        
    def _process_inputs(self, raw_inputs:Dict[str,str], spatial_info:Dict[str,Dict], temporal_info:Dict[str,Dict], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """             
        system_prompt = self.constraint
        spatial_str = ""
        temporal_str = ""
        user_prompt = self.prompt_set.get_answer_prompt(question=raw_inputs["task"],role=self.role,round_idx=getattr(self, "_current_round", None))
        if self.role == "Math Solver":
            _hint = math_get_predict if self.domain == "math" else gsm_get_predict
            user_prompt += "(Hint: The answer is near to"
            for id, info in spatial_info.items():
                user_prompt += " "+_hint(info["output"])
            for id, info in temporal_info.items():
                user_prompt += " "+_hint(info["output"])
            user_prompt += ")."
        else:
            for id, info in spatial_info.items():
                spatial_str += f"Agent {id} as a {info['role']} his answer to this question is:\n\n{info['output']}\n\n"
            for id, info in temporal_info.items():
                temporal_str += f"Agent {id} as a {info['role']} his answer to this question was:\n\n{info['output']}\n\n"
            user_prompt += f"At the same time, there are the following responses to the same question for your reference:\n\n{spatial_str} \n\n" if len(spatial_str) else ""
            user_prompt += f"In the last round of dialogue, there were the following responses to the same question for your reference: \n\n{temporal_str}" if len(temporal_str) else ""
        if self.structured_output:
            if self.domain == "aqua":
                user_prompt += "\n\nKeep your normal reasoning. At the very end, add one extra machine-readable line with your final option preference:\nFINAL_ANSWER: <A/B/C/D/E>\nDo not put any text after this line."
            elif self.domain == "math":
                user_prompt += "\n\nKeep your normal reasoning. At the very end, add one extra machine-readable line with your final answer enclosed in \\boxed{}:\nFINAL_ANSWER: \\boxed{<answer>}\nDo not put any text after this line."
            else:
                user_prompt += "\n\nKeep your normal reasoning. At the very end, add one extra machine-readable line with your final numeric answer:\nFINAL_ANSWER: <number>\nDo not put any text after this line."
        return system_prompt, user_prompt
    
    def _execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        response = self.llm.gen(message)
        return response

    async def _async_execute(self, input:Dict[str,str],  spatial_info:Dict[str,Any], temporal_info:Dict[str,Any],**kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """
        """ The input type of this node is Dict """
        system_prompt, user_prompt = self._process_inputs(input, spatial_info, temporal_info)
        message = [{'role':'system','content':system_prompt},{'role':'user','content':user_prompt}]
        self.record_trace_messages(message)
        response = await self.llm.agen(message)
        if self.role == "Programming Expert":
            code_response = strip_structured_answer_markers(response)
            answer = execute_code_get_return(code_response.lstrip("```python\n").rstrip("\n```"))
            response += f"\nthe answer is {answer}"
            self._code_exec_failed = _code_execution_failed(answer)
            self._code_exec_summary = (
                _code_failure_summary(answer) if self._code_exec_failed else "")
        # print(f"#################system_prompt:{system_prompt}")
        # print(f"#################user_prompt:{user_prompt}")
        # print(f"#################response:{response}")
        return response
