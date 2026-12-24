import shortuuid
import re
from typing import List, Any, Optional,Dict
from abc import ABC, abstractmethod
import warnings
import asyncio
import copy


_STRUCTURED_FINAL_ANSWER_LINE_RE = re.compile(
    r"(?i)^\s*(?:[-*]\s*)?(?:\*\*)?(?:#+\s*)?FINAL_ANSWER\s*:\s*.*?(?:\*\*)?\s*$"
)


_QUARANTINED_FAILED_CODE_STUB = (
    "[Programming Expert] attempted a code-based solution, but it failed to "
    "execute. Its output is withheld here to avoid propagating an erroneous "
    "result; rely on your own analysis and the other agents."
)


def strip_structured_answer_markers(text: Any) -> str:
    text = "" if text is None else str(text)
    if not text:
        return ""

    lines = text.splitlines()
    filtered = [
        line for line in lines
        if not _STRUCTURED_FINAL_ANSWER_LINE_RE.match(line)
    ]
    while filtered and not filtered[-1].strip():
        filtered.pop()
    return "\n".join(filtered).rstrip()


class Node(ABC):
    """
    Represents a processing unit within a graph-based framework.

    This class encapsulates the functionality for a node in a graph, managing
    connections to other nodes, handling inputs and outputs, and executing
    assigned operations. It supports both individual and aggregated processing modes.

    Attributes:
        id (uuid.UUID): Unique identifier for the node.
        agent_type(str): Associated agent name for node-specific operations.
        spatial_predecessors (List[Node]): Nodes that precede this node in the graph.
        spatial_successors (List[Node]): Nodes that succeed this node in the graph.
        inputs (List[Any]): Inputs to be processed by the node.
        outputs (List[Any]): Results produced after node execution.
        raw_inputs (List[Any]): The original input contains the question or math problem.
        last_memory (Dict[str,List[Any]]): Input and output of the previous timestamp.
        
    Methods:
        add_predecessor(operation): 
            Adds a node as a predecessor of this node, establishing a directed connection.
        add_successor(operation): 
            Adds a node as a successor of this node, establishing a directed connection.
        memory_update():
            Update the last_memory.
        get_spatial_info():
            Get all of the info from spatial spatial_predecessors.
        execute(**kwargs): 
            Processes the inputs through the node's operation, handling each input individually.
        _execute(input, **kwargs): 
            An internal method that defines how a single input is processed by the node. This method should be implemented specifically for each node type.
        _process_inputs(raw_inputs, spatial_info, temporal_info, **kwargs)->List[Any]:
            An internal medthod to process the raw_input, the spatial info and temporal info to get the final inputs.
    """

    def __init__(self, 
                 id: Optional[str],
                 agent_name:str="",
                 domain:str="", 
                 llm_name:str = "",
                 ):
        """
        Initializes a new Node instance.
        """
        self.id:str = id if id is not None else shortuuid.ShortUUID().random(length=4)
        self.agent_name:str = agent_name
        self.domain:str = domain
        self.llm_name:str = llm_name
        self.spatial_predecessors: List[Node] = []
        self.spatial_successors: List[Node] = []
        self.temporal_predecessors: List[Node] = []
        self.temporal_successors: List[Node] = []
        self.inputs: List[Any] = []
        self.outputs: List[Any] = []
        self.raw_inputs: List[Any] = []
        self.role = ""
        self.last_memory: Dict[str,List[Any]] = {'inputs':[],'outputs':[],'raw_inputs':[]}        
        self.trace_events = None
        self._last_trace_messages = None
        self._trace_context = {}
        self.quarantine_failed_code = False
        self.quarantine_keep_error = False
        self._code_exec_failed = False
        # One-line "{ExcType}: {message}" / "TIMEOUT" for the keep-error stub.
        self._code_exec_summary = ""

    @property
    def node_name(self):
        return self.__class__.__name__
    
    def add_predecessor(self, operation: 'Node', st='spatial'):
        if st == 'spatial' and operation not in self.spatial_predecessors:
            self.spatial_predecessors.append(operation)
            operation.spatial_successors.append(self)
        elif st == 'temporal' and operation not in self.temporal_predecessors:
            self.temporal_predecessors.append(operation)
            operation.temporal_successors.append(self)

    def add_successor(self, operation: 'Node', st='spatial'):
        if st =='spatial' and operation not in self.spatial_successors:
            self.spatial_successors.append(operation)
            operation.spatial_predecessors.append(self)
        elif st == 'temporal' and operation not in self.temporal_successors:
            self.temporal_successors.append(operation)
            operation.temporal_predecessors.append(self)

    def remove_predecessor(self, operation: 'Node', st='spatial'):
        if st =='spatial' and operation in self.spatial_predecessors:
            self.spatial_predecessors.remove(operation)
            operation.spatial_successors.remove(self)
        elif st =='temporal' and operation in self.temporal_predecessors:
            self.temporal_predecessors.remove(operation)
            operation.temporal_successors.remove(self)

    def remove_successor(self, operation: 'Node', st='spatial'):
        if st =='spatial' and operation in self.spatial_successors:
            self.spatial_successors.remove(operation)
            operation.spatial_predecessors.remove(self)
        elif st =='temporal' and operation in self.temporal_successors:
            self.temporal_successors.remove(operation)
            operation.temporal_predecessors.remove(self)

    def clear_connections(self):
        self.spatial_predecessors: List[Node] = []
        self.spatial_successors: List[Node] = []
        self.temporal_predecessors: List[Node] = []
        self.temporal_successors: List[Node] = []        
    
    def update_memory(self):
        self.last_memory['inputs'] = self.inputs
        self.last_memory['raw_outputs'] = self.outputs
        self.last_memory['outputs'] = self.get_public_outputs()
        self.last_memory['raw_inputs'] = self.raw_inputs

    def _sanitize_output_for_communication(self, output: Any) -> Any:
        if getattr(self, "structured_output", False):
            return strip_structured_answer_markers(output)
        return output

    def get_public_outputs(self) -> List[Any]:
        outputs = self.outputs if isinstance(self.outputs, list) else [self.outputs]
        return [self._sanitize_output_for_communication(output) for output in outputs]

    def get_public_output(self) -> Any:
        outputs = self.get_public_outputs()
        if len(outputs):
            return outputs[-1]
        return ""

    def _should_quarantine(self, predecessor: 'Node') -> bool:
        return (
            getattr(self, "quarantine_failed_code", False)
            and predecessor is not self
            and getattr(predecessor, "_code_exec_failed", False)
        )

    def _quarantine_stub(self, predecessor: 'Node') -> str:
        if getattr(self, "quarantine_keep_error", False):
            summary = getattr(predecessor, "_code_exec_summary", "") or "execution error"
            return (
                "[Programming Expert] attempted a code-based solution, but it failed "
                f"to execute ({summary}). The broken code and full traceback are "
                "withheld; do not repeat this approach."
            )
        return _QUARANTINED_FAILED_CODE_STUB

    def get_spatial_info(self)->Dict[str,Dict]:
        """ Return a dict that maps id to info. """
        spatial_info = {}
        if self.spatial_predecessors is not None:
            for predecessor in self.spatial_predecessors:
                predecessor_output = predecessor.get_public_output()
                predecessor_outputs = predecessor.outputs
                if isinstance(predecessor_outputs, list) and len(predecessor_outputs)==0:
                    continue
                if self._should_quarantine(predecessor):
                    predecessor_output = self._quarantine_stub(predecessor)
                spatial_info[predecessor.id] = {"role":predecessor.role,"output":predecessor_output}

        return spatial_info

    def get_temporal_info(self)->Dict[str,Any]:
        temporal_info = {}
        if self.temporal_predecessors is not None:
            for predecessor in self.temporal_predecessors:
                predecessor_outputs = predecessor.last_memory['outputs']
                if isinstance(predecessor_outputs, list) and len(predecessor_outputs):
                    predecessor_output = predecessor_outputs[-1]
                elif isinstance(predecessor_outputs, list) and len(predecessor_outputs)==0:
                    continue
                else:
                    predecessor_output = predecessor_outputs
                if self._should_quarantine(predecessor):
                    predecessor_output = self._quarantine_stub(predecessor)
                temporal_info[predecessor.id] = {"role":predecessor.role,"output":predecessor_output}
        
        return temporal_info
    
    def execute(
            self,
            input: Any,
            spatial_info_override: Optional[Dict[str, Dict]] = None,
            temporal_info_override: Optional[Dict[str, Dict]] = None,
            **kwargs
    ):
        self.outputs = []
        if hasattr(self, "_last_belief_revision_guard"):
            self._last_belief_revision_guard = None
        spatial_info: Dict[str, Dict] = self.get_spatial_info() if spatial_info_override is None else spatial_info_override
        temporal_info: Dict[str, Dict] = self.get_temporal_info() if temporal_info_override is None else temporal_info_override
        self._last_trace_messages = None
        error = None
        try:
            results = [self._execute(input, spatial_info, temporal_info, **kwargs)]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._record_trace(input, spatial_info, temporal_info, error=error)
            raise

        for result in results:
            if not isinstance(result, list):
                result = [result]
            self.outputs.extend(result)
        self._record_trace(input, spatial_info, temporal_info, error=error)
        return self.outputs


    async def async_execute(
            self,
            input: Any,
            spatial_info_override: Optional[Dict[str, Any]] = None,
            temporal_info_override: Optional[Dict[str, Any]] = None,
            **kwargs
    ):

        self.outputs = []
        if hasattr(self, "_last_belief_revision_guard"):
            self._last_belief_revision_guard = None
        spatial_info: Dict[str, Any] = self.get_spatial_info() if spatial_info_override is None else spatial_info_override
        temporal_info: Dict[str, Any] = self.get_temporal_info() if temporal_info_override is None else temporal_info_override
        self._last_trace_messages = None
        error = None
        try:
            tasks = [asyncio.create_task(self._async_execute(input, spatial_info, temporal_info, **kwargs))]
            results = await asyncio.gather(*tasks, return_exceptions=False)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._record_trace(input, spatial_info, temporal_info, error=error)
            raise
        for result in results:
            if not isinstance(result, list):
                result = [result]
            self.outputs.extend(result)
        self._record_trace(input, spatial_info, temporal_info, error=error)
        return self.outputs

    def record_trace_messages(self, messages):
        if self.trace_events is not None:
            self._last_trace_messages = copy.deepcopy(messages)

    def set_trace_context(self, **context):
        if self.trace_events is not None:
            self._trace_context = copy.deepcopy(context)

    def _record_trace(self, input, spatial_info, temporal_info, error=None):
        if self.trace_events is None:
            return
        spatial_predecessor_ids = [node.id for node in self.spatial_predecessors or []]
        spatial_successor_ids = [node.id for node in self.spatial_successors or []]
        temporal_predecessor_ids = [node.id for node in self.temporal_predecessors or []]
        temporal_successor_ids = [node.id for node in self.temporal_successors or []]
        self.trace_events.append({
            **copy.deepcopy(self._trace_context),
            "node_id": self.id,
            "node_name": self.node_name,
            "agent_name": self.agent_name,
            "role": self.role,
            "domain": self.domain,
            "llm_name": self.llm_name,
            "spatial_predecessor_ids": spatial_predecessor_ids,
            "spatial_successor_ids": spatial_successor_ids,
            "temporal_predecessor_ids": temporal_predecessor_ids,
            "temporal_successor_ids": temporal_successor_ids,
            "spatial_predecessor_count": len(spatial_predecessor_ids),
            "spatial_successor_count": len(spatial_successor_ids),
            "temporal_predecessor_count": len(temporal_predecessor_ids),
            "temporal_successor_count": len(temporal_successor_ids),
            "spatial_source_ids": list((spatial_info or {}).keys()),
            "temporal_source_ids": list((temporal_info or {}).keys()),
            "spatial_source_count": len(spatial_info or {}),
            "temporal_source_count": len(temporal_info or {}),
            "raw_input": copy.deepcopy(input),
            "spatial_info": copy.deepcopy(spatial_info),
            "temporal_info": copy.deepcopy(temporal_info),
            "llm_messages": copy.deepcopy(self._last_trace_messages),
            "llm_request_options": copy.deepcopy(getattr(getattr(self, "llm", None), "last_request_options", None)),
            "outputs": copy.deepcopy(self.outputs),
            "public_outputs": copy.deepcopy(self.get_public_outputs()),
            "belief_revision_guard": copy.deepcopy(getattr(self, "_last_belief_revision_guard", None)),
            "error": error,
        })
        self._trace_context = {}
               
    @abstractmethod
    def _execute(self, input:List[Any], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """

    @abstractmethod
    async def _async_execute(self, input:List[Any], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs):
        """ To be overriden by the descendant class """
        """ Use the processed input to get the result """

    @abstractmethod
    def _process_inputs(self, raw_inputs:List[Any], spatial_info:Dict[str,Any], temporal_info:Dict[str,Any], **kwargs)->List[Any]:
        """ To be overriden by the descendant class """
        """ Process the raw_inputs(most of the time is a List[Dict]) """
