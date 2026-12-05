# Implement class TaskMemoryManager, to handle the pipeline for extracting structured memories from execution history, checking for duplicates and storing them in ChromaDB

import os
import sys
import json
import uuid
import inspect
import chromadb
from typing import Dict
from openai import AsyncOpenAI
from pydantic import BaseModel
from dataclasses import dataclass, field
from typing import Any, List, Type, Union, Optional, Callable
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Point Python to the folder one level up, named '04' so from scratch_agents import ToolCall works
import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
from scratch_agents import tool
from scratch_agents import Field
from scratch_agents import Event
from scratch_agents import Message
from scratch_agents import BaseTool
from scratch_agents import ToolCall
from scratch_agents import ToolResult
from scratch_agents import AgentResult
from scratch_agents import ContentItem
from scratch_agents import LlmResponse
# from scratch_agents import ExecutionContext
# from scratch_agents import LlmClient
# from scratch_agents import LlmRequest


# Instead of using "from scratch_agents import ExecutionContext", define a new version with memory_manager
@dataclass
class ExecutionContext:
    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    events: List[Event] = field(default_factory=list)
    current_step: int = 0
    state: Dict[str, Any] = field(default_factory=dict)
    final_result: Optional[str | BaseModel] = None
    memory_manager: Optional[Any] = None

    def add_event(self, event: Event):
        self.events.append(event)

    def increment_step(self):
        self.current_step += 1


# Instead of using "from scratch_agents import LlmRequest", define a new version with append_instructions()
class LlmRequest(BaseModel):
    """Request object for LLM calls."""
    model_config = {"arbitrary_types_allowed": True}

    instructions: List[str] = Field(default_factory=list)
    contents: List[ContentItem] = Field(default_factory=list)
    tools: List[BaseTool] = Field(default_factory=list)
    tool_choice: Optional[Union[str, dict]] = None

    def append_instructions(self, instruction: str) -> None:
        self.instructions.append(instruction)


# Instead of using "from scratch_agents import LlmClient", I define a new version with ask() added
class LlmClient:
    """Client for LLM API calls using OpenAI."""

    def __init__(self, model: str, **config):
        self.model = model
        self.config = config
        self._client: AsyncOpenAI | None = None

    @property
    def _openai(self) -> AsyncOpenAI:
        if self._client is None:
            vllm_server_fqdn = os.getenv("VLLM_SERVER_FQDN")
            if not vllm_server_fqdn:
                raise ValueError("VLLM_SERVER_FQDN environment variable is not set.")
            vllm_url = f"http://{vllm_server_fqdn}:8000/v1"
            self._client = AsyncOpenAI(base_url=vllm_url, api_key="EMPTY")
        return self._client

    async def generate(self, request: LlmRequest) -> LlmResponse:
        """Generate a response from the LLM."""
        try:
            messages = self._build_messages(request)
            tools = [t.tool_definition for t in request.tools] if request.tools else None

            response = await self._openai.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                **(
                    {'tool_choice': request.tool_choice}
                    if request.tool_choice
                    else {}
                ),
                **self.config
            )

            return self._parse_response(response)
        except Exception as e:
            print(f"\n[DEBUG] API Exception: {e}\n")
            return LlmResponse(error_message=str(e))

    async def ask(self, prompt: str, response_format: Type[BaseModel]) -> BaseModel:
        """Run a lightweight structured Agent to parse into response_format."""
        helper_agent = Agent(
            model=self,
            instructions=(
                "Analyze the input carefully and return the structured result "
                "by calling the final_answer tool."
            ),
            output_type=response_format,
            max_steps=3,
        )
        result = await helper_agent.run(prompt)
        if isinstance(result.output, response_format):
            return result.output
        raise ValueError(f"LLM did not return expected {response_format.__name__}")

    def _build_messages(self, request: LlmRequest) -> List[dict]:
        """Convert LlmRequest to API message format."""
        messages = []

        for instruction in request.instructions:
            messages.append({'role': 'system', 'content': instruction})

        for item in request.contents:
            if isinstance(item, Message):
                messages.append({'role': item.role, 'content': item.content})

            elif isinstance(item, ToolCall):
                tool_call_dict = {
                    'id': item.tool_call_id,
                    'type': 'function',
                    'function': {
                        'name': item.name,
                        'arguments': json.dumps(item.arguments)
                    }
                }
                if messages and messages[-1]['role'] == 'assistant':
                    messages[-1].setdefault('tool_calls', []).append(tool_call_dict)
                else:
                    messages.append({
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [tool_call_dict]
                    })

            elif isinstance(item, ToolResult):
                messages.append({
                    'role': 'tool',
                    'tool_call_id': item.tool_call_id,
                    'content': str(item.content[0]) if item.content else ''
                })

        return messages

    def _parse_response(self, response) -> LlmResponse:
        """Convert API response to LlmResponse."""
        choice = response.choices[0]
        content_items = []

        if choice.message.content:
            content_items.append(Message(
                role='assistant',
                content=choice.message.content
            ))

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_items.append(ToolCall(
                    tool_call_id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments)
                ))

        return LlmResponse(
            content=content_items,
            usage_metadata={
                'input_tokens': response.usage.prompt_tokens,
                'output_tokens': response.usage.completion_tokens,
            }
        )


# Listing 6.27 TaskMemory schema definition
class TaskMemory(BaseModel):
    """Structured memory for GAIA problem-solving records"""
    task_summary: str = Field(description="What the problem asked")
    approach: str = Field(description="Methods and tools used to solve it")
    final_answer: str = Field(description="The agent's submitted answer")
    is_correct: bool = Field(description="Whether the answer was correct")
    error_analysis: str | None = Field(default=None, description="Why the attempt failed, if it did")

    def to_embedding_text(self):
        """Generate text for vector search"""
        return f"Task: {self.task_summary}"


# Listing 6.28 DuplicateCheckResult schema and prompt
class DuplicateCheckResult(BaseModel):
    """Result of duplicate check"""
    decision: str = Field(description="ADD (new information) or SKIP (duplicate)")
    reason: str = Field(description="Explanation for the decision")


# Listing 6.30 TaskMemoryManager initialization
class TaskMemoryManager:
    """Memory manager for GAIA problem-solving learning"""

    def __init__(self, llm_client: LlmClient, collection_name: str = "task_memories"):
        self.llm_client = llm_client

        # Read FQDN environment variable and build the Ollama URL
        ollama_server_fqdn = os.getenv("OLLAMA_SERVER_FQDN")
        if not ollama_server_fqdn:
            raise ValueError("ERROR: OLLAMA_SERVER_FQDN environment variable is not set.")
        ollama_url = f"http://{ollama_server_fqdn}:11434/v1"

        # ChromaDB setup
        self.client = chromadb.Client()
        embedding_fn = OpenAIEmbeddingFunction(api_base=ollama_url, model_name=EMBEDDING_MODEL_NAME)  # OpenAIEmbeddingFunction() belongs to chromadb, not to the OpenAI API SDK
        self.collection = self.client.get_or_create_collection(name=collection_name, embedding_function=embedding_fn)

    # Listing 6.31 Implementing memory extraction
    async def _extract_memory(self, execution_history: str):
        """Extract structured memory from execution history"""
        prompt = TASK_MEMORY_EXTRACTION_PROMPT.format(execution_history=execution_history)

        try:
            return await self.llm_client.ask(
                prompt=prompt,
                response_format=TaskMemory
            )
        except Exception as e:
            print(f"Memory extraction failed: {e}")
            return None

    def _format_execution_history(self, events: list[Event]):
        """Convert event list to text"""
        lines = []
        for event in events:
            for item in event.content:
                if isinstance(item, Message):
                    lines.append(f"[{item.role}]: {item.content}")
                elif isinstance(item, ToolCall):
                    lines.append(f"[Tool Call]: {item.name}({item.arguments})")
                elif isinstance(item, ToolResult):
                    content_preview = str(item.content[0])[:500] if item.content else ""
                    lines.append(f"[Tool Result]: {item.name} -> {content_preview}")
        return "\n".join(lines)