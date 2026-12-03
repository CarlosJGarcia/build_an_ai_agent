# Implement class TaskMemoryManager, to handle the pipeline for extracting structured memories from execution history, checking for duplicates and storing them in ChromaDB

import os
import sys
# import asyncio
import inspect
import chromadb
from pydantic import BaseModel
from typing import List, Optional, Type, Callable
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
from scratch_agents import LlmClient
from scratch_agents import LlmRequest
from scratch_agents import ToolResult
from scratch_agents import AgentResult
from scratch_agents import LlmResponse
from scratch_agents import ExecutionContext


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
        embedding_fn = OpenAIEmbeddingFunction(api_base=ollama_url, model_name=EMBEDDING_MODEL_NAME)                                           # OpenAIEmbeddingFunction() belongs to chromadb, not to the OpenAI API SDK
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

    async def _is_duplicate(self, new_memory: TaskMemory, existing_results: dict):
            """Determine if a new memory duplicates an existing one. Returns a bool """
            if not existing_results["metadatas"] or not existing_results["metadatas"][0]:
                return False

            # Convert existing memories to text
            existing_texts = []
            for meta in existing_results["metadatas"][0]:
                existing_texts.append(
                    f"task_summary: {meta.get('task_summary')}, "
                    f"- approach: {meta.get('approach')}, "
                    f"is_correct: {meta.get('is_correct')}"
                )

            prompt = DUPLICATE_CHECK_PROMPT.format(
                existing_memories="\n".join(existing_texts),
                new_memory=f"task_summary: {new_memory.task_summary}, "
                        f"approach: {new_memory.approach}, "
                        f"is_correct: {new_memory.is_correct}"
            )

            try:
                result = await self.llm_client.ask(
                    prompt=prompt,
                    response_format=DuplicateCheckResult
                )
                return result.decision == "SKIP"
            except Exception:
                return False  # Proceed with storage if parsing fails

    async def save(self, context: ExecutionContext) -> str | None:
            """
            Extract and save memory from execution context.
            Returns: memory_id if saved, None if ignored as duplicate
            """
            # 1. Convert execution history to text
            execution_history = self._format_execution_history(context.events)

            # 2. Extract structured memory using LLM
            memory = await self._extract_memory(execution_history)
            if memory is None:
                return None

            # 3. Duplicate check - search with the same text used for storage
            existing = self.collection.query(query_texts=[memory.to_embedding_text()], n_results=3)
            if await self._is_duplicate(memory, existing):
                return None

            # 4. Store in ChromaDB
            memory_id = str(uuid.uuid4())
            metadata = memory.model_dump()
            metadata = {k: ("" if v is None else v) for k, v in metadata.items()}
            self.collection.add(ids=[memory_id], documents=[memory.to_embedding_text()], metadatas=[metadata])
            return memory_id

    async def search(self, query: str, top_k: int = 5):
        """Search for memories related to the query."""
        results = self.collection.query(query_texts=[query], n_results=top_k)
        if not results["metadatas"] or not results["metadatas"][0]:
            return []

        return [TaskMemory(**meta) for meta in results["metadatas"][0]]


# Listing 6.36 MemoryTool for explicit retrieval
class MemoryTool(BaseTool):
    """Tool for retrieving past problem-solving records"""

    def __init__(self):
        super().__init__(
            name="recall_memory",
            description=(
                "Search for past problem-solving records. "
                "Use this to check if similar problems were solved before."
            ),
        )

    async def execute(self, context: ExecutionContext, query: str) -> str:
        """Search memories and return formatted results"""
        memories = await context.memory_manager.search(query, top_k=3)

        if not memories:
            return ""

        return self._format_memories(memories)

    def _format_memories(self, memories: list[TaskMemory]) -> str:
        """Format memories for display"""
        results = []
        for i, mem in enumerate(memories, 1):
            status = "Correct" if mem.is_correct else "Incorrect"
            text = f"""[Record {i}]
- Problem: {mem.task_summary}
- Approach: {mem.approach}
- Answer: {mem.final_answer}
- Result: {status}"""
            if not mem.is_correct and mem.error_analysis:
                text += f"\n- Error analysis: {mem.error_analysis}"
            results.append(text)
        return "\n\n".join(results)

    def __init__(self):
        super().__init__(
            name="recall_memory",
            description="...",
            tool_definition=None,  # Automatic injection only
        )

    async def process_llm_request(
        self,
        context: ExecutionContext,
        request: LlmRequest,
    ) -> None:
        """Inject relevant memories before LLM call"""
        user_msgs = [c for c in request.contents if isinstance(c, Message) and c.role == "user"]
        if not user_msgs:
            return

        result = await self.execute(context, user_msgs[-1].content)
        if not result:
            return

        request.append_instructions(
            f"""The following are records from similar problems solved in the past:
<PAST_EXPERIENCES>
{result}
</PAST_EXPERIENCES>
Reference successful approaches and avoid approaches that led to failures.""")



# Instead of using "from scratch_agents_02 import Agent", I define a new version with memory_manager()
class Agent:
    """ReAct agent that reasons and acts using tools."""

    def __init__(
        self,
        model: LlmClient,
        tools: List[BaseTool] = None,
        instructions: str = '',
        max_steps: int = 10,
        name: str = 'agent',
        output_type: Optional[Type[BaseModel]] = None,
        before_tool_callbacks: List[Callable] = None,
        after_tool_callbacks: List[Callable] = None,
        memory_manager: TaskMemoryManager | None = None,  # Added
    ):
        self.model = model
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.output_type = output_type
        self.output_tool_name = None
        self.tools = self._setup_tools(tools or [])
        self.before_tool_callbacks = before_tool_callbacks or []
        self.after_tool_callbacks = after_tool_callbacks or []

    def _setup_tools(self, tools: List[BaseTool]):
        """Prepare tools and optionally create a dynamic final_answer tool."""
        if self.output_type is not None:

            # 1. Map the parameters EXACTLY to the Pydantic schema (no nesting)
            raw_schema = self.output_type.model_json_schema()
            raw_schema.pop("title", None)  # vLLM often crashes if it sees 'title'
            raw_schema.pop("description", None)

            schema_def = {
                'type': 'function',
                'function': {
                    'name': 'final_answer',
                    'description': 'Return the final structured answer matching the required schema.',
                    'parameters': raw_schema
                }
            }

            # 2. Use **kwargs so the function accepts the flat dictionary fields
            @tool(
                name='final_answer',
                description='Return the final structured answer matching the required schema.',
                tool_definition=schema_def
            )
            def final_answer(**kwargs):
                # 3. Pass the fields directly into the Pydantic model
                return self.output_type(**kwargs)

            tools = list(tools)
            tools.append(final_answer)
            self.output_tool_name = 'final_answer'

        return tools

    async def run(self, user_input: str, context: ExecutionContext = None) -> AgentResult:
        """Entry point for agent execution."""
        if context is None:
            context = ExecutionContext()

        user_event = Event(
            execution_id=context.execution_id,
            author='user',
            content=[Message(role='user', content=user_input)]
        )
        context.add_event(user_event)

        while not context.final_result and context.current_step < self.max_steps:
            await self.step(context)
            last_event = context.events[-1]
            if self._is_final_response(last_event):
                context.final_result = self._extract_final_result(last_event)

        return AgentResult(output=context.final_result, context=context)

    def _is_final_response(self, event: Event) -> bool:
        """Check if this event contains a final response."""
        if self.output_tool_name:
            for item in event.content:
                if (isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == 'success'):
                    return True
            return False

        has_tool_calls = any(isinstance(c, ToolCall) for c in event.content)
        has_tool_results = any(isinstance(c, ToolResult) for c in event.content)
        return not has_tool_calls and not has_tool_results

    def _extract_final_result(self, event: Event) -> str | BaseModel:
        if self.output_tool_name:
            for item in event.content:
                if (isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == 'success'
                    and item.content):
                    return item.content[0]

        for item in event.content:
            if isinstance(item, Message) and item.role == 'assistant':
                return item.content
        return None

    async def step(self, context: ExecutionContext):
        """Perform one complete think-act cycle."""
        llm_request = await self._prepare_llm_request(context)
        llm_response = await self.think(llm_request)

        response_event = Event(
            execution_id=context.execution_id,
            author=self.name,
            content=llm_response.content,
        )
        context.add_event(response_event)

        tool_calls = [c for c in llm_response.content if isinstance(c, ToolCall)]
        if tool_calls:
            tool_results = await self.act(context, tool_calls)
            tool_event = Event(
                execution_id=context.execution_id,
                author=self.name,
                content=tool_results,
            )
            context.add_event(tool_event)

        context.increment_step()

    async def _prepare_llm_request(self, context: ExecutionContext) -> LlmRequest:
        """Flatten events into content items and package for the LLM."""
        flat_contents = []
        for event in context.events:
            flat_contents.extend(event.content)

         # Filter tools that should be exposed to the LLM
        llm_tools = [t for t in self.tools if t.tool_definition is not None]
        request = LlmRequest(instructions=[self.instructions] if self.instructions else [], contents=flat_contents, tools=llm_tools, tool_choice="auto" if llm_tools else None)

        # Let tools modify the request
        for tool in self.tools:
            await tool.process_llm_request(context, request)

        return request

    async def think(self, llm_request: LlmRequest) -> LlmResponse:
        """Call the LLM to analyze the situation and decide the next action."""
        return await self.model.generate(llm_request)

    async def act(
        self,
        context: ExecutionContext,
        tool_calls: List[ToolCall]
    ) -> List[ToolResult]:
        """Execute the tools that the LLM requested, running before/after callbacks."""
        tools_dict = {tool.name: tool for tool in self.tools}
        results = []

        for tool_call in tool_calls:
            if tool_call.name not in tools_dict:
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status='error',
                    content=[f"Tool '{tool_call.name}' not found"],
                ))
                continue

            tool = tools_dict[tool_call.name]
            tool_response = None
            status = 'success'

            # Stage 1: Execute before_tool_callbacks
            for callback in self.before_tool_callbacks:
                result = callback(context, tool_call)
                if inspect.isawaitable(result):
                    result = await result
                if result is not None:
                    tool_response = result
                    break

            # Stage 2: Execute actual tool only if callback didn't provide a result
            if tool_response is None:
                try:
                    tool_response = await tool(context, **tool_call.arguments)
                except Exception as e:
                    tool_response = str(e)
                    status = 'error'

            tool_result = ToolResult(
                tool_call_id=tool_call.tool_call_id,
                name=tool_call.name,
                status=status,
                content=[tool_response],
            )

            # Stage 3: Execute after_tool_callbacks
            for callback in self.after_tool_callbacks:
                result = callback(context, tool_result)
                if inspect.isawaitable(result):
                    result = await result
                if result is not None:
                    tool_result = result
                    break

            results.append(tool_result)

        return results


EMBEDDING_MODEL_NAME = "qwen3-embedding:4b-f16-32k"
TASK_MEMORY_EXTRACTION_PROMPT = """You are analyzing an agent's problem-solving record to extract a learning record.
Analyze the following execution history:
<execution_history>
{execution_history}
</execution_history>
"""
DUPLICATE_CHECK_PROMPT = """Compare the new memory against existing memories to determine if it's a duplicate.
Existing memories:
{existing_memories}
New memory:
{new_memory}
Respond with one of:
- ADD: This is new information that should be stored
- SKIP: Similar information already exists, no need to store
Judgment criteria:
- Same problem with different approach or different result counts as new information
- Same problem with same approach and same result is a duplicate
""" 