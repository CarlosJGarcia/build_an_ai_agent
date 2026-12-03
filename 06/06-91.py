# Store and retrieve GAIA records in ChromaDB
# Implement class TaskMemoryManager, to handle the pipeline for extracting structured memories from execution history, checking for duplicates and storing them in ChromaDB


import os
import sys
# import uuid
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Point Python to the folder one level up, named '04' so from scratch_agents import works
import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
from scratch_agents import Field
from scratch_agents import Event
from scratch_agents import BaseModel
from scratch_agents import Message
from scratch_agents import ToolCall
from scratch_agents import LlmClient
from scratch_agents import ToolResult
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



EMBEDDING_MODEL_NAME = "qwen3-embedding:4b-f16-32k"
TASK_MEMORY_EXTRACTION_PROMPT = """You are analyzing an agent's problem-solving record to extract a learning record.
Analyze the following execution history:
<execution_history>
{execution_history}
</execution_history>
""" 

# Main
print("\nHola, mundo!\n")