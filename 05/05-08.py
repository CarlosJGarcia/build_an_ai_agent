# This code ilustrates why vector databases are necessary
# Shows that:
# - Dumping 70K raw tokens into an LLM prompt is expensive (in number of tokens) and noisy
# - Vector search filters it down to the ~3 most relevant chunks)


import os
import sys
import asyncio
# import tiktoken
import numpy as np
from openai import OpenAI
#from tavily import TavilyClient
from rich.console import Console

#from p05_06 import search_web

# Point Python to the folder one level up, named '04' so from p03_05 import format_tool_definition works
import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)

from scratch_agents import tool
from scratch_agents import ToolCall
from scratch_agents import LlmClient
from scratch_agents import ToolResult
from scratch_agents import ExecutionContext

from scratch_agents_02 import search_web, approval_callback, delete_file, list_files, read_file, Agent


# Listing 5.29 Implementing search compressor callback
def search_compressor(context: ExecutionContext, tool_result: ToolResult):
    """Callback that compresses web search results."""
    # Pass through unchanged if not a search tool
    if tool_result.name != "search_web":
        return None

    original_content = tool_result.content[0]

    # No compression needed if result is short enough
    if len(original_content) < 2000:
        return None

    # Extract search query matching the tool_call_id
    query = _extract_search_query(context, tool_result.tool_call_id)
    if not query:
        return None

    # Use functions implemented in section 5.3
    chunks = fixed_length_chunking(original_content, chunk_size=500, overlap=50)
    embeddings = get_embeddings(chunks, EMBEDDING_MODEL_NAME)
    results = vector_search(query, EMBEDDING_MODEL_NAME, chunks, embeddings, top_k=3)

    # Create compressed result
    compressed = "\n\n".join([r['chunk'] for r in results])

    return ToolResult(
        tool_call_id=tool_result.tool_call_id,
        name=tool_result.name,
        status="success",
        content=[compressed]
    )


# Listing 5.30 Extracting the search query from the context (helper function)
def _extract_search_query(context: ExecutionContext, tool_call_id: str) -> str:
    """Extracts the search query for a specific tool_call_id from context."""
    for event in context.events:
        for item in event.content:
            if (isinstance(item, ToolCall) 
                and item.name == "search_web" 
                and item.tool_call_id == tool_call_id):
                return item.arguments.get("query", "")
    return ""


# fixed_length_chunking() Splits text into 'chunks'
# From 05-03
def fixed_length_chunking(text, chunk_size=500, overlap=50):
    """Split text into fixed-length chunks with overlap"""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size to avoid infinite loop")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end < len(text) else end  #1

    return chunks


# get_embeddings() Converts texts into embedding vectors using an embedding model
def get_embeddings(texts, model_name):
    """Convert text to embedding vectors."""
    
    

    # Read FQDN environment variable and build the Ollama URL for the model
    ollama_server_fqdn = os.getenv("OLLAMA_SERVER_FQDN")
    if not ollama_server_fqdn:
        raise ValueError("ERROR: OLLAMA_SERVER_FQDN environment variable is not set.")
    ollama_url = f"http://{ollama_server_fqdn}:11434/v1"

    client = OpenAI(base_url=ollama_url, api_key="ollama")
    
    if isinstance(texts, str):
        texts = [texts]                                                  # Wraps a single string in list for uniform processing

    response = client.embeddings.create(input=texts, model=model_name)   # Calls the OpenAI embedding API
    return np.array([item.embedding for item in response.data])          # Extracts embedding vectors as a numpy array


# Calculate cosine similarity matrix between 2D arrays a and b (L2-normalized vectors) using NumPy instead of Scikit-Learn
# From 05-04
def cosine_similarity(a, b):
    """Compute cosine similarity matrix between 2D arrays a and b (assumes L2-normalized vectors)."""
    return a @ b.T


# vector_search() Using embedding and cosine similarity sorts texts for similarity to another one
def vector_search(query, model_name, chunks, chunk_embeddings, top_k=3):
    """Find the most similar chunks to the query."""
    query_embedding = get_embeddings(query, model_name)
    similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]
    top_indices = similarities.argsort()[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            'chunk': chunks[idx],
            'similarity': similarities[idx]
        })
    return results


MODEL_NAME = "nvidia/Qwen3.6-35B-A3B-NVFP4"
EMBEDDING_MODEL_NAME = "qwen3-embedding:4b-f16-32k" 


# Async main
async def main():
    console = Console()
    console.print ("\nAgent with multiple approval callbacks", style="gold1", highlight=False) 

    
    # Listing 5.31 Creating an agent with multiple approval callback
    agent = Agent(
    model=LlmClient(model=MODEL_NAME),
    tools=[search_web, list_files, read_file, delete_file],
    instructions="You are a helpful assistant that can search the web and "
                 "explore files to answer questions.",
    max_steps=20,
    before_tool_callbacks=[approval_callback],
    after_tool_callbacks=[search_compressor],
    )

    
    # 1. Run the agent with a prompt that forces a web search
    result = await agent.run("Use search_web to find detailed information about quantum computing.")

    # 2. Print all events in result.context.events to verify the compressed ToolResult
    console.print("\n--- Execution Context Events ---", style="cyan", highlight=False)
    for i, event in enumerate(result.context.events, 1):
        print(f"\n[Event {i}] Author: {event.author}")
        for item in event.content:
            if isinstance(item, ToolResult):
                text = item.content[0]
                print(f"  ToolResult ({item.name}) | Status: {item.status} | Length: {len(text)} chars")
                print(f"  Content:\n{text}\n")
            else:
                print(f"  {item}")

    console.print("\n--- Final Answer ---", style="gold1", highlight=False)
    print(result.output)

# Main -> Run the async main
if __name__ == "__main__":
    asyncio.run(main())
