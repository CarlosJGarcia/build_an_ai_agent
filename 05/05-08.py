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



"""
MODEL_NAME = "qwen3-embedding:4b-f16-32k"
QUERY = "Quantum computing" 


# Main
console = Console()

# Step 1: Raw web search. The response will have a large number of tokens (+70.000) and is noisy as it includes HTML and encoded images.
tavily = TavilyClient()
response = tavily.search(QUERY, max_results=10, include_raw_content=True)

search_results = []
for result in response['results']:
    if result.get('raw_content'):
        search_results.append({'title': result['title'],'content': result['raw_content'], 'url': result['url']})

console.print("\nStep 1: Raw web search (Tavily)", style="gold1", highlight=False)
print(f"Query: '{QUERY}'\n")
print(f"Search_results: {search_results}\n")


# Step 2: Check token count
enc = tiktoken.encoding_for_model("gpt-5")
full_text = "\n\n".join([f"Title: {r['title']}\n{r['content']}" for r in search_results])
total_tokens = len(enc.encode(full_text))

console.print("Step 2: Token count (tiktoken)", style="gold1", highlight=False)
print(f"Total characters: {len(full_text):,}")
print(f"Total tokens: {total_tokens:,}\n")


# Step 3: Perform chunking and embedding
all_chunks = []
for result in search_results:
    text = f"Title: {result['title']}\n{result['content']}"
    chunks = fixed_length_chunking(text, chunk_size=500, overlap=50)
    for chunk in chunks:
        all_chunks.append({
            'text': chunk,
            'title': result['title'],
            'url': result['url']
        })

console.print(f"Step 3: Chunking and embedding ({MODEL_NAME})", style="gold1", highlight=False)
print(f"Total chunks: {len(all_chunks)}\n")

chunk_texts = [c['text'] for c in all_chunks]
chunk_embeddings = get_embeddings(chunk_texts, MODEL_NAME)


# Step 4: Execute vector search
results = vector_search(QUERY, MODEL_NAME, chunk_texts, chunk_embeddings, top_k=3)

console.print(F"Step 4: Vector search ({MODEL_NAME})", style="gold1", highlight=False)
print(f"Query: '{QUERY}'\n")
#print("=" * 60)
print("Search results:")
for i, r in enumerate(results, 1):
    print(f"[{i}] Similarity: {r['similarity']:.3f}")
    print(f"{r['chunk'][:300]}...\n")


# Step 5: Measure token savings
top_chunks = [r['chunk'] for r in results]
selected_text = "\n\n".join(top_chunks)
selected_tokens = len(enc.encode(selected_text))

console.print("Step 5: Measure savings", style="gold1", highlight=False)
print(f"Total tokens: {total_tokens}")
print(f"Selected tokens: {selected_tokens}")
print(f"Savings rate: {(1 - selected_tokens/total_tokens)*100:.1f}%\n")
"""