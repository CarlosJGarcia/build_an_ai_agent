# ChromaDB basic use

import os
import chromadb
from rich.console import Console
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

EMBEDDING_MODEL_NAME = "qwen3-embedding:4b-f16-32k" 

# Read FQDN environment variable and build the Ollama URL for the model
ollama_server_fqdn = os.getenv("OLLAMA_SERVER_FQDN")
if not ollama_server_fqdn:
    raise ValueError("ERROR: OLLAMA_SERVER_FQDN environment variable is not set.")
ollama_url = f"http://{ollama_server_fqdn}:11434/v1"

# Create ChromaDB client (in-memory SQLite database, no data is written to disk, everything is gone once the script ends)
console=Console()
console.print(f"\nCreate ChromaDB client", style="gold1", highlight=False)
client = chromadb.Client()

# Set up embedding function
console.print(f"Set up embedding function using the embedding model ({EMBEDDING_MODEL_NAME})", style="gold1", highlight=False)
embedding_fn = OpenAIEmbeddingFunction(api_base=ollama_url, model_name=EMBEDDING_MODEL_NAME,)

# Create collection
console.print(f"Create collection specifiying the embedding function", style="gold1", highlight=False)
collection = client.get_or_create_collection(name="my_memories", embedding_function=embedding_fn)

# Store documents - just pass text, embeddings are generated automatically
console.print(f"Populate the collection: Provide text, the embedding is calculated and stored in ChromaDB", style="gold1", highlight=False)
collection.add(
    ids=["mem_001", "mem_002"],
    documents=["The cat is sleeping on the sofa", "The dog is playing in the park"],
    metadatas=[{"category": "cat"}, {"category": "dog"}]
)


# Search - just pass query text, embeddings are generated automatically
console.print(f"Search !", style="gold1", highlight=False)
results = collection.query(query_texts=["Where is the cat resting"], n_results=1)

print(results["documents"])  # [['The cat is sleeping on the sofa']]
print(results["metadatas"])  # [[{'category': 'cat'}]]
