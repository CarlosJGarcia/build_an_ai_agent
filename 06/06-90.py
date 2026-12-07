# ChromaDB basic use: create a ChromaDB client, store text documents with metadata and runs semantic queries
# ChromaDB is a Vector Database
# And embedding model is needed. We use Qwen 3 Embedding 4B on Ollama
# The OpenAI API SDK is not used, ChromaDB calls the embedding model directly

import os
import chromadb
from rich.console import Console
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

EMBEDDING_MODEL_NAME = "qwen3-embedding:4b-f16-32k" 

# Read FQDN environment variable and build the Ollama URL
ollama_server_fqdn = os.getenv("OLLAMA_SERVER_FQDN")
if not ollama_server_fqdn:
    raise ValueError("ERROR: OLLAMA_SERVER_FQDN environment variable is not set.")
ollama_url = f"http://{ollama_server_fqdn}:11434/v1"

# Create ChromaDB client (uses in-memory SQLite db, no data is written to disk, everything is gone once the script ends)
console=Console()
console.print(f"\nCreate ChromaDB client", style="gold1")
client = chromadb.Client()

# Set up embedding function
console.print(f"Configure the embedding function of the ChromaDB client to use the embedding model in ollama ({EMBEDDING_MODEL_NAME})", style="gold1", highlight=False )
embedding_fn = OpenAIEmbeddingFunction(api_base=ollama_url, model_name=EMBEDDING_MODEL_NAME)                                           # OpenAIEmbeddingFunction() belongs to chromadb, not to the OpenAI API SDK

# Create collection
console.print(f"Create a collection specifiying the embedding function", style="gold1", highlight=False)
collection = client.get_or_create_collection(name="my_memories", embedding_function=embedding_fn)

# Store documents - just pass text, embeddings are generated automatically
console.print(f"Populate the collection: Provide text, the embedding is calculated and stored in ChromaDB", style="gold1", highlight=False)
collection.add(
    ids=["mem_001", "mem_002"],
    documents=["The cat is sleeping on the sofa", "The dog is playing in the park"],
    metadatas=[{"category": "cat"}, {"category": "dog"}]
)
collection.add(
    ids=["mem_003"],
    documents=["THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"],
    metadatas=[{"category": "fox"}]
)

# Search - just pass query text, embeddings are generated automatically
string = "Where is the cat resting?"
console.print(f"\nQuery the collection in the ChromaDB client for: {string}", style="gold1", highlight=False)
results = collection.query(query_texts=[string], n_results=1)
print("Result: ", results["documents"])  # [['The cat is sleeping on the sofa']]
print("Metadata: ", results["metadatas"])  # [[{'category': 'cat'}]]

string = "Fox hunt"
console.print(f"\nQuery the collection in the ChromaDB client for: {string}", style="gold1", highlight=False)
results = collection.query(query_texts=[string], n_results=1)
print("Result: ", results["documents"])  # [['The cat is sleeping on the sofa']]
print("Metadata: ", results["metadatas"])  # [[{'category': 'cat'}]]
print()
