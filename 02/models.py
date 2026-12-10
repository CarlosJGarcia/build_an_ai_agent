# Shows the models used by the book

import os
import numpy as np
from openai import OpenAI
from rich.console import Console

MODEL_NAME = "nvidia/Qwen3.6-35B-A3B-NVFP4"
EMBEDDING_MODEL_NAME = "Qwen3-embedding:4B-F16-32K" 

# Read FQDN environment variable and build the vLLM URL for the model
vllm_server_fqdn = os.getenv("VLLM_SERVER_FQDN")
if not vllm_server_fqdn:
    raise ValueError("ERROR: VLLM_SERVER_FQDN environment variable is not set.")
vllm_url = f"http://{vllm_server_fqdn}:8000/v1"

# Read FQDN environment variable and build the Ollama URL for the model
ollama_server_fqdn = os.getenv("OLLAMA_SERVER_FQDN")
if not ollama_server_fqdn:
    raise ValueError("ERROR: OLLAMA_SERVER_FQDN environment variable is not set.")
ollama_url = f"http://{ollama_server_fqdn}:11434/v1"

console = Console()
client = OpenAI(base_url=vllm_url, api_key="EMPTY") 
embedding_client = OpenAI(base_url=ollama_url, api_key="ollama")
    
# List of dictionaries. Should be named 'messages' for alignment with the examples in OpenAI's SDK specification 
prompts = [
        {"role": "system", "content": "You are a helpful assistant. Output plain text only. Do not use emojis, emoticons or markdown."},
        {"role": "user", "content": "What is the capital of Finland?"}
    ]
text = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"

# Header
console.print(f"\n{MODEL_NAME}", style="gold1", highlight=False)
question = prompts[1]["content"]
print(f"Question: {question}")

# Inference request
response = client.chat.completions.create(model=MODEL_NAME, messages=prompts)
clean_response = response.choices[0].message.content.strip()  # Remove trailing \n in the LLM response
print(f"Answer: {clean_response}\n")

# Header
console.print(f"{EMBEDDING_MODEL_NAME}", style="gold1", highlight=False)
print(f"Text: {text}")

# Embedding request
response = embedding_client.embeddings.create(model=EMBEDDING_MODEL_NAME, input=text)
embedding = np.array(response.data[0].embedding)
short_embedding = " ".join(f"{val:.8f}," for val in embedding[:3])
print(f"Embedding: [{short_embedding} ...]\n")