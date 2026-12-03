# Store and retrieve GAIA records in ChromaDB



import os
import sys
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

# Point Python to the folder one level up, named '04' so from scratch_agents import works
import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
# from scratch_agents import Field
from scratch_agents import Event
from scratch_agents import BaseModel
from scratch_agents import Message
from scratch_agents import ToolCall
from scratch_agents import LlmClient
from scratch_agents import ToolResult
from scratch_agents import ExecutionContext

from scratch_agents_03 import Agent













# Main
print("\nHola, mundo!\n")