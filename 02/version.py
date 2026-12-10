# Shows the versions of OS, Python, libraries, SDKs and other components used by the book

import openai
import chromadb
import datasets
import tiktoken
import numpy as np
import pandas as pd
import sys, platform
import importlib.metadata


# import torch

os_info = platform.freedesktop_os_release()
ubuntu_version = os_info.get("PRETTY_NAME", "Linux")

print(f"\nOS: {ubuntu_version}")
print(f"Python: {sys.version_info.major}.{sys.version_info.minor}")
print(f"NumPy library: {np.__version__}")
print(f"Pandas library: {pd.__version__}")
print(f"Tiktoken library: {tiktoken.__version__}")
print(f"Datasets library: {datasets.__version__}")
print(f"OpenAI API SDK: {openai.__version__}")
print(f"Tavily API SDK: {importlib.metadata.version('tavily-python')}")  # There is no attribute tavily.__version__ in Tavily :-(
print(f"MCP SDK: {importlib.metadata.version('mcp')}")                   # There is no attribute mcp.__version__ in MCP :-(
print(f"ChromaDB: {chromadb.__version__}\n")





# print("PyTorch version:", torch.__version__)
# print("Apple Silicon acceleration:", torch.backends.mps.is_available())
# print("CUDA enabled:", torch.cuda.is_available())
# if torch.cuda.is_available():
#    print("CUDA Compute Platform.", torch.version.cuda)
#    print(f"GPU: {torch.cuda.get_device_name(0)}")
# else:
#     print(f"CUDA not available, using CPU.") 

