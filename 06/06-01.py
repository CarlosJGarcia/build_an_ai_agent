# Point Python to the folder one level up, named '04' so from scratch_agents import LlmRequest works
import os
import sys
import json
import asyncio
import inspect
import tiktoken

# from .llm import build_messages

import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
from scratch_agents import Message
from scratch_agents import LlmClient
from scratch_agents import LlmRequest
from scratch_agents import build_messages
from scratch_agents import ExecutionContext


import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../05'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
from scratch_agents_02 import Agent




# Listing 6.1 Creating an optimizer callback with a threshold
def create_optimizer_callback(apply_optimization, threshold: int = 50000):
    """Factory function that creates a callback applying optimization strategy"""

    async def callback(context: ExecutionContext, request: LlmRequest):
        token_count = count_tokens(request)

        if token_count < threshold:
            return None

        # Support both sync and async functions
        result = apply_optimization(context, request)
        if inspect.isawaitable(result):
            await result
        return None

    return callback


# Listing 6.2 Sliding-window strategy implementation
def apply_sliding_window(context: ExecutionContext, request: LlmRequest, window_size: int = 20):
    """Sliding window that keeps only the most recent N messages"""

    contents = request.contents

    # Find user message position
    user_message_idx = None
    for i, item in enumerate(contents):
        if isinstance(item, Message) and item.role == "user":
            user_message_idx = i
            break

    if user_message_idx is None:
        return

    # Preserve up to user message
    preserved = contents[:user_message_idx + 1]

    # Keep only the most recent N from remaining items
    remaining = contents[user_message_idx + 1:]
    if len(remaining) > window_size:
        remaining = remaining[-window_size:]

    request.contents = preserved + remaining


# Listing 6.4 Token counting with tiktoken
def count_tokens(request: LlmRequest) -> int:
    """Calculate total token count of LlmRequest"""
    

    # Select encoding for model, use default on failure
    try:
        encoding = tiktoken.encoding_for_model(request.model_id or "gpt-5")
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")

    # Convert to API message format then count tokens
    messages = build_messages(request)
    total_tokens = 0

    for message in messages:
        # Per-message overhead (role, separators, etc.)
        total_tokens += 4

        # Content tokens
        if message.get("content"):
            total_tokens += len(encoding.encode(message["content"]))

        # tool_calls tokens
        if message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                func = tool_call.get("function", {})
                if func.get("name"):
                    total_tokens += len(encoding.encode(func["name"]))
                if func.get("arguments"):
                    total_tokens += len(encoding.encode(func["arguments"]))

    # Tool definition tokens
    if request.tools:
        for tool in request.tools:
            tool_def = tool.tool_definition
            total_tokens += len(encoding.encode(json.dumps(tool_def)))

    return total_tokens


MODEL_NAME = "nvidia/Qwen3.6-35B-A3B-NVFP4"

# Async main
async def main():
# Listing 6.3 Using a sliding window with an optimizer callback
    optimizer = create_optimizer_callback(apply_optimization=apply_sliding_window, threshold=30000)
    # agent = Agent(model=LlmClient(model=MODEL_NAME), before_llm_callbacks=[optimizer])

  

    print("\nTodo bien\n")

# Main -> Run the async main
if __name__ == "__main__":
    asyncio.run(main())