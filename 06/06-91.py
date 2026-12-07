# Store and retrieve GAIA records in ChromaDB
import os
import sys
import asyncio
from rich.console import Console

# Point Python to the folder one level up, named '04' so from scratch_agents import works
import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
from scratch_agents import tool

from scratch_agents_03 import Agent, TaskMemoryManager, MemoryTool, LlmClient, ExecutionContext


# Add two tiny lookup/math tools, so I can call the agent and watch it reason
@tool
def get_warehouse_zone(city: str) -> str:
    """Look up the shipping zone ('Zone A', 'Zone B', or 'Zone C') for a city."""
    zones = {
        "basel": "Zone A",
        "zurich": "Zone A",
        "milan": "Zone B",
        "madrid": "Zone C",
    }
    return zones.get(city.lower().strip(), "Unknown Zone")


@tool
def calculate_shipping(zone: str, weight_kg: float) -> str:
    """Calculate shipping cost in CHF for a given zone and weight in kg."""
    rates = {"Zone A": 8.0, "Zone B": 15.0, "Zone C": 25.0}
    if zone not in rates:
        return f"Invalid zone '{zone}'. Look up the city's zone first."
    return f"{rates[zone] + (weight_kg * 2.5):.2f} CHF"


# Add a helper to see what happens in the ReAct loop, line by line
# Agent.run() stores every thought, tool call, and tool result inside result.context.events
def print_trace(context: ExecutionContext):
    """Print each step recorded in ExecutionContext."""
    for event in context.events:
        for item in event.content:
            if item.type == "message":
                print(f"  [{event.author}]: {item.content.strip()}")    # strip() added to remove the spaces in front
            elif item.type == "tool_call":
                print(f"  [Tool Call]: {item.name}({item.arguments})")
            elif item.type == "tool_result":
                print(f"  [Tool Result]: {item.name} -> {item.content[0]}")


MODEL_NAME = "nvidia/Qwen3.6-35B-A3B-NVFP4"

# Async main
async def main():
    console = Console()
    console.print ("\nAgent with memory", style="gold1") 

    llm = LlmClient(model=MODEL_NAME, temperature=0.0)
    memory_manager = TaskMemoryManager(llm_client=llm, collection_name="demo_memories")

    agent = Agent(
        model=llm,
        tools=[get_warehouse_zone, calculate_shipping, MemoryTool()],
        instructions=(
            "You are a helpful logistics assistant. Always look up a city's "
            "warehouse zone before calculating shipping."
        ),
        memory_manager=memory_manager,
        max_steps=6,
    )

    # --- RUN 1: Solve from scratch & save to ChromaDB ---
    console.print("\nRun #1 with empty memory", style="gold1", highlight=False)
    result_1 = await agent.run("How much does it cost to ship 4 kg to Milan?")
    print_trace(result_1.context)
    console.print(f"Answer: {result_1.output.strip()}\n", style="gold1", highlight=False)

    memory_id = await memory_manager.save(result_1.context)
    console.print(f"Save context data to ChromaDB. ID: {memory_id}", style="gold1", highlight=False)
    print(f"Context data:{result_1.context}\n")

    # Verify what ChromaDB stored
    string = "ship package"
    console.print(f"Verify what ChromaDB stored. Query ChromaDB for: {string}", style="gold1", highlight=False)
    saved = await memory_manager.search(string, top_k=1)
    if saved:
        print(f"ChromaDB summary : {saved[0].task_summary}")
        print(f"ChromaDB approach: {saved[0].approach}")

    # --- RUN 2: Solve a similar task using ChromaDB recall ---
    console.print("\nRun #2 with ChromaDB memory", style="gold1", highlight=False)
    result_2 = await agent.run("What is the shipping cost for 10 kg to Madrid?")
    print_trace(result_2.context)
    console.print(f"Answer: {result_2.output.strip()}\n", style="gold1", highlight=False)


# Main -> Run the async main
if __name__ == "__main__":
    asyncio.run(main())

