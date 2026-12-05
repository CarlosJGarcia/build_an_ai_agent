# Store and retrieve GAIA records in ChromaDB
import os
import sys
import asyncio

# Point Python to the folder one level up, named '04' so from scratch_agents import works
import_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../04'))
if import_dir not in sys.path:
    sys.path.insert(0, import_dir)
from scratch_agents import tool, LlmClient, ExecutionContext

from scratch_agents_03 import Agent, TaskMemoryManager, MemoryTool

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

# Main
print("\nHola, mundo!\n")

