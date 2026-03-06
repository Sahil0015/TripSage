import os
import sys
from pathlib import Path
from textwrap import dedent

from agno.agent import Agent
from agno.models.groq import Groq
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers.maps_mcp import search_attractions
from agents import extract_text_from_response

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama-3.1-8b-instant"


async def sightseeing_mcp_agent(message: str, place: str, people: int = 1) -> str:
    """
    Fetches sightseeing options for a place using MCP tools,
    then uses Groq Agent to format results.
    """
    data_parts: list[str] = []

    try:
        result = search_attractions(place, indoor_only=False, limit=5)
        attractions = result.get("attractions", []) if isinstance(result, dict) and "error" not in result else []
        if attractions:
            for a in attractions:
                name = a.get("name", "Unknown")
                cat = a.get("category", "attraction")
                fee = float(a.get("entry_fee_inr", 0))
                dur = float(a.get("visit_duration_hrs", 1))
                desc = str(a.get("description", ""))[:150]
                data_parts.append(
                    f"- {name} ({cat}) | Entry: ₹{fee:,.0f} | "
                    f"Duration: {dur:.1f} hrs | {desc}"
                )
    except Exception:
        pass

    if not data_parts:
        data_parts.append("No sightseeing data available from APIs.")

    try:
        agent = Agent(
            model=Groq(id=MODEL, api_key=GROQ_API_KEY),
            instructions=dedent(f"""Tour guide for {place}. Present top attractions for {people} people.
Use ONLY the data provided — do not invent names/prices.
Show each: name, entry fee, duration. Suggest visit order.
Max 8 lines, no JSON."""),
            markdown=True,
        )
        response = await agent.arun(
            f"Attractions in {place}:\n" + "\n".join(data_parts) + f"\n\n{message}",
            stream=False,
        )
        text = extract_text_from_response(response)
        if text and text.strip():
            return text
    except Exception:
        pass

    return f"Sightseeing in {place}:\n" + "\n".join(data_parts)
