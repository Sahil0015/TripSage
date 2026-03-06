import os
import sys
from pathlib import Path
from textwrap import dedent

from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.duckduckgo import DuckDuckGoTools
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers.amadeus_mcp import get_iata_code, search_flights
from mcp_servers.maps_mcp import get_directions
from agents import extract_text_from_response

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama-3.1-8b-instant"


async def transport_mcp_agent(
    message: str, start: str, end: str, people: int = 1, date: str = ""
) -> str:
    """
    Fetches transport options (flights + ground) using MCP tools.
    Falls back to DuckDuckGo search, then LLM knowledge if APIs fail.
    """
    data_parts: list[str] = []

    # --- Flights via Amadeus ---
    try:
        o_iata = get_iata_code(start)
        d_iata = get_iata_code(end)
        if o_iata.get("iata_code") and d_iata.get("iata_code"):
            flights = search_flights(
                o_iata["iata_code"], d_iata["iata_code"], date, people
            )
            if flights.get("flights"):
                data_parts.append("FLIGHT OPTIONS:")
                for f in flights["flights"]:
                    price = float(f.get("price_inr", 0))
                    cpp = price / max(people, 1)
                    data_parts.append(
                        f"  {f.get('airline', '')} {f.get('flight_number', '')} | "
                        f"Duration: {f.get('duration', 'N/A')} | "
                        f"₹{price:,.0f} total (₹{cpp:,.0f}/person)"
                    )
    except Exception:
        pass

    # --- Ground via OpenRouteService ---
    for mode_label, mode_param in [("Driving (Car)", "driving"), ("Public Transit", "transit")]:
        try:
            result = get_directions(start, end, mode_param)
            if isinstance(result, dict) and "error" not in result:
                dist = result.get("distance_km", 0)
                dur = result.get("duration_str", "N/A")
                cost = float(result.get("cost_estimate_inr", 0))
                cpp = cost / max(people, 1)
                data_parts.append(
                    f"{mode_label}: {dist} km | {dur} | "
                    f"₹{cost:,.0f} total (₹{cpp:,.0f}/person)"
                )
        except Exception:
            continue

    # --- Fallback: DuckDuckGo search if no API data ---
    if not data_parts:
        try:
            print(f"  No API data — searching DuckDuckGo for {start} to {end} transport...")
            agent = Agent(
                model=Groq(id=MODEL, api_key=GROQ_API_KEY),
                tools=[DuckDuckGoTools(fixed_max_results=1)],
                instructions=dedent(f"""Travel transport expert. Find transport from {start} to {end} for {people} people.
Search real prices for flights/trains/buses. Show mode, duration, cost in INR (per person + total).
Recommend best value. Max 6 lines, no JSON."""),
                markdown=True,
            )
            response = await agent.arun(
                f"Find affordable transport from {start} to {end} for {people} people with prices in INR",
                stream=False,
            )
            text = extract_text_from_response(response)
            if text and text.strip():
                return text
        except Exception as e:
            print(f"  DuckDuckGo search failed: {e}")

    # --- Fallback: LLM knowledge if DuckDuckGo also fails ---
    if not data_parts:
        try:
            print(f"  Using LLM knowledge for {start} to {end} transport...")
            agent = Agent(
                model=Groq(id=MODEL, api_key=GROQ_API_KEY),
                instructions=dedent(f"""Travel transport expert. Provide realistic transport from {start} to {end} for {people} people.
Include flights/trains/buses with prices in INR (per person + total).
Recommend best value. Max 6 lines, no JSON."""),
                markdown=True,
            )
            response = await agent.arun(message, stream=False)
            text = extract_text_from_response(response)
            if text and text.strip():
                return text
        except Exception:
            pass
        return f"Transport from {start} to {end}: Data unavailable"

    # --- Format API data with LLM ---
    try:
        agent = Agent(
            model=Groq(id=MODEL, api_key=GROQ_API_KEY),
            instructions=dedent(f"""Present transport options from {start} to {end} for {people} people.
Use ONLY the data provided — do not invent prices. Show mode, duration, cost in INR (per person + total).
Recommend best value. Max 6 lines, no JSON."""),
            markdown=True,
        )
        response = await agent.arun(
            f"Here is the transport data:\n" + "\n".join(data_parts) + f"\n\n{message}",
            stream=False,
        )
        text = extract_text_from_response(response)
        if text and text.strip():
            return text
    except Exception:
        pass

    return f"Transport from {start} to {end}:\n" + "\n".join(data_parts)
