import os
import sys
from pathlib import Path
from textwrap import dedent

from agno.agent import Agent
from agno.models.groq import Groq
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers.maps_mcp import search_hotels
from agents import extract_text_from_response

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama-3.1-8b-instant"

async def hotel_booking_mcp_agent(message: str, place: str, people: int = 1) -> str:
    """
    Fetches hotel options for a place using MCP tools,
    then uses Groq Agent to format results.
    """
    data_parts: list[str] = []

    for level, label in [("budget", "Budget"), ("mid", "Mid-Range"), ("luxury", "Luxury")]:
        try:
            result = search_hotels(place, level)
            hotels = result.get("hotels", []) if isinstance(result, dict) and "error" not in result else []
            if hotels:
                data_parts.append(f"\n{label} Hotels:")
                for h in hotels[:2]:
                    name = h.get("name", "Unknown")
                    price = float(h.get("price_per_night_inr", 0))
                    rating = float(h.get("rating", 0))
                    amenities = h.get("amenities", [])
                    am_str = ", ".join(str(a) for a in amenities[:4]) if amenities else "Standard"
                    data_parts.append(
                        f"  - {name} | ₹{price:,.0f}/night | "
                        f"Rating: {rating:.1f}/5 | Amenities: {am_str}"
                    )
        except Exception:
            continue

    if not data_parts:
        data_parts.append("No hotel data available from APIs.")

    try:
        agent = Agent(
            model=Groq(id=MODEL, api_key=GROQ_API_KEY),
            instructions=dedent(f"""Hotel assistant for {people} people at {place}.
Use ONLY the data provided — do not invent hotels/prices.
Show each hotel: name, price/night in INR, rating, amenities.
Recommend best value. Max 8 lines, no JSON."""),
            markdown=True,
        )
        response = await agent.arun(
            f"Hotel data for {place}:\n" + "\n".join(data_parts) + f"\n\n{message}",
            stream=False,
        )
        text = extract_text_from_response(response)
        if text and text.strip():
            return text
    except Exception:
        pass

    return f"Hotels in {place}:\n" + "\n".join(data_parts)
