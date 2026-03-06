import os
import sys
from pathlib import Path
from textwrap import dedent

from agno.agent import Agent
from agno.models.groq import Groq
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers.maps_mcp import get_city_info
from agents import extract_text_from_response

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "llama-3.1-8b-instant"


async def location_mcp_agent(
    message: str,
    place: str,
    days_left: int,
    tourist_destination: str,
    places_visited: list,
) -> str:
    """
    Recommends the next destination using Groq Agent reasoning.
    Uses get_city_info for context about current location.
    """
    context = ""
    try:
        info = get_city_info(place)
        if isinstance(info, dict) and "error" not in info:
            context = f"Currently in {info.get('city', place)}, {info.get('country', '')}. "
    except Exception:
        pass

    try:
        agent = Agent(
            model=Groq(id=MODEL, api_key=GROQ_API_KEY),
            instructions=dedent(f"""Recommend the next tourist destination from {place}, near {tourist_destination}.
{days_left} days left. Do NOT repeat: {places_visited}.
Return ONLY the city name — nothing else."""),
            markdown=False,
        )
        response = await agent.arun(f"{context}{message}", stream=False)
        text = extract_text_from_response(response)
        if text and text.strip():
            return text.strip().split("\n")[0].strip().strip('"').strip("'")
    except Exception:
        pass

    return place
