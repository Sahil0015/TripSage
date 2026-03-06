import os
import sys
import asyncio
from datetime import date, timedelta

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agents.transport_agent import transport_mcp_agent
from agents.hotel_agent import hotel_booking_mcp_agent
from agents.sightseeing_agent import sightseeing_mcp_agent
from agents.location_agent import location_mcp_agent
from llm.client import get_groq_client, GENERAL_MODEL

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---------------------------------------------------------------------------
# API key validation
# ---------------------------------------------------------------------------

REQUIRED_KEYS = [
    "GROQ_API_KEY",
    "OPENROUTE_API_KEY",
    "OPENTRIPMAP_API_KEY",
    "AMADEUS_CLIENT_ID",
    "AMADEUS_CLIENT_SECRET",
]


def _check_keys() -> list[str]:
    return [k for k in REQUIRED_KEYS if not os.getenv(k)]


# ---------------------------------------------------------------------------
# Multi-agent day-by-day pipeline
# ---------------------------------------------------------------------------

places_visited: list[str] = []


async def multi_agent_collaboration(
    start_location: str,
    tourist_destination: str,
    budget: float,
    total_days: int,
    number_of_people: int,
    travel_date: date,
) -> str:
    """
    Coordinates the multi-agent collaboration for a travel itinerary.
    Runs agents day-by-day, accumulating results into a total prompt.
    """
    global places_visited
    places_visited = []

    start = start_location
    end = tourist_destination

    total_prompt = ""
    day = 0
    original_total_days = total_days
    remaining_days = total_days

    # For error tracking
    consecutive_failures = 0
    max_consecutive_failures = 3

    progress = st.progress(0, text="Planning your trip...")

    while remaining_days > 0 and consecutive_failures < max_consecutive_failures:
        day += 1
        day_results = {}
        day_success = True
        day_date = str(travel_date + timedelta(days=day - 1))

        pct = int((day / original_total_days) * 80)
        progress.progress(min(pct, 80), text=f"Day {day}/{original_total_days}: {start} → {end}...")

        print(f"\n{'='*50}")
        print(f"Processing Day {day} ({remaining_days} days remaining)")
        print(f"Route: {start} -> {end}")
        print(f"{'='*50}")

        # --- Run Transport, Sightseeing, and Hotel agents in parallel ---
        async def _fetch_transport():
            try:
                print(f"Getting transport options from {start} to {end}...")
                result = await transport_mcp_agent(
                    message=f"Transport from {start} to {end} for {number_of_people} people, prices in INR.",
                    start=start,
                    end=end,
                    people=number_of_people,
                    date=day_date,
                )
                if result and result.strip():
                    print("Transport options retrieved successfully")
                    return result
            except Exception as e:
                print(f"Transport agent failed: {e}")
            return None

        async def _fetch_sightseeing():
            try:
                print(f"Getting sightseeing options for {end}...")
                result = await sightseeing_mcp_agent(
                    message=f"Sightseeing in {end} for {number_of_people} people.",
                    place=end,
                    people=number_of_people,
                )
                if result and result.strip():
                    print("Sightseeing options retrieved successfully")
                    return result
            except Exception as e:
                print(f"Sightseeing agent failed: {e}")
            return None

        async def _fetch_hotel():
            try:
                print(f"Getting hotel options for {end}...")
                result = await hotel_booking_mcp_agent(
                    message=f"Hotels in {end} for {number_of_people} people, prices in INR.",
                    place=end,
                    people=number_of_people,
                )
                if result and result.strip():
                    print("Hotel options retrieved successfully")
                    return result
            except Exception as e:
                print(f"Hotel booking agent failed: {e}")
            return None

        transport, sightseeing, hotel = await asyncio.gather(
            _fetch_transport(), _fetch_sightseeing(), _fetch_hotel()
        )

        if transport:
            day_results['transport'] = transport
        else:
            day_results['transport'] = f"Transport information not available for {start} to {end}"
            day_success = False

        if sightseeing:
            day_results['sightseeing'] = sightseeing
        else:
            day_results['sightseeing'] = f"Sightseeing information not available for {end}"
            day_success = False

        if hotel:
            day_results['hotel'] = hotel
        else:
            day_results['hotel'] = f"Hotel information not available for {end}"
            day_success = False

        # --- Location Agent (find next destination) ---
        next_destination = None
        if remaining_days > 1:
            try:
                print(f"Finding next destination from {end}...")
                next_destination = await location_mcp_agent(
                    message=f"Next destination from {end}, {remaining_days - 1} days left.",
                    place=end,
                    days_left=remaining_days - 1,
                    tourist_destination=tourist_destination,
                    places_visited=places_visited,
                )
                places_visited.append(end)

                if next_destination and next_destination.strip():
                    next_destination = next_destination.strip().split('\n')[0].strip()
                    print(f"Next destination: {next_destination}")
                else:
                    next_destination = start_location
                    day_success = False
            except Exception as e:
                print(f"Location agent failed: {e}")
                next_destination = start_location
                day_success = False
        else:
            next_destination = start_location
            print(f"Last day — returning to {start_location}")

        # --- Accumulate day info ---
        day_info = f"""
Day {day}: {start} to {end}
Transport: {day_results.get('transport', 'Information not available')}
Hotel: {day_results.get('hotel', 'Information not available')}
Sightseeing: {day_results.get('sightseeing', 'Information not available')}
Next Destination: {next_destination if next_destination != end else 'Staying here'}
---
"""
        total_prompt += day_info

        # Failure counter
        if day_success:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            print(f"Day {day} had issues. Consecutive failures: {consecutive_failures}")

        # Update locations for next iteration
        start = end
        end = next_destination
        remaining_days -= 1

        print(f"Day {day} completed. Days remaining: {remaining_days}")

    if consecutive_failures >= max_consecutive_failures:
        total_prompt = (
            f"\nNOTICE: Trip planning encountered repeated issues after Day {day}. "
            f"Some information may be incomplete.\n" + total_prompt
        )

    progress.progress(85, text="All days planned! Generating final itinerary...")
    print(f"\nTrip planning completed! Generated itinerary for {original_total_days} days.")
    return total_prompt


# ---------------------------------------------------------------------------
# Sync wrapper for Streamlit
# ---------------------------------------------------------------------------

def run_multi_agent_collaboration(
    start_location: str,
    tourist_destination: str,
    budget: float,
    total_days: int,
    number_of_people: int,
    travel_date: date,
) -> str:
    """Wrapper to run async pipeline in a sync Streamlit context."""
    try:
        try:
            loop = asyncio.get_event_loop()
            if loop.is_closed():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        return loop.run_until_complete(
            multi_agent_collaboration(
                start_location, tourist_destination,
                budget, total_days, number_of_people, travel_date,
            )
        )
    except Exception as e:
        return f"Error in trip planning: {e}\n\nPlease check your API keys and internet connection."


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="TripSage", page_icon="✈️", layout="wide")
st.title("✈️ TripSage — AI Travel Planner")
st.write("Multi-agent collaborative travel itinerary planning powered by Groq + Agno + MCP.")

with st.sidebar:
    st.header("Trip Details")
    start_location = st.text_input("Start Location", value="Mumbai")
    tourist_destination = st.text_input("Tourist Destination", value="Tokyo")
    travel_date = st.date_input("Travel Date", value=date.today() + timedelta(days=30))
    total_days = st.number_input("Total Days", min_value=2, max_value=30, value=7)
    number_of_people = st.number_input("Number of People", min_value=1, max_value=10, value=2)
    budget = st.number_input("Budget (INR)", min_value=10000, max_value=10000000, value=200000, step=10000)
    plan_button = st.button("🚀 Generate Itinerary", type="primary", use_container_width=True)

    st.divider()
    st.caption("Powered by Groq + Agno + MCP")

# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if plan_button:
    missing = _check_keys()
    if missing:
        st.error(f"Missing API keys: {', '.join(missing)}. Set them in your .env file.")
    else:
        with st.spinner("Collecting information from all agents... This may take a few minutes..."):
            total_prompt = run_multi_agent_collaboration(
                start_location=start_location,
                tourist_destination=tourist_destination,
                budget=float(budget),
                total_days=int(total_days),
                number_of_people=int(number_of_people),
                travel_date=travel_date,
            )

        if total_prompt and "Error in trip planning" not in total_prompt:
            st.subheader("Generated Itinerary")

            with st.spinner("Generating the final polished itinerary..."):
                try:
                    client = get_groq_client()
                    final_prompt = f"""You are a travel itinerary planner. Generate a day-wise itinerary.

Trip: {start_location} → {tourist_destination} → {start_location} | {total_days} days | {number_of_people} people | Budget: ₹{budget:,.0f}

Requirements:
- Day-wise plan with transport (prices in INR), hotel (price/night), sightseeing (entry fees)
- Daily cost breakdown
- End with a budget summary table (Transport, Hotels, Sightseeing, Total)
- Do NOT comment on whether the trip is within or over budget
- Brief money-saving tips

Use markdown: ## for days, tables for budget, ₹ for prices. Be concise.

Collected data:
{total_prompt}
"""
                    response = client.chat.completions.create(
                        model=GENERAL_MODEL,
                        messages=[{"role": "user", "content": final_prompt}],
                        max_tokens=3000,
                        temperature=0.3,
                    )
                    itinerary = response.choices[0].message.content or ""
                except Exception as e:
                    itinerary = f"Error generating final itinerary: {e}\n\nRaw data:\n{total_prompt}"

            st.markdown(itinerary)
            st.success("✅ Enjoy your trip!")

            # Download button
            st.download_button(
                label="📥 Download Itinerary",
                data=itinerary,
                file_name="tripsage_itinerary.md",
                mime="text/markdown",
            )
        else:
            st.error(total_prompt or "Failed to generate itinerary. Please check your API keys and try again.")
