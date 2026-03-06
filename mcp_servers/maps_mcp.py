import os
import time
from typing import Any

import requests
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("maps-server")

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_HEADERS = {"User-Agent": "TripSage/1.0 (travel-planner-app)"}

ORS_BASE_URL = "https://api.openrouteservice.org/v2/directions"
OTM_BASE_URL = "https://api.opentripmap.com/0.1/en/places"

_MAX_RETRIES = 3
_BACKOFF_BASE = 2


def _get_with_retry(url: str, params: dict[str, Any], headers: dict[str, str] | None = None) -> requests.Response:
    for attempt in range(_MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=10)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 429:
                time.sleep(_BACKOFF_BASE ** attempt * 60)
                continue
            if resp.status_code >= 500:
                time.sleep(_BACKOFF_BASE ** attempt)
                continue
            return resp
        except requests.RequestException:
            if attempt < _MAX_RETRIES - 1:
                time.sleep(_BACKOFF_BASE ** attempt)
            else:
                raise
    return resp  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Internal helper — used by other tools to resolve coordinates
# ---------------------------------------------------------------------------

def _resolve_city(city: str) -> dict[str, Any]:
    """Internal geocoding call via Nominatim. Returns full city info dict."""
    CURRENCY_MAP: dict[str, str] = {
        "JP": "JPY", "GB": "GBP", "US": "USD", "IN": "INR",
        "AE": "AED", "SG": "SGD", "TH": "THB", "AU": "AUD",
        "FR": "EUR", "DE": "EUR", "NL": "EUR", "IT": "EUR",
        "ES": "EUR", "QA": "QAR", "MY": "MYR", "CA": "CAD",
    }
    SYMBOL_MAP: dict[str, str] = {
        "JPY": "¥", "EUR": "€", "GBP": "£", "USD": "$",
        "INR": "₹", "AED": "د.إ", "SGD": "S$", "THB": "฿",
        "AUD": "A$", "QAR": "﷼", "MYR": "RM", "CAD": "CA$",
    }

    resp = _get_with_retry(
        NOMINATIM_URL,
        params={"q": city, "format": "json", "addressdetails": 1, "limit": 1},
        headers=NOMINATIM_HEADERS,
    )
    time.sleep(1)  # Nominatim rate-limit compliance

    if resp.status_code != 200:
        return {"error": "City not found", "city": city}

    data = resp.json()
    if not data:
        return {"error": "City not found", "city": city}

    result = data[0]
    address = result.get("address", {})

    country_code = str(address.get("country_code", "")).upper()
    currency = CURRENCY_MAP.get(country_code, "USD")
    currency_symbol = SYMBOL_MAP.get(currency, currency)

    timezone = (
        address.get("timezone")
        or address.get("city_district")
        or ""
    )

    return {
        "city": address.get("city") or address.get("town") or address.get("village") or city,
        "country": address.get("country", ""),
        "country_code": country_code,
        "currency": currency,
        "currency_symbol": currency_symbol,
        "lat": float(result.get("lat", 0)),
        "lng": float(result.get("lon", 0)),
        "timezone": timezone,
    }


# ---------------------------------------------------------------------------
# TOOL 1: get_city_info
# ---------------------------------------------------------------------------

@mcp.tool()
def get_city_info(city: str) -> dict[str, Any]:
    """
    Geocode a city using Nominatim (OpenStreetMap) and return structured city
    info including country, currency, coordinates, and timezone.

    Args:
        city: City name to look up (e.g. "Tokyo", "Paris", "Mumbai")

    Returns:
        dict with city, country, country_code, currency, currency_symbol,
        lat, lng, timezone — or {"error": ..., "city": ...} on failure.
    """
    return _resolve_city(city)


# ---------------------------------------------------------------------------
# TOOL 2: get_directions
# ---------------------------------------------------------------------------

@mcp.tool()
def get_directions(origin_city: str, destination_city: str, mode: str = "driving") -> dict[str, Any]:
    """
    Get directions and distance between two cities using OpenRouteService.
    Geocodes both cities via Nominatim first, then queries ORS with coordinates.

    Args:
        origin_city:      Departure city name
        destination_city: Arrival city name
        mode:             "driving" | "transit" | "cycling"
                          (transit maps to foot-walking in ORS)

    Returns:
        dict with origin, destination, mode, distance_km, duration_str,
        cost_estimate_inr — or {"error": ...} on failure.
    """
    api_key = os.getenv("OPENROUTE_API_KEY", "")

    profile_map = {
        "driving": "driving-car",
        "transit": "foot-walking",
        "cycling": "cycling-regular",
    }
    profile = profile_map.get(mode, "driving-car")

    origin_info = _resolve_city(origin_city)
    if "error" in origin_info:
        return {"error": "Directions unavailable", "origin": origin_city, "destination": destination_city}

    dest_info = _resolve_city(destination_city)
    if "error" in dest_info:
        return {"error": "Directions unavailable", "origin": origin_city, "destination": destination_city}

    coords = [
        [origin_info["lng"], origin_info["lat"]],
        [dest_info["lng"], dest_info["lat"]],
    ]

    try:
        resp = _get_with_retry(
            f"{ORS_BASE_URL}/{profile}",
            params={
                "api_key": api_key,
                "start": f"{origin_info['lng']},{origin_info['lat']}",
                "end": f"{dest_info['lng']},{dest_info['lat']}",
            },
        )
    except Exception:
        return {"error": "Directions unavailable", "origin": origin_city, "destination": destination_city}

    if resp.status_code != 200:
        return {"error": "Directions unavailable", "origin": origin_city, "destination": destination_city}

    try:
        data = resp.json()
        features = data.get("features", [])
        if not features:
            return {"error": "Directions unavailable", "origin": origin_city, "destination": destination_city}

        summary = features[0].get("properties", {}).get("summary", {})
        distance_m = float(summary.get("distance", 0))
        duration_s = float(summary.get("duration", 0))

        distance_km = round(distance_m / 1000, 1)
        total_minutes = int(duration_s / 60)
        hours = total_minutes // 60
        minutes = total_minutes % 60
        duration_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"

        cost_per_km = {"driving": 12.0, "transit": 5.0}.get(mode, 8.0)
        cost_estimate_inr = round(distance_km * cost_per_km, 2)

        return {
            "origin": origin_city,
            "destination": destination_city,
            "mode": mode,
            "distance_km": distance_km,
            "duration_str": duration_str,
            "cost_estimate_inr": cost_estimate_inr,
        }
    except Exception:
        return {"error": "Directions unavailable", "origin": origin_city, "destination": destination_city}


# ---------------------------------------------------------------------------
# TOOL 3: search_hotels
# ---------------------------------------------------------------------------

def _fetch_otm_details(xid: str, api_key: str) -> dict[str, Any]:
    """Fetch full place details from OpenTripMap by xid."""
    try:
        resp = _get_with_retry(
            f"{OTM_BASE_URL}/xid/{xid}",
            params={"apikey": api_key},
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}


@mcp.tool()
def search_hotels(city: str, budget_level: str = "mid") -> dict[str, Any]:
    """
    Search for hotels in a city using OpenTripMap.

    Args:
        city:         City name to search in
        budget_level: "budget" | "mid" | "luxury"

    Returns:
        dict with city, budget_level, hotels list (max 3) — or {"error": ...}.
    """
    api_key = os.getenv("OPENTRIPMAP_API_KEY", "")

    city_info = _resolve_city(city)
    if "error" in city_info:
        return {"error": "No hotels found", "city": city}

    lat = city_info["lat"]
    lng = city_info["lng"]

    PRICE_ESTIMATES: dict[str, tuple[float, float]] = {
        "budget": (2000.0, 4000.0),
        "mid": (5000.0, 10000.0),
        "luxury": (15000.0, 30000.0),
    }
    level = budget_level if budget_level in PRICE_ESTIMATES else "mid"
    price_low, price_high = PRICE_ESTIMATES[level]
    price_estimate = (price_low + price_high) / 2

    try:
        resp = _get_with_retry(
            f"{OTM_BASE_URL}/radius",
            params={
                "radius": 5000,
                "lon": lng,
                "lat": lat,
                "kinds": "accomodations",
                "limit": 10,
                "apikey": api_key,
            },
        )
    except Exception:
        return {"error": "No hotels found", "city": city}

    if resp.status_code != 200:
        return {"error": "No hotels found", "city": city}

    try:
        raw = resp.json()
        features = raw.get("features", [])
        if not features:
            return {"error": "No hotels found", "city": city}

        hotels: list[dict[str, Any]] = []

        for feature in features[:10]:
            props = feature.get("properties", {})
            xid = props.get("xid", "")
            name = props.get("name", "").strip()
            if not name or not xid:
                continue

            details = _fetch_otm_details(xid, api_key)
            detail_props = details.get("properties", props)
            geo = details.get("geometry", feature.get("geometry", {}))
            coords = geo.get("coordinates", [lng, lat])

            address_obj = details.get("address", {})
            address_parts = [
                address_obj.get("road", ""),
                address_obj.get("city", city),
                address_obj.get("country", ""),
            ]
            address_str = ", ".join(p for p in address_parts if p)

            rating_raw = float(detail_props.get("rate", detail_props.get("rating", 0)) or 0)
            # OTM rate is 0–3 integer stars; scale to 0–5
            rating = round(min(rating_raw * 5 / 3, 5.0), 1)
            amenities_raw = detail_props.get("kinds", "").split(",")
            amenities = [a.replace("_", " ").strip() for a in amenities_raw if a.strip()][:5]

            hotels.append({
                "name": name,
                "address": address_str or city,
                "rating": rating,
                "price_per_night_inr": price_estimate,
                "amenities": amenities,
                "lat": float(coords[1]) if len(coords) > 1 else lat,
                "lng": float(coords[0]) if coords else lng,
            })

            if len(hotels) >= 3:
                break

        if not hotels:
            return {"error": "No hotels found", "city": city}

        return {"city": city, "budget_level": level, "hotels": hotels}

    except Exception:
        return {"error": "No hotels found", "city": city}


# ---------------------------------------------------------------------------
# TOOL 4: search_attractions
# ---------------------------------------------------------------------------

_ENTRY_FEE_ESTIMATES: dict[str, float] = {
    "museums": 1000.0,
    "theatres_and_entertainments": 800.0,
    "cultural": 500.0,
    "historic": 500.0,
    "architecture": 200.0,
    "interesting_places": 300.0,
    "natural": 0.0,
}

_DURATION_ESTIMATES: dict[str, float] = {
    "museums": 2.0,
    "theatres_and_entertainments": 2.5,
    "cultural": 1.5,
    "historic": 1.5,
    "architecture": 1.0,
    "interesting_places": 1.5,
    "natural": 3.0,
}


@mcp.tool()
def search_attractions(city: str, indoor_only: bool = False, limit: int = 5) -> dict[str, Any]:
    """
    Search for tourist attractions in a city using OpenTripMap.

    Args:
        city:        City name to search in
        indoor_only: If True, returns only indoor venues (museums, theatres, cultural)
        limit:       Maximum number of attractions to return (default 5, max 20)

    Returns:
        dict with city, indoor_only, attractions list — or {"error": ...}.
    """
    limit = max(1, min(int(limit), 20))
    api_key = os.getenv("OPENTRIPMAP_API_KEY", "")

    city_info = _resolve_city(city)
    if "error" in city_info:
        return {"error": "No attractions found", "city": city}

    lat = city_info["lat"]
    lng = city_info["lng"]

    if indoor_only:
        kinds = "museums,theatres_and_entertainments,cultural"
    else:
        kinds = "interesting_places,historic,natural,architecture"

    try:
        resp = _get_with_retry(
            f"{OTM_BASE_URL}/radius",
            params={
                "radius": 10000,
                "lon": lng,
                "lat": lat,
                "kinds": kinds,
                "rate": 2,
                "limit": min(limit * 2, 40),
                "apikey": api_key,
            },
        )
    except Exception:
        return {"error": "No attractions found", "city": city}

    if resp.status_code != 200:
        return {"error": "No attractions found", "city": city}

    try:
        raw = resp.json()
        features = raw.get("features", [])
        if not features:
            return {"error": "No attractions found", "city": city}

        attractions: list[dict[str, Any]] = []

        for feature in features[:min(limit * 2, 40)]:
            props = feature.get("properties", {})
            xid = props.get("xid", "")
            name = props.get("name", "").strip()
            if not name or not xid:
                continue

            details = _fetch_otm_details(xid, api_key)
            detail_props = details.get("properties", props)
            geo = details.get("geometry", feature.get("geometry", {}))
            coords = geo.get("coordinates", [lng, lat])

            kinds_str = detail_props.get("kinds", props.get("kinds", ""))
            primary_kind = kinds_str.split(",")[0].strip() if kinds_str else "interesting_places"
            is_indoor = any(k in kinds_str for k in ("museum", "theatre", "cultural", "accomodation"))

            wikipedia = details.get("wikipedia_extracts", {})
            description = str(wikipedia.get("text", "") or detail_props.get("name", name))
            if len(description) > 200:
                description = description[:197] + "..."

            entry_fee = _ENTRY_FEE_ESTIMATES.get(primary_kind, 300.0)
            visit_duration = _DURATION_ESTIMATES.get(primary_kind, 1.5)

            attractions.append({
                "name": name,
                "category": primary_kind.replace("_", " "),
                "description": description,
                "entry_fee_inr": entry_fee,
                "visit_duration_hrs": visit_duration,
                "indoor": is_indoor,
                "lat": float(coords[1]) if len(coords) > 1 else lat,
                "lng": float(coords[0]) if coords else lng,
            })

            if len(attractions) >= limit:
                break

        if not attractions:
            return {"error": "No attractions found", "city": city}

        return {"city": city, "indoor_only": indoor_only, "attractions": attractions}

    except Exception:
        return {"error": "No attractions found", "city": city}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
