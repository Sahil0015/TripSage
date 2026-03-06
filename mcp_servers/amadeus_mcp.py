import os
import time
from datetime import datetime, timedelta

import requests
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("flights-server")

AUTH_URL = "https://test.api.amadeus.com/v1/security/oauth2/token"
SEARCH_URL = "https://test.api.amadeus.com/v2/shopping/flight-offers"
LOCATIONS_URL = "https://test.api.amadeus.com/v1/reference-data/locations"

_ACCESS_TOKEN = None
_TOKEN_EXPIRY = datetime.min


def _get_credentials() -> tuple[str, str]:
    client_id = os.getenv("AMADEUS_CLIENT_ID")
    client_secret = os.getenv("AMADEUS_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise EnvironmentError(
            "AMADEUS_CLIENT_ID and AMADEUS_CLIENT_SECRET must be set."
        )
    return client_id, client_secret


def _request_with_retry(method: str, url: str, **kwargs) -> requests.Response:
    backoff = 2
    for attempt in range(1, 4):
        try:
            response = requests.request(method, url, timeout=15, **kwargs)
            response.raise_for_status()
            return response
        except Exception:
            if attempt < 3:
                time.sleep(backoff)
                backoff *= 2
            else:
                raise


def _refresh_access_token() -> str:
    global _ACCESS_TOKEN
    global _TOKEN_EXPIRY

    client_id, client_secret = _get_credentials()
    data = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
    }
    response = _request_with_retry(
        "POST",
        AUTH_URL,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    payload = response.json()

    token = payload.get("access_token")
    expires_in = int(payload.get("expires_in", 1799))
    if not token:
        raise RuntimeError("Failed to retrieve Amadeus access token.")

    _ACCESS_TOKEN = token
    _TOKEN_EXPIRY = datetime.utcnow() + timedelta(seconds=max(expires_in - 60, 60))
    return _ACCESS_TOKEN


def _get_access_token() -> str:
    if _ACCESS_TOKEN and datetime.utcnow() < _TOKEN_EXPIRY:
        return _ACCESS_TOKEN
    return _refresh_access_token()


@mcp.tool()
def get_iata_code(city_name: str) -> dict:
    """Resolve IATA code, country name and country code for a city."""
    try:
        token = _get_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        params = {
            "keyword": city_name,
            "subType": "CITY,AIRPORT",
            "view": "LIGHT",
        }

        backoff = 2
        for attempt in range(1, 4):
            try:
                response = requests.get(
                    LOCATIONS_URL, headers=headers, params=params, timeout=15
                )
                if response.status_code == 401:
                    token = _refresh_access_token()
                    headers = {"Authorization": f"Bearer {token}"}
                    response = requests.get(
                        LOCATIONS_URL, headers=headers, params=params, timeout=15
                    )
                response.raise_for_status()
                break
            except Exception:
                if attempt < 3:
                    time.sleep(backoff)
                    backoff *= 2
                else:
                    raise

        payload = response.json()
        locations = payload.get("data", [])
        if not locations:
            return {"error": "IATA code not found", "city": city_name}

        loc = locations[0]
        return {
            "city": city_name,
            "iata_code": loc.get("iataCode", ""),
            "country": loc.get("address", {}).get("countryName", ""),
            "country_code": loc.get("address", {}).get("countryCode", ""),
        }
    except Exception:
        return {"error": "IATA lookup unavailable", "city": city_name}


def _parse_offer(offer: dict) -> dict:
    itineraries = offer.get("itineraries", [])
    first_itinerary = itineraries[0] if itineraries else {}
    segments = first_itinerary.get("segments", [])

    first_segment = segments[0] if segments else {}
    last_segment = segments[-1] if segments else {}

    airline_code = first_segment.get("carrierCode")
    flight_number = first_segment.get("number")

    return {
        "airline": airline_code or "",
        "flight_number": f"{airline_code}{flight_number}" if airline_code and flight_number else "",
        "departure": first_segment.get("departure", {}).get("at", ""),
        "arrival": last_segment.get("arrival", {}).get("at", ""),
        "duration": first_itinerary.get("duration", ""),
        "price_inr": float(offer.get("price", {}).get("total", 0.0)),
    }


def _search_flights_once(
    origin_iata: str,
    destination_iata: str,
    date: str,
    adults: int,
) -> dict:
    token = _get_access_token()
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "originLocationCode": origin_iata,
        "destinationLocationCode": destination_iata,
        "departureDate": date,
        "adults": adults,
        "max": 3,
        "currencyCode": "INR",
    }

    response = requests.get(SEARCH_URL, headers=headers, params=params, timeout=20)

    if response.status_code == 401:
        token = _refresh_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        response = requests.get(SEARCH_URL, headers=headers, params=params, timeout=20)

    response.raise_for_status()
    payload = response.json()

    offers = payload.get("data", [])[:3]
    return {
        "origin": origin_iata,
        "destination": destination_iata,
        "flights": [_parse_offer(offer) for offer in offers],
    }


@mcp.tool()
def search_flights(
    origin_iata: str,
    destination_iata: str,
    date: str,
    adults: int = 1,
) -> dict:
    """Search top 3 flight options between IATA cities on a given date."""
    try:
        datetime.strptime(date, "%Y-%m-%d")

        backoff = 2
        for attempt in range(1, 4):
            try:
                return _search_flights_once(origin_iata, destination_iata, date, adults)
            except Exception:
                if attempt < 3:
                    time.sleep(backoff)
                    backoff *= 2

        return {
            "error": "Flight API unavailable",
            "origin": origin_iata,
            "destination": destination_iata,
        }
    except Exception:
        return {
            "error": "Flight API unavailable",
            "origin": origin_iata,
            "destination": destination_iata,
        }


if __name__ == "__main__":
    mcp.run()
