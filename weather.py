from dataclasses import dataclass
import json
from math import isfinite
from urllib.parse import urlencode
from urllib.request import urlopen


@dataclass(frozen=True)
class City:
    label: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Weather:
    feels_like_c: float
    wet: bool
    local_time: str


def get_json(endpoint, params):
    with urlopen(f"{endpoint}?{urlencode(params)}", timeout=7) as response:
        return json.load(response)


def find_cities(name):
    data = get_json("https://geocoding-api.open-meteo.com/v1/search",
                    {"name": name, "count": 5, "language": "en"})
    if data.get("error"):
        raise ValueError("City lookup is temporarily unavailable.")
    cities = []
    for entry in data.get("results", []):
        label = ", ".join(dict.fromkeys(
            entry[key] for key in ("name", "admin1", "country") if entry.get(key)
        ))
        cities.append(City(label, entry["latitude"], entry["longitude"]))
    return cities


def current_weather(city):
    data = get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "current": "apparent_temperature,precipitation,weather_code",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "timezone": "auto",
    })
    current = data["current"]
    temperature = float(current["apparent_temperature"])
    precipitation = float(current["precipitation"])
    if not isfinite(temperature) or not isfinite(precipitation):
        raise ValueError("Weather provider returned incomplete conditions.")
    code = int(current["weather_code"])
    return Weather(temperature, precipitation > 0 or code in range(51, 100),
                   current["time"].replace("T", " "))
