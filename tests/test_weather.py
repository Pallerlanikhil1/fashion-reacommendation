import unittest
from unittest.mock import patch

from weather import City, Weather, current_weather, find_cities


class WeatherTests(unittest.TestCase):
    @patch("weather.get_json")
    def test_parses_matching_cities(self, get_json):
        get_json.return_value = {"results": [
            {"name": "Springfield", "admin1": "Illinois", "country": "United States",
             "latitude": 39.8, "longitude": -89.7},
            {"name": "Springfield", "admin1": "Missouri", "country": "United States",
             "latitude": 37.2, "longitude": -93.3},
        ]}
        cities = find_cities("Springfield")
        self.assertEqual(len(cities), 2)
        self.assertEqual(cities[0], City("Springfield, Illinois, United States", 39.8, -89.7))
        self.assertEqual(get_json.call_args.args[1]["name"], "Springfield")

    @patch("weather.get_json")
    def test_uses_feels_like_and_weather_code(self, get_json):
        get_json.return_value = {"current": {
            "apparent_temperature": 12.5, "precipitation": 0, "weather_code": 61,
            "time": "2026-12-08T12:00",
        }}
        result = current_weather(City("Example", 10, 20))
        self.assertEqual(result, Weather(12.5, True, "2026-12-08 12:00"))
        self.assertEqual(get_json.call_args.args[1]["timezone"], "auto")


if __name__ == "__main__":
    unittest.main()
