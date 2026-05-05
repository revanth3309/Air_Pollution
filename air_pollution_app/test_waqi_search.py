import requests
import json

WAQI_API_TOKEN = "6ab7123cbbda54bebffc21aa3029dca2a3f3ee1e"
WAQI_SEARCH_URL = f"https://api.waqi.info/search/?keyword=delhi&token={WAQI_API_TOKEN}"

response = requests.get(WAQI_SEARCH_URL)
payload = response.json()

stations = payload.get("data", [])
for s in stations:
    name = s.get("station", {}).get("name", "Unknown")
    print(f"UID {s.get('uid')} - Name: {name}")
