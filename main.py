
import os
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import date

app = FastAPI(title="GOAL IQ API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

API_KEY = os.getenv("API_FOOTBALL_KEY")
API_URL = "https://v3.football.api-sports.io"

@app.get("/")
def home():
    return {"status": "GOAL IQ Backend is running"}

@app.get("/fixtures")
def fixtures(match_date: date = None):
    if not API_KEY:
        raise HTTPException(500, "API key not configured")

    selected_date = match_date or date.today()

    try:
        response = requests.get(
            f"{API_URL}/fixtures",
            headers={"x-apisports-key": API_KEY},
            params={"date": selected_date.isoformat()},
            timeout=20
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        raise HTTPException(502, "Football API unavailable")
