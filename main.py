import os
import time
import requests
from datetime import date
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="GOAL IQ API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://robeljahid1994-netizen.github.io",
    ],
    allow_methods=["GET"],
    allow_headers=["*"],
)

API_KEY = os.getenv("API_FOOTBALL_KEY")
API_URL = "https://v3.football.api-sports.io"
TIMEOUT_SECONDS = 20

# Small in-memory cache reduces repeat API calls while a Render instance is awake.
_CACHE: Dict[str, Any] = {}
CACHE_SECONDS = 300


def api_get(endpoint: str, params: dict) -> dict:
    if not API_KEY:
        raise HTTPException(status_code=500, detail="API_FOOTBALL_KEY is not configured in Render.")
    try:
        response = requests.get(
            f"{API_URL}/{endpoint}",
            headers={"x-apisports-key": API_KEY},
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Football data provider request failed: {exc}")
    except ValueError:
        raise HTTPException(status_code=502, detail="Football data provider returned invalid JSON.")

    errors = payload.get("errors")
    if errors:
        raise HTTPException(status_code=502, detail={"provider_errors": errors})
    return payload


def cached_api_get(endpoint: str, params: dict) -> dict:
    key = endpoint + "|" + repr(sorted(params.items()))
    now = time.time()
    cached = _CACHE.get(key)
    if cached and now - cached["time"] < CACHE_SECONDS:
        return cached["data"]
    data = api_get(endpoint, params)
    _CACHE[key] = {"time": now, "data": data}
    return data


@app.get("/")
def home():
    return {"status": "GOAL IQ Backend is running", "version": "2.0"}


@app.get("/fixtures")
def fixtures(match_date: date = Query(default_factory=date.today)):
    data = cached_api_get("fixtures", {"date": match_date.isoformat()})
    return data


def fixture_goals_for_team(match: dict, team_id: int):
    teams = match.get("teams") or {}
    goals = match.get("goals") or {}
    home = teams.get("home") or {}
    away = teams.get("away") or {}
    if home.get("id") == team_id:
        return goals.get("home"), goals.get("away"), "home"
    if away.get("id") == team_id:
        return goals.get("away"), goals.get("home"), "away"
    return None, None, None


def summarize_matches(matches: List[dict], team_id: int) -> dict:
    valid = []
    for match in matches:
        scored, conceded, venue = fixture_goals_for_team(match, team_id)
        if isinstance(scored, int) and isinstance(conceded, int):
            valid.append({
                "scored": scored,
                "conceded": conceded,
                "venue": venue,
                "btts": scored > 0 and conceded > 0,
                "over_1_5": scored + conceded >= 2,
            })

    n = len(valid)
    if not n:
        return {
            "sample_size": 0,
            "goals_scored": 0,
            "goals_conceded": 0,
            "scored_in": {"count": 0, "percent": None},
            "conceded_in": {"count": 0, "percent": None},
            "btts": {"count": 0, "percent": None},
            "over_1_5": {"count": 0, "percent": None},
            "matches": [],
        }

    def metric(key: str):
        count = sum(1 for item in valid if item[key])
        return {"count": count, "percent": round(count * 100 / n, 1)}

    return {
        "sample_size": n,
        "goals_scored": sum(x["scored"] for x in valid),
        "goals_conceded": sum(x["conceded"] for x in valid),
        "average_scored": round(sum(x["scored"] for x in valid) / n, 2),
        "average_conceded": round(sum(x["conceded"] for x in valid) / n, 2),
        "scored_in": {
            "count": sum(1 for x in valid if x["scored"] > 0),
            "percent": round(sum(1 for x in valid if x["scored"] > 0) * 100 / n, 1),
        },
        "conceded_in": {
            "count": sum(1 for x in valid if x["conceded"] > 0),
            "percent": round(sum(1 for x in valid if x["conceded"] > 0) * 100 / n, 1),
        },
        "btts": metric("btts"),
        "over_1_5": metric("over_1_5"),
        "matches": valid,
    }


def select_last(matches: List[dict], team_id: int, venue: Optional[str] = None, limit: int = 10):
    # API-Football normally returns newest fixtures first; sort defensively by date.
    ordered = sorted(
        matches,
        key=lambda m: (m.get("fixture") or {}).get("date") or "",
        reverse=True,
    )
    selected = []
    for match in ordered:
        _, _, match_venue = fixture_goals_for_team(match, team_id)
        if venue is None or match_venue == venue:
            selected.append(match)
        if len(selected) >= limit:
            break
    return selected


@app.get("/research/{fixture_id}")
def research_fixture(fixture_id: int):
    """
    Transparent match research.
    Percentages returned here are historical frequencies, NOT calibrated future probabilities.
    The 80% prediction gate remains closed until a validated probability model is deployed.
    """
    fixture_payload = cached_api_get("fixtures", {"id": fixture_id})
    fixture_rows = fixture_payload.get("response") or []
    if not fixture_rows:
        raise HTTPException(status_code=404, detail="Fixture not found.")

    fixture = fixture_rows[0]
    league = fixture.get("league") or {}
    teams = fixture.get("teams") or {}
    home = teams.get("home") or {}
    away = teams.get("away") or {}
    league_id = league.get("id")
    season = league.get("season")
    home_id = home.get("id")
    away_id = away.get("id")

    if not all([league_id, season, home_id, away_id]):
        raise HTTPException(status_code=422, detail="Fixture is missing league, season, or team identifiers.")

    # One recent-results request per team in the same league and season.
    home_payload = cached_api_get(
        "fixtures",
        {"team": home_id, "league": league_id, "season": season, "last": 20},
    )
    away_payload = cached_api_get(
        "fixtures",
        {"team": away_id, "league": league_id, "season": season, "last": 20},
    )
    home_rows = home_payload.get("response") or []
    away_rows = away_payload.get("response") or []

    home_last10 = select_last(home_rows, home_id, limit=10)
    away_last10 = select_last(away_rows, away_id, limit=10)
    home_home10 = select_last(home_rows, home_id, venue="home", limit=10)
    away_away10 = select_last(away_rows, away_id, venue="away", limit=10)

    home_summary = summarize_matches(home_last10, home_id)
    away_summary = summarize_matches(away_last10, away_id)
    home_at_home = summarize_matches(home_home10, home_id)
    away_away = summarize_matches(away_away10, away_id)

    # H2H is optional: provider may return no history for some teams.
    h2h_payload = cached_api_get(
        "fixtures/headtohead",
        {"h2h": f"{home_id}-{away_id}", "last": 10},
    )
    h2h_rows = h2h_payload.get("response") or []
    h2h_summary = summarize_matches(h2h_rows, home_id)

    enough_data = (
        home_summary["sample_size"] >= 5
        and away_summary["sample_size"] >= 5
        and home_at_home["sample_size"] >= 3
        and away_away["sample_size"] >= 3
    )

    return {
        "fixture": {
            "id": fixture_id,
            "date": (fixture.get("fixture") or {}).get("date"),
            "league": league.get("name"),
            "country": league.get("country"),
            "season": season,
            "home_team": home.get("name"),
            "away_team": away.get("name"),
        },
        "research_scope": "Current season, same league only; up to last 10 completed matches. Home/Away splits are separate.",
        "home_team_research": {
            "last_10_same_league": home_summary,
            "home_venue_last_10": home_at_home,
        },
        "away_team_research": {
            "last_10_same_league": away_summary,
            "away_venue_last_10": away_away,
        },
        "head_to_head": {
            "sample_size": len(h2h_rows),
            "home_team_view": h2h_summary,
            "note": "Historical frequency only; small H2H samples should not dominate the analysis.",
        },
        "data_quality": {
            "sufficient_for_initial_research": enough_data,
            "minimum_requirements": "At least 5 same-league recent matches per team and 3 home/away venue matches.",
        },
        "predictions": {
            "minimum_threshold_percent": 80,
            "btts_yes": {
                "historical_frequency_percent": None,
                "estimated_probability_percent": None,
                "decision": "NO PICK",
                "reason": "Research frequencies are not a calibrated prediction probability yet.",
            },
            "over_1_5": {
                "historical_frequency_percent": None,
                "estimated_probability_percent": None,
                "decision": "NO PICK",
                "reason": "Research frequencies are not a calibrated prediction probability yet.",
            },
        },
        "important": "Percentages in team research are past-match frequencies, not guarantees or future probabilities. Picks stay disabled until the model is validated against historical results.",
    }
