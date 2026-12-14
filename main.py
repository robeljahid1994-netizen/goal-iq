import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="GOAL IQ API",
    version="3.0",
    description=(
        "GOAL IQ research API. Historical frequencies are not calibrated "
        "future probabilities. The 80% prediction gate stays closed."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://robeljahid1994-netizen.github.io"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY")
FOOTBALL_DATA_TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")

API_FOOTBALL_URL = "https://v3.football.api-sports.io"
FOOTBALL_DATA_URL = "https://api.football-data.org/v4"

# Competitions available in football-data.org's Free coverage list.
# Access is still controlled by the user's subscription/token.
FREE_COMPETITIONS = [
    {"code": "PL", "name": "Premier League", "country": "England"},
    {"code": "BL1", "name": "Bundesliga", "country": "Germany"},
    {"code": "PD", "name": "La Liga", "country": "Spain"},
    {"code": "SA", "name": "Serie A", "country": "Italy"},
    {"code": "FL1", "name": "Ligue 1", "country": "France"},
    {"code": "DED", "name": "Eredivisie", "country": "Netherlands"},
    {"code": "PPL", "name": "Primeira Liga", "country": "Portugal"},
    {"code": "EL1", "name": "Championship", "country": "England"},
    {"code": "CL", "name": "UEFA Champions League", "country": "Europe"},
    {"code": "BSA", "name": "Serie A", "country": "Brazil"},
]

_session = requests.Session()
_cache: Dict[str, Any] = {}
_cache_expiry: Dict[str, datetime] = {}
CACHE_SECONDS = 180


def cached_get(url: str, headers: dict, params: Optional[dict] = None):
    key = url + "|" + str(sorted((params or {}).items()))
    now = datetime.now(timezone.utc)
    if key in _cache and _cache_expiry.get(key, now) > now:
        return _cache[key]
    try:
        response = _session.get(url, headers=headers, params=params, timeout=25)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Data provider connection error: {exc}")
    if response.status_code >= 400:
        try:
            body = response.json()
        except ValueError:
            body = response.text[:500]
        raise HTTPException(
            status_code=502,
            detail={
                "provider_status": response.status_code,
                "provider_error": body,
            },
        )
    try:
        data = response.json()
    except ValueError:
        raise HTTPException(status_code=502, detail="Data provider returned invalid JSON")
    _cache[key] = data
    _cache_expiry[key] = now + timedelta(seconds=CACHE_SECONDS)
    return data


def fd_get(path: str, params: Optional[dict] = None):
    if not FOOTBALL_DATA_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="FOOTBALL_DATA_TOKEN is missing in Render Environment Variables",
        )
    return cached_get(
        f"{FOOTBALL_DATA_URL}{path}",
        {"X-Auth-Token": FOOTBALL_DATA_TOKEN},
        params,
    )


def af_get(path: str, params: Optional[dict] = None):
    if not API_FOOTBALL_KEY:
        raise HTTPException(
            status_code=503,
            detail="API_FOOTBALL_KEY is missing in Render Environment Variables",
        )
    return cached_get(
        f"{API_FOOTBALL_URL}{path}",
        {"x-apisports-key": API_FOOTBALL_KEY},
        params,
    )


@app.get("/")
def home():
    return {
        "status": "GOAL IQ Backend is running",
        "version": "3.0",
        "football_data_token_configured": bool(FOOTBALL_DATA_TOKEN),
        "api_football_key_configured": bool(API_FOOTBALL_KEY),
    }


@app.get("/competitions")
def competitions():
    """Show the ten selected competitions; actual access depends on provider coverage."""
    return {"count": len(FREE_COMPETITIONS), "competitions": FREE_COMPETITIONS}


@app.get("/fd/fixtures")
def football_data_fixtures(
    match_date: date = Query(default_factory=date.today, alias="date"),
):
    """Fixtures from football-data.org for subscribed/free-tier competitions."""
    data = fd_get("/matches", {"date": match_date.isoformat()})
    matches = []
    for item in data.get("matches", []):
        home = item.get("homeTeam") or {}
        away = item.get("awayTeam") or {}
        comp = item.get("competition") or {}
        score = item.get("score") or {}
        full_time = score.get("fullTime") or {}
        matches.append({
            "match_id": item.get("id"),
            "date_utc": item.get("utcDate"),
            "status": item.get("status"),
            "competition_code": comp.get("code"),
            "competition": comp.get("name"),
            "home_team": home.get("name"),
            "away_team": away.get("name"),
            "home_team_id": home.get("id"),
            "away_team_id": away.get("id"),
            "home_goals": full_time.get("home"),
            "away_goals": full_time.get("away"),
        })
    return {
        "provider": "football-data.org",
        "date": match_date.isoformat(),
        "results": len(matches),
        "response": matches,
    }


def valid_finished_match(match: dict) -> bool:
    score = (match.get("score") or {}).get("fullTime") or {}
    return (
        match.get("status") == "FINISHED"
        and isinstance(score.get("home"), int)
        and isinstance(score.get("away"), int)
    )


def summarize_team_matches(matches: List[dict], team_id: int, venue: Optional[str] = None):
    selected = []
    for match in matches:
        if not valid_finished_match(match):
            continue
        home = match.get("homeTeam") or {}
        away = match.get("awayTeam") or {}
        is_home = home.get("id") == team_id
        is_away = away.get("id") == team_id
        if not (is_home or is_away):
            continue
        if venue == "HOME" and not is_home:
            continue
        if venue == "AWAY" and not is_away:
            continue
        score = match["score"]["fullTime"]
        gf = score["home"] if is_home else score["away"]
        ga = score["away"] if is_home else score["home"]
        selected.append({
            "date": match.get("utcDate"),
            "opponent": (away if is_home else home).get("name"),
            "venue": "HOME" if is_home else "AWAY",
            "goals_for": gf,
            "goals_against": ga,
            "btts": gf > 0 and ga > 0,
            "over_1_5": gf + ga > 1,
        })
    selected.sort(key=lambda x: x.get("date") or "", reverse=True)
    selected = selected[:10]
    n = len(selected)
    btts = sum(1 for m in selected if m["btts"])
    over = sum(1 for m in selected if m["over_1_5"])
    gf_total = sum(m["goals_for"] for m in selected)
    ga_total = sum(m["goals_against"] for m in selected)

    def pct(value):
        return round((value / n) * 100, 1) if n else None

    return {
        "sample_size": n,
        "matches": selected,
        "goals_scored_total": gf_total,
        "goals_conceded_total": ga_total,
        "average_goals_scored": round(gf_total / n, 2) if n else None,
        "average_goals_conceded": round(ga_total / n, 2) if n else None,
        "btts_yes": {"count": btts, "percentage": pct(btts)},
        "over_1_5": {"count": over, "percentage": pct(over)},
    }


@app.get("/fd/research/{match_id}")
def football_data_research(match_id: int):
    """
    Research one football-data.org match using only finished matches
    from the same competition and season. Historical percentages only.
    """
    match_data = fd_get(f"/matches/{match_id}")
    match = match_data
    competition = match.get("competition") or {}
    season = match.get("season") or {}
    home = match.get("homeTeam") or {}
    away = match.get("awayTeam") or {}
    comp_code = competition.get("code")
    home_id = home.get("id")
    away_id = away.get("id")
    kickoff = match.get("utcDate")

    if not comp_code or not home_id or not away_id or not kickoff:
        raise HTTPException(status_code=502, detail="Match response is missing required fields")

    try:
        match_day = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).date()
    except ValueError:
        raise HTTPException(status_code=502, detail="Could not read match date")

    season_start = season.get("startDate") or f"{match_day.year}-01-01"
    # Exclude the target match day and every future/unplayed fixture.
    previous_day = match_day - timedelta(days=1)
    history_data = fd_get(
        f"/competitions/{comp_code}/matches",
        {
            "dateFrom": season_start,
            "dateTo": previous_day.isoformat(),
            "status": "FINISHED",
            "limit": 500,
        },
    )
    history = history_data.get("matches", [])
    home_all = summarize_team_matches(history, home_id)
    away_all = summarize_team_matches(history, away_id)
    home_at_home = summarize_team_matches(history, home_id, "HOME")
    away_away = summarize_team_matches(history, away_id, "AWAY")

    h2h = []
    for old in history:
        old_home = (old.get("homeTeam") or {}).get("id")
        old_away = (old.get("awayTeam") or {}).get("id")
        if {old_home, old_away} == {home_id, away_id} and valid_finished_match(old):
            sc = old["score"]["fullTime"]
            h2h.append({
                "date": old.get("utcDate"),
                "home_team": (old.get("homeTeam") or {}).get("name"),
                "away_team": (old.get("awayTeam") or {}).get("name"),
                "score": f'{sc["home"]}-{sc["away"]}',
            })
    h2h.sort(key=lambda x: x.get("date") or "", reverse=True)
    h2h = h2h[:10]

    sufficient = (
        home_all["sample_size"] >= 5
        and away_all["sample_size"] >= 5
        and home_at_home["sample_size"] >= 3
        and away_away["sample_size"] >= 3
    )

    return {
        "provider": "football-data.org",
        "match": {
            "match_id": match_id,
            "competition": competition.get("name"),
            "competition_code": comp_code,
            "season_start": season.get("startDate"),
            "season_end": season.get("endDate"),
            "date_utc": kickoff,
            "status": match.get("status"),
            "home_team": home.get("name"),
            "away_team": away.get("name"),
        },
        "research_scope": "Same competition and same season; finished matches before target match date only.",
        "home_team_recent_10": home_all,
        "away_team_recent_10": away_all,
        "home_team_home_only": home_at_home,
        "away_team_away_only": away_away,
        "head_to_head_last_10": h2h,
        "data_quality": {
            "sufficient_for_historical_review": sufficient,
            "minimum_requirements": {
                "each_team_recent_matches": 5,
                "home_team_home_matches": 3,
                "away_team_away_matches": 3,
            },
        },
        "predictions": {
            "btts_yes": {
                "estimated_probability_percent": None,
                "minimum_threshold_percent": 80,
                "decision": "NO PICK",
                "reason": "No calibrated and backtested probability model is deployed.",
            },
            "over_1_5": {
                "estimated_probability_percent": None,
                "minimum_threshold_percent": 80,
                "decision": "NO PICK",
                "reason": "No calibrated and backtested probability model is deployed.",
            },
        },
        "warning": "Historical frequencies are not future probabilities. No pick is generated from historical percentages alone.",
    }


# Keep the existing API-Football endpoints working for compatibility with the current app.
@app.get("/fixtures")
def api_football_fixtures(
    match_date: date = Query(default_factory=date.today),
):
    data = af_get("/fixtures", {"date": match_date.isoformat()})
    return data


@app.get("/research/{fixture_id}")
def api_football_research(fixture_id: int):
    fixture_data = af_get("/fixtures", {"id": fixture_id})
    fixtures = fixture_data.get("response", [])
    if not fixtures:
        raise HTTPException(status_code=404, detail="Fixture not found")
    fixture = fixtures[0]
    league = fixture.get("league") or {}
    teams = fixture.get("teams") or {}
    home = teams.get("home") or {}
    away = teams.get("away") or {}
    league_id = league.get("id")
    season = league.get("season")
    home_id = home.get("id")
    away_id = away.get("id")
    if not all([league_id, season, home_id, away_id]):
        raise HTTPException(status_code=502, detail="Fixture is missing league/team identifiers")

    def af_team_history(team_id):
        result = af_get(
            "/fixtures",
            {
                "team": team_id,
                "league": league_id,
                "season": season,
                "last": 20,
            },
        )
        finished = []
        for item in result.get("response", []):
            goals = item.get("goals") or {}
            status = (item.get("fixture") or {}).get("status") or {}
            if (
                status.get("short") in ["FT", "AET", "PEN"]
                and isinstance(goals.get("home"), int)
                and isinstance(goals.get("away"), int)
            ):
                finished.append(item)
        finished.sort(
            key=lambda x: (x.get("fixture") or {}).get("date") or "",
            reverse=True,
        )
        return finished[:20]

    def af_summary(items, team_id, venue=None):
        selected = []
        for item in items:
            teams_item = item.get("teams") or {}
            h = teams_item.get("home") or {}
            a = teams_item.get("away") or {}
            is_home = h.get("id") == team_id
            is_away = a.get("id") == team_id
            if venue == "HOME" and not is_home:
                continue
            if venue == "AWAY" and not is_away:
                continue
            if not (is_home or is_away):
                continue
            goals = item.get("goals") or {}
            gf = goals["home"] if is_home else goals["away"]
            ga = goals["away"] if is_home else goals["home"]
            selected.append({
                "date": (item.get("fixture") or {}).get("date"),
                "opponent": (a if is_home else h).get("name"),
                "goals_for": gf,
                "goals_against": ga,
                "btts": gf > 0 and ga > 0,
                "over_1_5": gf + ga > 1,
            })
        selected.sort(key=lambda x: x.get("date") or "", reverse=True)
        selected = selected[:10]
        n = len(selected)
        btts = sum(1 for x in selected if x["btts"])
        over = sum(1 for x in selected if x["over_1_5"])
        return {
            "sample_size": n,
            "matches": selected,
            "btts_yes": {"count": btts, "percentage": round(btts * 100 / n, 1) if n else None},
            "over_1_5": {"count": over, "percentage": round(over * 100 / n, 1) if n else None},
        }

    home_history = af_team_history(home_id)
    away_history = af_team_history(away_id)
    home_summary = af_summary(home_history, home_id)
    away_summary = af_summary(away_history, away_id)
    home_home = af_summary(home_history, home_id, "HOME")
    away_away = af_summary(away_history, away_id, "AWAY")
    enough = (
        home_summary["sample_size"] >= 5
        and away_summary["sample_size"] >= 5
        and home_home["sample_size"] >= 3
        and away_away["sample_size"] >= 3
    )
    return {
        "provider": "API-Football",
        "match": {
            "fixture_id": fixture_id,
            "league": league.get("name"),
            "season": season,
            "home_team": home.get("name"),
            "away_team": away.get("name"),
            "status": (fixture.get("fixture") or {}).get("status", {}).get("long"),
        },
        "home_team_recent_10": home_summary,
        "away_team_recent_10": away_summary,
        "home_team_home_only": home_home,
        "away_team_away_only": away_away,
        "data_quality": {"sufficient_for_historical_review": enough},
        "predictions": {
            "btts_yes": {"estimated_probability_percent": None, "minimum_threshold_percent": 80, "decision": "NO PICK"},
            "over_1_5": {"estimated_probability_percent": None, "minimum_threshold_percent": 80, "decision": "NO PICK"},
        },
        "warning": "Historical frequencies are not future probabilities. No pick is generated from historical percentages alone.",
    }

@app.get("/fd/backtest")
def football_data_backtest(
    competition_code: str = Query(..., min_length=2, max_length=5),
    date_from: date = Query(..., alias="dateFrom"),
    date_to: date = Query(..., alias="dateTo"),
    threshold: float = Query(80, ge=50, le=95),
):
    """
    Rolling historical baseline backtest.
    Uses only same-competition, same-season matches
    completed before each target match date.
    This is experimental, not a calibrated prediction model.
    """

    if date_to <= date_from:
        raise HTTPException(400, detail="dateTo must be after dateFrom")

    if (date_to - date_from).days > 365:
        raise HTTPException(400, detail="Maximum backtest range is 365 days")

    data = fd_get(
        f"/competitions/{competition_code}/matches",
        {
            "dateFrom": date_from.isoformat(),
            "dateTo": date_to.isoformat(),
            "status": "FINISHED",
            "limit": 500,
        },
    )

    matches = [
        m for m in data.get("matches", [])
        if valid_finished_match(m)
    ]

    matches.sort(key=lambda m: m.get("utcDate") or "")

    def rate(summary, market):
        value = (summary.get(market) or {}).get("percentage")
        return float(value) / 100 if value is not None else None

    def market_report(rows, market, actual_key):
        valid = [
            r for r in rows
            if r["probability"] is not None
        ]

        if not valid:
            return {
                "evaluated_matches": 0,
                "picks_at_threshold": 0,
                "correct_picks": 0,
                "hit_rate_percent": None,
                "coverage_percent": None,
                "brier_score": None,
                "status": "INSUFFICIENT DATA",
            }

        picks = [
            r for r in valid
            if r["probability"] * 100 >= threshold
        ]

        correct = sum(
            1 for r in picks
            if r[actual_key]
        )

        brier = sum(
            (r["probability"] - float(r[actual_key])) ** 2
            for r in valid
        ) / len(valid)

        return {
            "evaluated_matches": len(valid),
            "picks_at_threshold": len(picks),
            "correct_picks": correct,
            "hit_rate_percent": (
                round(correct * 100 / len(picks), 2)
                if picks else None
            ),
            "coverage_percent": round(
                len(picks) * 100 / len(valid), 2
            ),
            "brier_score": round(brier, 4),
            "average_probability_percent": round(
                sum(r["probability"] for r in valid)
                * 100 / len(valid), 2
            ),
            "status": "EXPERIMENTAL BASELINE — NOT CALIBRATED",
        }

    btts_rows = []
    over_rows = []
    skipped = 0

    for target in matches:
        target_date = (target.get("utcDate") or "")[:10]

        if not target_date:
            skipped += 1
            continue

        # Exclude the target match day to prevent data leakage.
        prior = [
            old for old in matches
            if (old.get("utcDate") or "")[:10] < target_date
        ]

        home = target.get("homeTeam") or {}
        away = target.get("awayTeam") or {}
        home_id = home.get("id")
        away_id = away.get("id")

        if not home_id or not away_id:
            skipped += 1
            continue

        h_all = summarize_team_matches(prior, home_id)
        a_all = summarize_team_matches(prior, away_id)
        h_home = summarize_team_matches(prior, home_id, "HOME")
        a_away = summarize_team_matches(prior, away_id, "AWAY")

        enough = (
            h_all["sample_size"] >= 5
            and a_all["sample_size"] >= 5
            and h_home["sample_size"] >= 3
            and a_away["sample_size"] >= 3
        )

        if not enough:
            skipped += 1
            continue

        actual_score = (target.get("score") or {}).get("fullTime")
        actual_home = actual_score["home"]
        actual_away = actual_score["away"]

        actual_btts = actual_home > 0 and actual_away > 0
        actual_over = actual_home + actual_away > 1

        btts_rates = [
            rate(h_all, "btts_yes"),
            rate(h_home, "btts_yes"),
            rate(a_all, "btts_yes"),
            rate(a_away, "btts_yes"),
        ]

        over_rates = [
            rate(h_all, "over_1_5"),
            rate(h_home, "over_1_5"),
            rate(a_all, "over_1_5"),
            rate(a_away, "over_1_5"),
        ]

        if all(v is not None for v in btts_rates):
            btts_rows.append({
                "probability": sum(btts_rates) / 4,
                "actual": actual_btts,
            })

        if all(v is not None for v in over_rates):
            over_rows.append({
                "probability": sum(over_rates) / 4,
                "actual": actual_over,
            })

    return {
        "provider": "football-data.org",
        "competition": competition_code,
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "threshold_percent": threshold,
        "method": "Rolling same-competition historical baseline",
        "matches_found": len(matches),
        "skipped_for_insufficient_history": skipped,
        "btts_yes": market_report(
            btts_rows, "btts_yes", "actual"
        ),
        "over_1_5": market_report(
            over_rows, "over_1_5", "actual"
        ),
        "warning": (
            "Experimental historical baseline only. "
            "Not a calibrated future probability model. "
            "Same-day matches are excluded to prevent data leakage."
        ),
    }
