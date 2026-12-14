import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="GOAL IQ API",
    version="3.3",
    description=(
        "GOAL IQ research and experimental backtesting API. Historical "
        "frequencies are not calibrated future probabilities. The 80% "
        "prediction gate stays closed."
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
        raise HTTPException(
            status_code=502,
            detail=f"Data provider connection error: {exc}",
        )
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
        raise HTTPException(
            status_code=502,
            detail="Data provider returned invalid JSON",
        )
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


def valid_finished_match(match: dict) -> bool:
    score = (match.get("score") or {}).get("fullTime") or {}
    return (
        match.get("status") == "FINISHED"
        and isinstance(score.get("home"), int)
        and isinstance(score.get("away"), int)
    )


def summarize_team_matches(
    matches: List[dict],
    team_id: int,
    venue: Optional[str] = None,
):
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

    selected.sort(key=lambda item: item.get("date") or "", reverse=True)
    selected = selected[:10]
    n = len(selected)
    btts_count = sum(1 for item in selected if item["btts"])
    over_count = sum(1 for item in selected if item["over_1_5"])
    goals_for = sum(item["goals_for"] for item in selected)
    goals_against = sum(item["goals_against"] for item in selected)

    def percentage(value):
        return round(value * 100 / n, 1) if n else None

    return {
        "sample_size": n,
        "matches": selected,
        "goals_scored_total": goals_for,
        "goals_conceded_total": goals_against,
        "average_goals_scored": round(goals_for / n, 2) if n else None,
        "average_goals_conceded": round(goals_against / n, 2) if n else None,
        "btts_yes": {
            "count": btts_count,
            "percentage": percentage(btts_count),
        },
        "over_1_5": {
            "count": over_count,
            "percentage": percentage(over_count),
        },
    }


def market_report(rows: List[dict], threshold_percent: int):
    """
    probability is stored on a 0.0-1.0 scale (e.g. 0.875 = 87.5%).
    threshold_percent is stored on a 0-100 scale (e.g. 80 = 80%).
    Convert the probability to percent for threshold comparison.
    """
    tested = len(rows)
    selected = [
        row for row in rows
        if row["probability"] * 100 >= threshold_percent
    ]
    hits = sum(1 for row in selected if row["actual"] == 1)
    brier = (
        round(
            sum((row["probability"] - row["actual"]) ** 2 for row in selected)
            / len(selected),
            4,
        )
        if selected
        else None
    )
    return {
        "matches_tested": tested,
        "qualifying_picks": len(selected),
        "coverage_percent": round(len(selected) * 100 / tested, 1) if tested else None,
        "hits": hits,
        "misses": len(selected) - hits,
        "hit_rate_percent": round(hits * 100 / len(selected), 1) if selected else None,
        "brier_score_on_qualifying_picks": brier,
        "threshold_percent": threshold_percent,
        "note": "Metrics describe this experimental historical rule, not future performance.",
    }


def parse_match_day(match: dict) -> Optional[date]:
    value = match.get("utcDate")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except (ValueError, AttributeError):
        return None


def event_probability(
    history: List[dict],
    home_id: int,
    away_id: int,
    market: str,
) -> Optional[float]:
    """Naive historical-frequency baseline; requires minimum sample counts."""
    home_all = summarize_team_matches(history, home_id)
    away_all = summarize_team_matches(history, away_id)
    home_home = summarize_team_matches(history, home_id, "HOME")
    away_away = summarize_team_matches(history, away_id, "AWAY")

    summaries = [home_all, away_all, home_home, away_away]
    minimums = [5, 5, 3, 3]
    if any(summary["sample_size"] < minimum for summary, minimum in zip(summaries, minimums)):
        return None

    percentages = []
    for summary in summaries:
        value = summary[market]["percentage"]
        if value is None:
            return None
        percentages.append(value / 100.0)

    return sum(percentages) / len(percentages)


@app.get("/")
def home():
    return {
        "status": "GOAL IQ Backend is running",
        "version": "3.3",
        "football_data_token_configured": bool(FOOTBALL_DATA_TOKEN),
        "api_football_key_configured": bool(API_FOOTBALL_KEY),
    }


@app.get("/competitions")
def competitions():
    return {
        "count": len(FREE_COMPETITIONS),
        "competitions": FREE_COMPETITIONS,
        "note": "Listed competitions are not a guarantee of access on your provider plan.",
    }


@app.get("/fd/fixtures")
def football_data_fixtures(
    match_date: date = Query(default_factory=date.today, alias="date"),
):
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


@app.get("/fd/research/{match_id}")
def football_data_research(match_id: int):
    match = fd_get(f"/matches/{match_id}")
    competition = match.get("competition") or {}
    season = match.get("season") or {}
    home = match.get("homeTeam") or {}
    away = match.get("awayTeam") or {}
    comp_code = competition.get("code")
    home_id = home.get("id")
    away_id = away.get("id")
    kickoff = match.get("utcDate")

    if not comp_code or not home_id or not away_id or not kickoff:
        raise HTTPException(
            status_code=502,
            detail="Match response is missing required fields",
        )

    match_day = parse_match_day(match)
    if not match_day:
        raise HTTPException(status_code=502, detail="Could not read match date")

    season_start = season.get("startDate") or f"{match_day.year}-01-01"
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
            score = old["score"]["fullTime"]
            h2h.append({
                "date": old.get("utcDate"),
                "home_team": (old.get("homeTeam") or {}).get("name"),
                "away_team": (old.get("awayTeam") or {}).get("name"),
                "score": f'{score["home"]}-{score["away"]}',
            })
    h2h.sort(key=lambda item: item.get("date") or "", reverse=True)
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
        "research_scope": (
            "Same competition and same season; finished matches "
            "before target match date only."
        ),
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
                "reason": "No calibrated and independently validated probability model is deployed.",
            },
            "over_1_5": {
                "estimated_probability_percent": None,
                "minimum_threshold_percent": 80,
                "decision": "NO PICK",
                "reason": "No calibrated and independently validated probability model is deployed.",
            },
        },
        "warning": (
            "Historical frequencies are not future probabilities. "
            "No pick is generated from historical percentages alone."
        ),
    }


@app.get("/fd/backtest")
def football_data_backtest(
    competition_code: str = Query(..., min_length=2, max_length=8),
    date_from: date = Query(..., alias="dateFrom"),
    date_to: date = Query(..., alias="dateTo"),
    threshold: int = Query(80, ge=50, le=100),
):
    """
    Experimental chronological backtest.
    Fetches one competition's match list from the inferred season start to dateTo.
    For each target match, only finished matches dated strictly before its match day
    are used to calculate the historical-frequency baseline.
    """
    if date_from > date_to:
        raise HTTPException(status_code=400, detail="dateFrom must be on or before dateTo")
    if (date_to - date_from).days > 370:
        raise HTTPException(status_code=400, detail="Choose a date range of 370 days or less")

    code = competition_code.upper()
    # European leagues generally begin around July; Brazilian league generally January.
    season_start = date(date_from.year, 1, 1) if code == "BSA" else date(
        date_from.year if date_from.month >= 7 else date_from.year - 1, 7, 1
    )

    data = fd_get(
        f"/competitions/{code}/matches",
        {
            "dateFrom": season_start.isoformat(),
            "dateTo": date_to.isoformat(),
            "limit": 500,
        },
    )
    all_matches = data.get("matches", [])
    if not isinstance(all_matches, list):
        raise HTTPException(status_code=502, detail="Unexpected matches response from provider")

    finished = [item for item in all_matches if valid_finished_match(item)]
    target_matches = []
    for item in finished:
        match_day = parse_match_day(item)
        if match_day and date_from <= match_day <= date_to:
            target_matches.append(item)
    target_matches.sort(key=lambda item: item.get("utcDate") or "")

    btts_rows = []
    over_rows = []
    skipped = 0
    skipped_reasons = {
        "insufficient_prior_team_history": 0,
        "invalid_target_match": 0,
    }

    for target in target_matches:
        match_day = parse_match_day(target)
        home = target.get("homeTeam") or {}
        away = target.get("awayTeam") or {}
        home_id = home.get("id")
        away_id = away.get("id")
        score = (target.get("score") or {}).get("fullTime") or {}

        if not match_day or not home_id or not away_id:
            skipped += 1
            skipped_reasons["invalid_target_match"] += 1
            continue

        # Strictly earlier calendar days: no same-day or future match leakage.
        prior = [
            item for item in finished
            if (parse_match_day(item) is not None)
            and parse_match_day(item) < match_day
        ]

        btts_probability = event_probability(prior, home_id, away_id, "btts_yes")
        over_probability = event_probability(prior, home_id, away_id, "over_1_5")

        if btts_probability is None or over_probability is None:
            skipped += 1
            skipped_reasons["insufficient_prior_team_history"] += 1
            continue

        actual_btts = int(score["home"] > 0 and score["away"] > 0)
        actual_over = int(score["home"] + score["away"] > 1)

        common = {
            "match_id": target.get("id"),
            "date": target.get("utcDate"),
            "home_team": home.get("name"),
            "away_team": away.get("name"),
            "score": f'{score["home"]}-{score["away"]}',
        }
        btts_rows.append({
            **common,
            "probability": btts_probability,
            "actual": actual_btts,
        })
        over_rows.append({
            **common,
            "probability": over_probability,
            "actual": actual_over,
        })

    return {
        "provider": "football-data.org",
        "competition": code,
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "history_start_used": season_start.isoformat(),
        "threshold_percent": threshold,
        "method": (
            "Chronological rolling same-competition historical-frequency baseline; "
            "four team contexts averaged: home/away overall and venue-specific."
        ),
        "matches_returned_by_provider": len(all_matches),
        "finished_matches_in_history_window": len(finished),
        "target_finished_matches_in_date_range": len(target_matches),
        "matches_tested_with_sufficient_history": len(btts_rows),
        "skipped_for_insufficient_history": skipped,
        "skipped_reasons": skipped_reasons,
        "btts_yes": market_report(btts_rows, threshold),
        "over_1_5": market_report(over_rows, threshold),
        "sample_rows": {
            "btts_yes": btts_rows[:30],
            "over_1_5": over_rows[:30],
        },
        "warning": (
            "Experimental historical baseline only; not a calibrated future "
            "probability model. Same-day and future matches are excluded. "
            "Provider plan coverage, season-start assumptions, and the 500-match "
            "provider limit can restrict the dataset. Do not use this output as "
            "a guarantee or as proof of profitable betting performance."
        ),
    }


@app.get("/fd/backtest/multi")
def football_data_multi_backtest(
    date_from: date = Query(..., alias="dateFrom"),
    date_to: date = Query(..., alias="dateTo"),
    threshold: int = Query(80, ge=50, le=100),
    competitions: str = Query("PL,PD,BL1,FL1,SA", min_length=2, max_length=80),
):
    """Run the same experimental rolling backtest across selected leagues.

    Each competition is isolated: a provider/coverage failure in one league
    is reported without hiding successful results from the others.
    """
    if date_from > date_to:
        raise HTTPException(status_code=400, detail="dateFrom must be on or before dateTo")
    if (date_to - date_from).days > 370:
        raise HTTPException(status_code=400, detail="Choose a date range of 370 days or less")

    requested = []
    for raw_code in competitions.split(","):
        code = raw_code.strip().upper()
        if code and code not in requested:
            requested.append(code)
    if not requested:
        raise HTTPException(status_code=400, detail="Provide at least one competition code")
    if len(requested) > 8:
        raise HTTPException(status_code=400, detail="A maximum of 8 competitions can be tested per request")

    results = []
    for code in requested:
        try:
            report = football_data_backtest(code, date_from, date_to, threshold)
            results.append({"competition": code, "status": "ok", "report": report})
        except HTTPException as exc:
            results.append({
                "competition": code,
                "status": "unavailable",
                "http_status": exc.status_code,
                "error": exc.detail,
            })

    successful = [item["report"] for item in results if item["status"] == "ok"]
    def combine_market(market_key):
        reports = [report[market_key] for report in successful]
        tested = sum(item["matches_tested"] for item in reports)
        picks = sum(item["qualifying_picks"] for item in reports)
        hits = sum(item["hits"] for item in reports)
        misses = sum(item["misses"] for item in reports)
        return {
            "matches_tested": tested,
            "qualifying_picks": picks,
            "coverage_percent": round(picks * 100 / tested, 1) if tested else None,
            "hits": hits,
            "misses": misses,
            "hit_rate_percent": round(hits * 100 / picks, 1) if picks else None,
            "threshold_percent": threshold,
            "note": "Pooled experimental historical results; leagues are also reported separately. Not a calibrated future probability."
        }

    return {
        "provider": "football-data.org",
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "threshold_percent": threshold,
        "requested_competitions": requested,
        "successful_competitions": len(successful),
        "unavailable_competitions": len(results) - len(successful),
        "by_competition": results,
        "combined_summary": {
            "btts_yes": combine_market("btts_yes"),
            "over_1_5": combine_market("over_1_5"),
        },
        "warning": (
            "Experimental historical-frequency baseline only. Pooled league results can hide differences between leagues. "
            "Historical frequencies are not calibrated future probabilities; no betting pick is generated."
        ),
    }


# Backward-compatible API-Football endpoints.
@app.get("/fixtures")
def api_football_fixtures(
    match_date: date = Query(default_factory=date.today),
):
    return af_get("/fixtures", {"date": match_date.isoformat()})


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
        raise HTTPException(
            status_code=502,
            detail="Fixture is missing league/team identifiers",
        )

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
        finished_items = []
        for item in result.get("response", []):
            goals = item.get("goals") or {}
            status = (item.get("fixture") or {}).get("status") or {}
            if (
                status.get("short") in ["FT", "AET", "PEN"]
                and isinstance(goals.get("home"), int)
                and isinstance(goals.get("away"), int)
            ):
                finished_items.append(item)
        finished_items.sort(
            key=lambda item: (item.get("fixture") or {}).get("date") or "",
            reverse=True,
        )
        return finished_items[:20]

    def af_summary(items, team_id, venue=None):
        selected = []
        for item in items:
            teams_item = item.get("teams") or {}
            home_item = teams_item.get("home") or {}
            away_item = teams_item.get("away") or {}
            is_home = home_item.get("id") == team_id
            is_away = away_item.get("id") == team_id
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
                "opponent": (away_item if is_home else home_item).get("name"),
                "goals_for": gf,
                "goals_against": ga,
                "btts": gf > 0 and ga > 0,
                "over_1_5": gf + ga > 1,
            })

        selected.sort(key=lambda item: item.get("date") or "", reverse=True)
        selected = selected[:10]
        n = len(selected)
        btts_count = sum(1 for item in selected if item["btts"])
        over_count = sum(1 for item in selected if item["over_1_5"])
        return {
            "sample_size": n,
            "matches": selected,
            "btts_yes": {
                "count": btts_count,
                "percentage": round(btts_count * 100 / n, 1) if n else None,
            },
            "over_1_5": {
                "count": over_count,
                "percentage": round(over_count * 100 / n, 1) if n else None,
            },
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
            "btts_yes": {
                "estimated_probability_percent": None,
                "minimum_threshold_percent": 80,
                "decision": "NO PICK",
            },
            "over_1_5": {
                "estimated_probability_percent": None,
                "minimum_threshold_percent": 80,
                "decision": "NO PICK",
            },
        },
        "warning": (
            "Historical frequencies are not future probabilities. "
            "No pick is generated from historical percentages alone."
        ),
    }
