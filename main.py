import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="GOAL IQ API",
    version="3.4",
    description=(
        "GOAL IQ experimental football research and backtesting API. "
        "Historical frequencies are not calibrated future probabilities. "
        "No betting picks are generated."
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
        raise HTTPException(status_code=502, detail=f"Data provider connection error: {exc}")
    if response.status_code >= 400:
        try:
            body = response.json()
        except ValueError:
            body = response.text[:500]
        raise HTTPException(
            status_code=502,
            detail={"provider_status": response.status_code, "provider_error": body},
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


def valid_finished_match(match: dict) -> bool:
    score = (match.get("score") or {}).get("fullTime") or {}
    return (
        match.get("status") == "FINISHED"
        and isinstance(score.get("home"), int)
        and isinstance(score.get("away"), int)
    )


def parse_match_day(match: dict) -> Optional[date]:
    value = match.get("utcDate")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except (ValueError, AttributeError):
        return None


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
        "btts_yes": {"count": btts_count, "percentage": percentage(btts_count)},
        "over_1_5": {"count": over_count, "percentage": percentage(over_count)},
    }


def event_probability(history: List[dict], home_id: int, away_id: int, market: str):
    """Experimental historical-frequency baseline; not a calibrated forecast."""
    home_all = summarize_team_matches(history, home_id)
    away_all = summarize_team_matches(history, away_id)
    home_home = summarize_team_matches(history, home_id, "HOME")
    away_away = summarize_team_matches(history, away_id, "AWAY")
    summaries = [home_all, away_all, home_home, away_away]
    minimums = [5, 5, 3, 3]
    if any(s["sample_size"] < m for s, m in zip(summaries, minimums)):
        return None
    values = [s[market]["percentage"] for s in summaries]
    if any(v is None for v in values):
        return None
    return sum(v / 100.0 for v in values) / 4.0


def market_report(rows: List[dict], threshold_percent: int):
    tested = len(rows)
    selected = [r for r in rows if r["probability"] * 100 >= threshold_percent]
    hits = sum(1 for r in selected if r["actual"] == 1)
    all_brier = (
        sum((r["probability"] - r["actual"]) ** 2 for r in rows) / tested
        if tested else None
    )
    pick_brier = (
        sum((r["probability"] - r["actual"]) ** 2 for r in selected) / len(selected)
        if selected else None
    )
    return {
        "matches_tested": tested,
        "qualifying_picks": len(selected),
        "coverage_percent": round(len(selected) * 100 / tested, 1) if tested else None,
        "hits": hits,
        "misses": len(selected) - hits,
        "hit_rate_percent": round(hits * 100 / len(selected), 1) if selected else None,
        "brier_score_all_tested": round(all_brier, 4) if all_brier is not None else None,
        "brier_score_qualifying_picks": round(pick_brier, 4) if pick_brier is not None else None,
        "threshold_percent": threshold_percent,
        "note": "Experimental historical rule; not calibrated future probability.",
    }


def threshold_sweep(rows: List[dict]):
    return {str(t): market_report(rows, t) for t in (80, 85, 90)}


def calibration_summary(rows: List[dict]):
    bins = [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 101)]
    result = []
    for low, high in bins:
        group = [r for r in rows if low <= r["probability"] * 100 < high]
        n = len(group)
        result.append({
            "probability_band": f"{low}-{high - 1}%",
            "matches": n,
            "average_estimated_probability": (
                round(sum(r["probability"] for r in group) * 100 / n, 1) if n else None
            ),
            "actual_event_rate": (
                round(sum(r["actual"] for r in group) * 100 / n, 1) if n else None
            ),
        })
    return result


def build_backtest(code: str, date_from: date, date_to: date):
    season_start = date(date_from.year, 1, 1) if code == "BSA" else date(
        date_from.year if date_from.month >= 7 else date_from.year - 1, 7, 1
    )
    data = fd_get(
        f"/competitions/{code}/matches",
        {"dateFrom": season_start.isoformat(), "dateTo": date_to.isoformat(), "limit": 500},
    )
    all_matches = data.get("matches", [])
    if not isinstance(all_matches, list):
        raise HTTPException(status_code=502, detail="Unexpected matches response from provider")
    finished = [m for m in all_matches if valid_finished_match(m)]
    targets = [
        m for m in finished
        if (parse_match_day(m) is not None and date_from <= parse_match_day(m) <= date_to)
    ]
    targets.sort(key=lambda m: m.get("utcDate") or "")

    btts_rows, over_rows = [], []
    skipped_reasons = {"insufficient_prior_team_history": 0, "invalid_target_match": 0}

    for target in targets:
        day = parse_match_day(target)
        home = target.get("homeTeam") or {}
        away = target.get("awayTeam") or {}
        home_id, away_id = home.get("id"), away.get("id")
        score = (target.get("score") or {}).get("fullTime") or {}
        if not day or not home_id or not away_id:
            skipped_reasons["invalid_target_match"] += 1
            continue

        prior = [
            m for m in finished
            if parse_match_day(m) is not None and parse_match_day(m) < day
        ]
        bp = event_probability(prior, home_id, away_id, "btts_yes")
        op = event_probability(prior, home_id, away_id, "over_1_5")
        if bp is None or op is None:
            skipped_reasons["insufficient_prior_team_history"] += 1
            continue

        common = {
            "match_id": target.get("id"),
            "date": target.get("utcDate"),
            "home_team": home.get("name"),
            "away_team": away.get("name"),
            "score": f'{score["home"]}-{score["away"]}',
        }
        btts_rows.append({
            **common, "probability": bp,
            "actual": int(score["home"] > 0 and score["away"] > 0),
        })
        over_rows.append({
            **common, "probability": op,
            "actual": int(score["home"] + score["away"] > 1),
        })

    return {
        "provider": "football-data.org",
        "competition": code,
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "history_start_used": season_start.isoformat(),
        "method": (
            "Chronological rolling same-competition historical-frequency baseline; "
            "four contexts averaged: both teams overall and relevant home/away venue."
        ),
        "matches_returned_by_provider": len(all_matches),
        "finished_matches_in_history_window": len(finished),
        "target_finished_matches_in_date_range": len(targets),
        "matches_tested_with_sufficient_history": len(btts_rows),
        "skipped_for_insufficient_history": sum(skipped_reasons.values()),
        "skipped_reasons": skipped_reasons,
        "btts_yes": market_report(btts_rows, 80),
        "over_1_5": market_report(over_rows, 80),
        "threshold_comparison": {
            "btts_yes": threshold_sweep(btts_rows),
            "over_1_5": threshold_sweep(over_rows),
        },
        "calibration": {
            "btts_yes": calibration_summary(btts_rows),
            "over_1_5": calibration_summary(over_rows),
        },
        "sample_rows": {"btts_yes": btts_rows[:30], "over_1_5": over_rows[:30]},
        "warning": (
            "Experimental historical baseline only; not a calibrated future probability model. "
            "Same-day and future matches are excluded. Provider coverage, season assumptions "
            "and the 500-match limit can restrict the dataset. No betting guarantee."
        ),
    }


@app.get("/")
def home():
    return {
        "status": "GOAL IQ Backend is running",
        "version": "3.4",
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
def football_data_fixtures(match_date: date = Query(default_factory=date.today, alias="date")):
    data = fd_get("/matches", {"date": match_date.isoformat()})
    matches = []
    for item in data.get("matches", []):
        home, away = item.get("homeTeam") or {}, item.get("awayTeam") or {}
        comp = item.get("competition") or {}
        score = (item.get("score") or {}).get("fullTime") or {}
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
            "home_goals": score.get("home"),
            "away_goals": score.get("away"),
        })
    return {"provider": "football-data.org", "date": match_date.isoformat(),
            "results": len(matches), "response": matches}


@app.get("/fd/research/{match_id}")
def football_data_research(match_id: int):
    match = fd_get(f"/matches/{match_id}")
    competition, season = match.get("competition") or {}, match.get("season") or {}
    home, away = match.get("homeTeam") or {}, match.get("awayTeam") or {}
    comp_code, home_id, away_id, kickoff = (
        competition.get("code"), home.get("id"), away.get("id"), match.get("utcDate")
    )
    if not comp_code or not home_id or not away_id or not kickoff:
        raise HTTPException(status_code=502, detail="Match response is missing required fields")
    match_day = parse_match_day(match)
    if not match_day:
        raise HTTPException(status_code=502, detail="Could not read match date")
    season_start = season.get("startDate") or f"{match_day.year}-01-01"
    history_data = fd_get(
        f"/competitions/{comp_code}/matches",
        {"dateFrom": season_start, "dateTo": (match_day - timedelta(days=1)).isoformat(),
         "status": "FINISHED", "limit": 500},
    )
    history = history_data.get("matches", [])
    home_all = summarize_team_matches(history, home_id)
    away_all = summarize_team_matches(history, away_id)
    home_home = summarize_team_matches(history, home_id, "HOME")
    away_away = summarize_team_matches(history, away_id, "AWAY")
    h2h = []
    for old in history:
        oh, oa = (old.get("homeTeam") or {}).get("id"), (old.get("awayTeam") or {}).get("id")
        if {oh, oa} == {home_id, away_id} and valid_finished_match(old):
            sc = old["score"]["fullTime"]
            h2h.append({
                "date": old.get("utcDate"),
                "home_team": (old.get("homeTeam") or {}).get("name"),
                "away_team": (old.get("awayTeam") or {}).get("name"),
                "score": f'{sc["home"]}-{sc["away"]}',
            })
    h2h.sort(key=lambda x: x.get("date") or "", reverse=True)
    sufficient = (
        home_all["sample_size"] >= 5 and away_all["sample_size"] >= 5
        and home_home["sample_size"] >= 3 and away_away["sample_size"] >= 3
    )
    no_pick = {
        "estimated_probability_percent": None,
        "minimum_threshold_percent": 80,
        "decision": "NO PICK",
        "reason": "No calibrated and independently validated probability model is deployed.",
    }
    return {
        "provider": "football-data.org",
        "match": {
            "match_id": match_id, "competition": competition.get("name"),
            "competition_code": comp_code, "season_start": season.get("startDate"),
            "season_end": season.get("endDate"), "date_utc": kickoff,
            "status": match.get("status"), "home_team": home.get("name"),
            "away_team": away.get("name"),
        },
        "research_scope": "Same competition and season; finished matches before target match date only.",
        "home_team_recent_10": home_all,
        "away_team_recent_10": away_all,
        "home_team_home_only": home_home,
        "away_team_away_only": away_away,
        "head_to_head_last_10": h2h[:10],
        "data_quality": {
            "sufficient_for_historical_review": sufficient,
            "minimum_requirements": {
                "each_team_recent_matches": 5,
                "home_team_home_matches": 3,
                "away_team_away_matches": 3,
            },
        },
        "predictions": {"btts_yes": no_pick, "over_1_5": no_pick},
        "warning": "Historical frequencies are not future probabilities. No pick is generated from historical percentages alone.",
    }


@app.get("/fd/backtest")
def football_data_backtest(
    competition_code: str = Query(..., min_length=2, max_length=8),
    date_from: date = Query(..., alias="dateFrom"),
    date_to: date = Query(..., alias="dateTo"),
    threshold: int = Query(80, ge=50, le=100),
):
    if date_from > date_to:
        raise HTTPException(status_code=400, detail="dateFrom must be on or before dateTo")
    if (date_to - date_from).days > 370:
        raise HTTPException(status_code=400, detail="Choose a date range of 370 days or less")
    report = build_backtest(competition_code.upper(), date_from, date_to)
    report["threshold_percent"] = threshold
    report["btts_yes"] = market_report(
        _rows_from_sample(report["sample_rows"]["btts_yes"], report), threshold
    ) if False else report["btts_yes"]
    # threshold_comparison always reports fixed 80/85/90 bands; legacy threshold
    # remains as metadata for clients that still send ?threshold=.
    report["requested_threshold_percent"] = threshold
    return report


def _rows_from_sample(sample, report):
    # Kept only for backward compatibility; full rows are evaluated before truncation.
    return sample


@app.get("/fd/backtest/multi")
def football_data_multi_backtest(
    date_from: date = Query(..., alias="dateFrom"),
    date_to: date = Query(..., alias="dateTo"),
    threshold: int = Query(80, ge=50, le=100),
    competitions: str = Query("PL,PD,BL1,FL1,SA", min_length=2, max_length=80),
):
    if date_from > date_to:
        raise HTTPException(status_code=400, detail="dateFrom must be on or before dateTo")
    if (date_to - date_from).days > 370:
        raise HTTPException(status_code=400, detail="Choose a date range of 370 days or less")
    requested = []
    for raw in competitions.split(","):
        code = raw.strip().upper()
        if code and code not in requested:
            requested.append(code)
    if not requested:
        raise HTTPException(status_code=400, detail="Provide at least one competition code")
    if len(requested) > 8:
        raise HTTPException(status_code=400, detail="A maximum of 8 competitions can be tested per request")

    results = []
    for code in requested:
        try:
            report = build_backtest(code, date_from, date_to)
            report["requested_threshold_percent"] = threshold
            results.append({"competition": code, "status": "ok", "report": report})
        except HTTPException as exc:
            results.append({
                "competition": code, "status": "unavailable",
                "http_status": exc.status_code, "error": exc.detail,
            })

    successful = [x["report"] for x in results if x["status"] == "ok"]

    def combine_market(market_key, threshold_value=80):
        reports = [r[market_key] for r in successful]
        tested = sum(r["matches_tested"] for r in reports)
        picks = sum(r["qualifying_picks"] for r in reports)
        hits = sum(r["hits"] for r in reports)
        return {
            "matches_tested": tested,
            "qualifying_picks": picks,
            "coverage_percent": round(picks * 100 / tested, 1) if tested else None,
            "hits": hits,
            "misses": picks - hits,
            "hit_rate_percent": round(hits * 100 / picks, 1) if picks else None,
            "threshold_percent": threshold_value,
            "note": "Pooled experimental historical results; not calibrated future probability.",
        }

    combined_sweep = {}
    for market in ("btts_yes", "over_1_5"):
        combined_sweep[market] = {}
        for t in (80, 85, 90):
            reports = [r["threshold_comparison"][market][str(t)] for r in successful]
            tested = sum(r["matches_tested"] for r in reports)
            picks = sum(r["qualifying_picks"] for r in reports)
            hits = sum(r["hits"] for r in reports)
            combined_sweep[market][str(t)] = {
                "matches_tested": tested,
                "qualifying_picks": picks,
                "coverage_percent": round(picks * 100 / tested, 1) if tested else None,
                "hits": hits,
                "misses": picks - hits,
                "hit_rate_percent": round(hits * 100 / picks, 1) if picks else None,
                "threshold_percent": t,
            }

    return {
        "provider": "football-data.org",
        "version": "3.4",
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
        "combined_threshold_comparison": combined_sweep,
        "warning": (
            "Experimental historical-frequency baseline only. Historical frequencies are not "
            "calibrated future probabilities. Results are not proof of future accuracy or profit. "
            "No betting pick is generated."
        ),
    }


# Backward-compatible API-Football endpoints.
@app.get("/fixtures")
def api_football_fixtures(match_date: date = Query(default_factory=date.today)):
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
    home, away = teams.get("home") or {}, teams.get("away") or {}
    league_id, season = league.get("id"), league.get("season")
    home_id, away_id = home.get("id"), away.get("id")
    if not all([league_id, season, home_id, away_id]):
        raise HTTPException(status_code=502, detail="Fixture is missing league/team identifiers")

    def af_team_history(team_id):
        result = af_get("/fixtures", {
            "team": team_id, "league": league_id, "season": season, "last": 20,
        })
        items = []
        for item in result.get("response", []):
            goals = item.get("goals") or {}
            status = (item.get("fixture") or {}).get("status") or {}
            if status.get("short") in ["FT", "AET", "PEN"] and isinstance(goals.get("home"), int) and isinstance(goals.get("away"), int):
                items.append(item)
        items.sort(key=lambda x: (x.get("fixture") or {}).get("date") or "", reverse=True)
        return items[:20]

    def af_summary(items, team_id, venue=None):
        selected = []
        for item in items:
            ti = item.get("teams") or {}
            hi, ai = ti.get("home") or {}, ti.get("away") or {}
            is_home, is_away = hi.get("id") == team_id, ai.get("id") == team_id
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
                "opponent": (ai if is_home else hi).get("name"),
                "goals_for": gf, "goals_against": ga,
                "btts": gf > 0 and ga > 0, "over_1_5": gf + ga > 1,
            })
        selected.sort(key=lambda x: x.get("date") or "", reverse=True)
        selected = selected[:10]
        n = len(selected)
        b = sum(1 for x in selected if x["btts"])
        o = sum(1 for x in selected if x["over_1_5"])
        return {
            "sample_size": n, "matches": selected,
            "btts_yes": {"count": b, "percentage": round(b * 100 / n, 1) if n else None},
            "over_1_5": {"count": o, "percentage": round(o * 100 / n, 1) if n else None},
        }

    hh, ah = af_team_history(home_id), af_team_history(away_id)
    hs, aws = af_summary(hh, home_id), af_summary(ah, away_id)
    hhome, aaway = af_summary(hh, home_id, "HOME"), af_summary(ah, away_id, "AWAY")
    enough = hs["sample_size"] >= 5 and aws["sample_size"] >= 5 and hhome["sample_size"] >= 3 and aaway["sample_size"] >= 3
    no_pick = {"estimated_probability_percent": None, "minimum_threshold_percent": 80, "decision": "NO PICK"}
    return {
        "provider": "API-Football",
        "match": {
            "fixture_id": fixture_id, "league": league.get("name"), "season": season,
            "home_team": home.get("name"), "away_team": away.get("name"),
            "status": (fixture.get("fixture") or {}).get("status", {}).get("long"),
        },
        "home_team_recent_10": hs, "away_team_recent_10": aws,
        "home_team_home_only": hhome, "away_team_away_only": aaway,
        "data_quality": {"sufficient_for_historical_review": enough},
        "predictions": {"btts_yes": no_pick, "over_1_5": no_pick},
        "warning": "Historical frequencies are not future probabilities. No pick is generated.",
    }
