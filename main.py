import os
import csv
import io
import base64
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

VERSION = "4.9.1"
SEASON_START = date(2026, 7, 1)
SEASON_END = date(2027, 6, 30)
BANGLADESH_TZ = timezone(timedelta(hours=6))


def current_bangladesh_date() -> date:
    """Return today's date in Bangladesh time (UTC+6)."""
    return datetime.now(BANGLADESH_TZ).date()


app = FastAPI(
    title="GOAL IQ API",
    version=VERSION,
    description=(
        "Experimental football research and chronological backtesting. "
        "Historical frequencies are not calibrated future probabilities."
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
FOOTBALL_DATA_URL = "https://api.football-data.org/v4"
API_FOOTBALL_URL = "https://v3.football.api-sports.io"

# The five leagues used in the pooled Combined Results.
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
    {"code": "BSA", "name": "Brazil Serie A", "country": "Brazil"},
]

MARKETS = {
    "home_team_over_1_5": "Home Team Over 1.5",
    "away_team_over_1_5": "Away Team Over 1.5",
    "at_least_one_team_over_1_5": "At Least One Team Over 1.5",
}
ACTIVE_MARKETS = {
    "at_least_one_team_over_1_5": "At Least One Team Over 1.5",
    "team_wise_over_corners": "Team-wise Over Corners",
}
THRESHOLDS = (80, 85, 90)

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
    max_matches: Optional[int] = 10,
):
    """Summarize team matches; max_matches=None uses every matching match."""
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
        goals_for = score["home"] if is_home else score["away"]
        goals_against = score["away"] if is_home else score["home"]
        selected.append(
            {
                "date": match.get("utcDate"),
                "opponent": (away if is_home else home).get("name"),
                "venue": "HOME" if is_home else "AWAY",
                "goals_for": goals_for,
                "goals_against": goals_against,
                "btts": goals_for > 0 and goals_against > 0,
                "over_1_5": goals_for + goals_against > 1,
                "team_over_1_5": goals_for >= 2,
                "opponent_over_1_5": goals_against >= 2,
                "at_least_one_team_over_1_5": (
                    goals_for >= 2 or goals_against >= 2
                ),
            }
        )

    selected.sort(key=lambda item: item.get("date") or "", reverse=True)
    if max_matches is not None:
        selected = selected[:max_matches]

    sample_size = len(selected)

    def count(key):
        return sum(bool(item[key]) for item in selected)

    def metric(key):
        count_value = count(key)
        return {
            "count": count_value,
            "percentage": (
                round(count_value * 100 / sample_size, 1)
                if sample_size
                else None
            ),
        }

    goals_scored = sum(item["goals_for"] for item in selected)
    goals_conceded = sum(item["goals_against"] for item in selected)

    return {
        "sample_size": sample_size,
        "matches": selected,
        "goals_scored_total": goals_scored,
        "goals_conceded_total": goals_conceded,
        "average_goals_scored": (
            round(goals_scored / sample_size, 2) if sample_size else None
        ),
        "average_goals_conceded": (
            round(goals_conceded / sample_size, 2) if sample_size else None
        ),
        "btts_yes": metric("btts"),
        "over_1_5": metric("over_1_5"),
        "team_over_1_5": metric("team_over_1_5"),
        "opponent_over_1_5": metric("opponent_over_1_5"),
        "at_least_one_team_over_1_5": metric(
            "at_least_one_team_over_1_5"
        ),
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
    """
    Historical-frequency baseline. Uses every eligible prior match
    from the selected season, not only the last ten.
    """
    contexts = [
        summarize_team_matches(history, home_id, max_matches=None),
        summarize_team_matches(history, away_id, max_matches=None),
        summarize_team_matches(history, home_id, "HOME", max_matches=None),
        summarize_team_matches(history, away_id, "AWAY", max_matches=None),
    ]

    minimums = (5, 5, 3, 3)
    if any(
        summary["sample_size"] < minimum
        for summary, minimum in zip(contexts, minimums)
    ):
        return None

    values = []
    for index, summary in enumerate(contexts):
        if market == "home_team_over_1_5":
            key = (
                "team_over_1_5"
                if index in (0, 2)
                else "opponent_over_1_5"
            )
        elif market == "away_team_over_1_5":
            key = (
                "opponent_over_1_5"
                if index in (0, 2)
                else "team_over_1_5"
            )
        else:
            key = "at_least_one_team_over_1_5"

        percentage = summary[key]["percentage"]
        if percentage is None:
            return None
        values.append(percentage / 100.0)

    return sum(values) / len(values)


def market_report(
    rows: List[dict],
    threshold_percent: int,
    total_target_matches: Optional[int] = None,
):
    tested = len(rows)
    selected = [
        row
        for row in rows
        if row["probability"] * 100 >= threshold_percent
    ]
    hits = sum(row["actual"] for row in selected)
    misses = len(selected) - hits

    brier_all = (
        round(
            sum(
                (row["probability"] - row["actual"]) ** 2
                for row in rows
            )
            / tested,
            4,
        )
        if tested
        else None
    )
    brier_picks = (
        round(
            sum(
                (row["probability"] - row["actual"]) ** 2
                for row in selected
            )
            / len(selected),
            4,
        )
        if selected
        else None
    )

    # Coverage denominator is all finished target matches in the date range,
    # including matches that did not meet minimum historical-data requirements.
    coverage_denominator = (
        total_target_matches
        if total_target_matches is not None
        else tested
    )

    return {
        "matches_tested_with_sufficient_history": tested,
        "total_target_finished_matches": coverage_denominator,
        "qualifying_picks": len(selected),
        "coverage_percent": (
            round(
                len(selected) * 100 / coverage_denominator,
                1,
            )
            if coverage_denominator
            else None
        ),
        "research_coverage_percent": (
            round(tested * 100 / coverage_denominator, 1)
            if coverage_denominator
            else None
        ),
        "hits": hits,
        "misses": misses,
        "hit_rate_percent": (
            round(hits * 100 / len(selected), 1)
            if selected
            else None
        ),
        "brier_score_all_tested": brier_all,
        "brier_score_qualifying_picks": brier_picks,
        "threshold_percent": threshold_percent,
        "note": (
            "Historical-rule backtest only; not future accuracy or "
            "a calibrated probability."
        ),
    }


def threshold_sweep(
    rows: List[dict],
    total_target_matches: Optional[int] = None,
):
    return {
        str(threshold): market_report(
            rows,
            threshold,
            total_target_matches,
        )
        for threshold in THRESHOLDS
    }


def calibration_summary(rows: List[dict]):
    bands = [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 101)]
    result = []
    for low, high in bands:
        group = [
            row
            for row in rows
            if low <= row["probability"] * 100 < high
        ]
        result.append(
            {
                "band": f"{low}-{min(high, 100)}%",
                "matches": len(group),
                "mean_estimated_frequency_percent": (
                    round(
                        sum(row["probability"] for row in group)
                        * 100
                        / len(group),
                        1,
                    )
                    if group
                    else None
                ),
                "actual_event_rate_percent": (
                    round(
                        sum(row["actual"] for row in group)
                        * 100
                        / len(group),
                        1,
                    )
                    if group
                    else None
                ),
            }
        )
    return result


def validate_2026_27_range(date_from: date, date_to: date):
    if date_from > date_to:
        raise HTTPException(
            status_code=400,
            detail="dateFrom must be on or before dateTo",
        )
    if date_from < SEASON_START or date_to > SEASON_END:
        raise HTTPException(
            status_code=400,
            detail=(
                "GOAL IQ v3.6.0 backtest is restricted to the "
                "2026-27 season (2026-07-01 through 2027-06-30)."
            ),
        )
    if date_to > current_bangladesh_date():
        raise HTTPException(
            status_code=400,
            detail="dateTo cannot be in the future. Use finished matches only.",
        )


def build_backtest(code: str, date_from: date, date_to: date):
    validate_2026_27_range(date_from, date_to)

    # Always retrieve the 2026-27 season history, beginning on July 1, 2026.
    data = fd_get(
        f"/competitions/{code}/matches",
        {
            "dateFrom": SEASON_START.isoformat(),
            # football-data.org treats dateTo as an exclusive upper bound.
            # Add one day so date_to is included by our local inclusive filter.
            "dateTo": (date_to + timedelta(days=1)).isoformat(),
            "limit": 500,
        },
    )
    all_matches = data.get("matches", [])
    if not isinstance(all_matches, list):
        raise HTTPException(
            status_code=502,
            detail="Unexpected matches response from football-data.org",
        )

    finished = [
        match for match in all_matches if valid_finished_match(match)
    ]
    targets = sorted(
        [
            match
            for match in finished
            if (
                parse_match_day(match)
                and date_from <= parse_match_day(match) <= date_to
            )
        ],
        key=lambda match: match.get("utcDate") or "",
    )

    rows = {key: [] for key in MARKETS}
    skipped = 0

    for target in targets:
        day = parse_match_day(target)
        home = target.get("homeTeam") or {}
        away = target.get("awayTeam") or {}
        score = (target.get("score") or {}).get("fullTime") or {}

        if (
            not day
            or not home.get("id")
            or not away.get("id")
            or not isinstance(score.get("home"), int)
            or not isinstance(score.get("away"), int)
        ):
            skipped += 1
            continue

        # Strictly earlier calendar days prevent same-day information leakage.
        prior = [
            match
            for match in finished
            if (
                parse_match_day(match)
                and SEASON_START <= parse_match_day(match) < day
            )
        ]

        actuals = {
            "home_team_over_1_5": int(score["home"] >= 2),
            "away_team_over_1_5": int(score["away"] >= 2),
            "at_least_one_team_over_1_5": int(
                score["home"] >= 2 or score["away"] >= 2
            ),
        }
        common = {
            "match_id": target.get("id"),
            "date": target.get("utcDate"),
            "home_team": home.get("name"),
            "away_team": away.get("name"),
            "score": f'{score["home"]}-{score["away"]}',
        }

        for key in MARKETS:
            probability = event_probability(
                prior,
                home["id"],
                away["id"],
                key,
            )
            if probability is not None:
                rows[key].append(
                    {
                        **common,
                        "probability": probability,
                        "actual": actuals[key],
                    }
                )

    market_results = {}
    for key, label in MARKETS.items():
        market_rows = rows[key]
        market_results[key] = {
            "label": label,
            "report": market_report(
                market_rows,
                80,
                total_target_matches=len(targets),
            ),
            "threshold_comparison": threshold_sweep(
                market_rows,
                total_target_matches=len(targets),
            ),
            "calibration": calibration_summary(market_rows),
            "sample_rows": market_rows,
        }

    return {
        "provider": "football-data.org",
        "version": VERSION,
        "season": "2026-27",
        "competition": code,
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "history_start_used": SEASON_START.isoformat(),
        "matches_returned_by_provider": len(all_matches),
        "finished_matches_in_history_window": len(finished),
        "target_finished_matches_in_date_range": len(targets),
        "skipped_invalid_targets": skipped,
        "method": (
            "Chronological same-competition 2026-27 season baseline. "
            "All available finished prior matches are used for historical "
            "frequencies. Only matches on strictly earlier calendar days "
            "are used; four team contexts are averaged."
        ),
        "markets": market_results,
        "warning": (
            "Experimental historical frequencies only. They are not "
            "calibrated future probabilities. Provider coverage and plan "
            "limits may restrict data. No guaranteed picks."
        ),
    }


@app.get("/")
def home():
    return {
        "status": "GOAL IQ Backend is running",
        "version": VERSION,
        "season": "2026-27",
        "sportmonks_token_configured": bool(os.getenv("SPORTMONKS_API_TOKEN")),
        "football_data_token_configured": bool(FOOTBALL_DATA_TOKEN),
        "api_football_key_configured": bool(API_FOOTBALL_KEY),
        "active_markets": ACTIVE_MARKETS,
        "btts_enabled": False,
        "corner_data_provider": "Sportmonks",
    }


@app.get("/competitions")
def competitions():
    return {
        "count": len(FREE_COMPETITIONS),
        "competitions": FREE_COMPETITIONS,
        "note": "Provider plan access is not guaranteed.",
    }


@app.get("/fd/fixtures")
def football_data_fixtures(
    match_date: date = Query(default_factory=current_bangladesh_date, alias="date"),
):
    data = fd_get("/matches", {"date": match_date.isoformat()})
    results = []
    for item in data.get("matches", []):
        home = item.get("homeTeam") or {}
        away = item.get("awayTeam") or {}
        competition = item.get("competition") or {}
        full_time = (item.get("score") or {}).get("fullTime") or {}
        results.append(
            {
                "match_id": item.get("id"),
                "date_utc": item.get("utcDate"),
                "status": item.get("status"),
                "competition_code": competition.get("code"),
                "competition": competition.get("name"),
                "home_team": home.get("name"),
                "away_team": away.get("name"),
                "home_team_id": home.get("id"),
                "away_team_id": away.get("id"),
                "home_goals": full_time.get("home"),
                "away_goals": full_time.get("away"),
            }
        )
    return {
        "provider": "football-data.org",
        "date": match_date.isoformat(),
        "results": len(results),
        "response": results,
    }


@app.get("/fd/research/{match_id}")
def football_data_research(match_id: int):
    match = fd_get(f"/matches/{match_id}")
    competition = match.get("competition") or {}
    season = match.get("season") or {}
    home = match.get("homeTeam") or {}
    away = match.get("awayTeam") or {}
    code = competition.get("code")
    home_id = home.get("id")
    away_id = away.get("id")
    kickoff = match.get("utcDate")

    if not all([code, home_id, away_id, kickoff]):
        raise HTTPException(
            status_code=502,
            detail="Match response is missing required fields",
        )

    day = parse_match_day(match)
    if not day:
        raise HTTPException(
            status_code=502,
            detail="Could not read match date",
        )

    history_start = season.get("startDate") or f"{day.year}-01-01"
    history = fd_get(
        f"/competitions/{code}/matches",
        {
            "dateFrom": history_start,
            # dateTo is exclusive; using the match day includes all prior days
            # while excluding the match day itself.
            "dateTo": day.isoformat(),
            "status": "FINISHED",
            "limit": 500,
        },
    ).get("matches", [])

    # Keep the recent-ten display in the match research screen.
    home_recent = summarize_team_matches(history, home_id)
    away_recent = summarize_team_matches(history, away_id)
    home_only = summarize_team_matches(history, home_id, "HOME")
    away_only = summarize_team_matches(history, away_id, "AWAY")

    head_to_head = []
    for old in history:
        old_home = (old.get("homeTeam") or {}).get("id")
        old_away = (old.get("awayTeam") or {}).get("id")
        if {old_home, old_away} == {home_id, away_id} and valid_finished_match(old):
            score = old["score"]["fullTime"]
            head_to_head.append(
                {
                    "date": old.get("utcDate"),
                    "home_team": (old.get("homeTeam") or {}).get("name"),
                    "away_team": (old.get("awayTeam") or {}).get("name"),
                    "score": f'{score["home"]}-{score["away"]}',
                }
            )
    head_to_head = sorted(
        head_to_head,
        key=lambda item: item.get("date") or "",
        reverse=True,
    )[:10]

    sufficient = (
        home_recent["sample_size"] >= 5
        and away_recent["sample_size"] >= 5
        and home_only["sample_size"] >= 3
        and away_only["sample_size"] >= 3
    )
    predictions = {}
    for key in MARKETS:
        predictions[key] = {
            "estimated_probability_percent": None,
            "minimum_threshold_percent": 80,
            "decision": "NO PICK",
            "reason": (
                "No calibrated and independently validated future-probability "
                "model is deployed."
            ),
        }
    predictions["btts_yes"] = {
        "enabled": False,
        "decision": "DISABLED",
        "reason": "BTTS is temporarily disabled by design.",
    }

    return {
        "provider": "football-data.org",
        "match": {
            "match_id": match_id,
            "competition": competition.get("name"),
            "competition_code": code,
            "season_start": season.get("startDate"),
            "season_end": season.get("endDate"),
            "date_utc": kickoff,
            "status": match.get("status"),
            "home_team": home.get("name"),
            "away_team": away.get("name"),
        },
        "research_scope": (
            "Match research summary uses the last ten available team matches; "
            "this display limit does not apply to the backtest calculations."
        ),
        "home_team_recent_10": home_recent,
        "away_team_recent_10": away_recent,
        "home_team_home_only": home_only,
        "away_team_away_only": away_only,
        "head_to_head_last_10": head_to_head,
        "data_quality": {
            "sufficient_for_historical_review": sufficient,
            "minimum_requirements": {
                "each_team_recent_matches": 5,
                "home_team_home_matches": 3,
                "away_team_away_matches": 3,
            },
        },
        "predictions": predictions,
        "warning": (
            "Historical frequencies are not future probabilities. "
            "No live picks are generated from historical percentages alone."
        ),
    }


@app.get("/fd/backtest")
def football_data_backtest(
    competition_code: str = Query(..., min_length=2, max_length=8),
    date_from: date = Query(default=SEASON_START, alias="dateFrom"),
    date_to: date = Query(default_factory=current_bangladesh_date, alias="dateTo"),
    threshold: int = Query(80, ge=50, le=100),
):
    validate_2026_27_range(date_from, date_to)
    result = build_backtest(
        competition_code.upper(),
        date_from,
        date_to,
    )
    for market in result["markets"].values():
        market["report"] = market_report(
            market["sample_rows"],
            threshold,
            total_target_matches=result["target_finished_matches_in_date_range"],
        )
    result["threshold_percent"] = threshold
    return result


@app.get("/fd/backtest/multi")
def football_data_backtest_multi(
    date_from: date = Query(default=SEASON_START, alias="dateFrom"),
    date_to: date = Query(default_factory=current_bangladesh_date, alias="dateTo"),
    threshold: int = Query(80, ge=50, le=100),
):
    validate_2026_27_range(date_from, date_to)

    reports = []
    unavailable = []
    combined_rows = {key: [] for key in MARKETS}
    combined_target_matches = 0
    combined_history_matches = 0

    for competition in FREE_COMPETITIONS[:5]:
        code = competition["code"]
        try:
            result = build_backtest(code, date_from, date_to)
            combined_target_matches += (
                result["target_finished_matches_in_date_range"]
            )
            combined_history_matches += (
                result["finished_matches_in_history_window"]
            )

            for key in MARKETS:
                # Pool every qualifying match-level observation across leagues.
                combined_rows[key].extend(
                    result["markets"][key]["sample_rows"]
                )

            reports.append(
                {
                    "competition": code,
                    "competition_name": competition["name"],
                    "status": "ok",
                    "report": result,
                }
            )
        except HTTPException as exc:
            unavailable.append(
                {
                    "competition": code,
                    "competition_name": competition["name"],
                    "status": "unavailable",
                    "detail": exc.detail,
                }
            )

    combined_market_reports = {}
    for key, label in MARKETS.items():
        pooled_rows = combined_rows[key]
        combined_market_reports[key] = {
            "label": label,
            "report": market_report(
                pooled_rows,
                threshold,
                total_target_matches=combined_target_matches,
            ),
            "threshold_comparison": threshold_sweep(
                pooled_rows,
                total_target_matches=combined_target_matches,
            ),
            "sample_size": len(pooled_rows),
            "sample_rows": pooled_rows,
        }

    return {
        "provider": "football-data.org",
        "version": VERSION,
        "season": "2026-27",
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "threshold_percent": threshold,
        "requested_competitions": [
            item["code"] for item in FREE_COMPETITIONS[:5]
        ],
        "successful_competitions": len(reports),
        "unavailable_competitions": len(unavailable),
        "combined_target_finished_matches": combined_target_matches,
        "combined_finished_matches_in_history_window": combined_history_matches,
        "by_competition": reports,
        "unavailable": unavailable,
        "combined_market_reports": combined_market_reports,
        # Compatibility alias retained for clients built against v3.5.
        "combined_market_reports_by_competition": {
            key: [
                {
                    "competition": league["competition"],
                    **league["report"]["markets"][key]["report"],
                }
                for league in reports
            ]
            for key in MARKETS
        },
        "combined_method": (
            "True pooled calculation: all qualifying match-level observations "
            "from successfully retrieved leagues are combined before hits, "
            "misses, hit rate, and threshold metrics are calculated. "
            "Unavailable leagues are excluded and listed separately."
        ),
        "note": (
            "Coverage = qualifying picks divided by all finished target "
            "matches in successfully retrieved leagues. Research coverage = "
            "matches with sufficient prior history divided by those target "
            "matches. Hit rate = hits divided by qualifying picks."
        ),
        "warning": (
            "Experimental historical baseline only; no calibrated future "
            "probabilities or guaranteed outcomes. A partial league response "
            "is not a complete five-league result."
        ),
    }


# Backward-compatible API-Football endpoints.
@app.get("/fixtures")
def api_football_fixtures(
    match_date: date = Query(default_factory=current_bangladesh_date),
):
    return af_get("/fixtures", {"date": match_date.isoformat()})


@app.get("/research/{fixture_id}")
def api_football_research(fixture_id: int):
    data = af_get("/fixtures", {"id": fixture_id})
    items = data.get("response", [])
    if not items:
        raise HTTPException(status_code=404, detail="Fixture not found")

    fixture = items[0]
    league = fixture.get("league") or {}
    teams = fixture.get("teams") or {}
    home = teams.get("home") or {}
    away = teams.get("away") or {}

    return {
        "provider": "API-Football",
        "fixture_id": fixture_id,
        "league": league.get("name"),
        "home_team": home.get("name"),
        "away_team": away.get("name"),
        "predictions": {
            "home_team_over_1_5": {"decision": "NO PICK"},
            "away_team_over_1_5": {"decision": "NO PICK"},
            "at_least_one_team_over_1_5": {"decision": "NO PICK"},
            "btts_yes": {"decision": "DISABLED"},
        },
        "warning": (
            "Legacy endpoint; football-data.org research is the active source."
        ),
    }


# GOAL IQ v4 Sportmonks integration addon. Merge this file's contents into main.py.
# The addon intentionally keeps the existing football-data.org backtest routes intact.
import os
from datetime import date as _date, datetime as _datetime, timedelta as _timedelta
from typing import Any as _Any, Dict as _Dict, List as _List

SPORTMONKS_TOKEN = os.getenv("SPORTMONKS_API_TOKEN")
SPORTMONKS_URL = "https://api.sportmonks.com/v3/football"
SPORTMONKS_LEAGUES = [
    {"name": "Premier League", "aliases": ["premier league", "english premier league"]},
    {"name": "La Liga", "aliases": ["la liga", "laliga", "primera division"]},
    {"name": "Serie A", "aliases": ["serie a", "italian serie a"]},
    {"name": "Bundesliga", "aliases": ["bundesliga"]},
    {"name": "Ligue 1", "aliases": ["ligue 1", "france ligue 1"]},
]
SPORTMONKS_CORNER_TYPE_ID = 34
SPORTMONKS_FINISHED_STATE_ID = 5


def sm_get(path: str, params: _Dict[str, _Any] | None = None):
    if not SPORTMONKS_TOKEN:
        raise HTTPException(status_code=503, detail="SPORTMONKS_API_TOKEN is missing in Render Environment Variables")
    query = dict(params or {})
    headers = {"Authorization": SPORTMONKS_TOKEN}
    return cached_get(f"{SPORTMONKS_URL}{path}", headers, query)


def _sm_rows(payload):
    data = payload.get("data", []) if isinstance(payload, dict) else []
    if isinstance(data, dict):
        return [data]
    return data if isinstance(data, list) else []


def _sm_unwrap(value):
    if isinstance(value, dict) and "data" in value:
        return value["data"]
    return value


def _sm_leagues():
    # Only leagues visible to the connected subscription are returned by Sportmonks.
    found = []
    for page in range(1, 6):
        payload = sm_get("/leagues", {"include": "currentSeason", "per_page": 50, "page": page})
        found.extend(_sm_rows(payload))
        pagination = payload.get("pagination") or {}
        if not pagination.get("has_more"):
            break
    normalized = []
    for wanted in SPORTMONKS_LEAGUES:
        aliases = [x.casefold() for x in wanted["aliases"]]
        match = next((x for x in found if str(x.get("name", "")).casefold() in aliases), None)
        if not match:
            normalized.append({"name": wanted["name"], "available": False, "reason": "Not visible in the current Sportmonks subscription"})
            continue
        season = _sm_unwrap(match.get("currentSeason") or match.get("currentseason")) or {}
        normalized.append({
            "name": wanted["name"], "league_id": match.get("id"),
            "season_id": season.get("id"), "season": season.get("name"),
            "available": bool(match.get("id") and season.get("id")),
        })
    return normalized


def _sm_participants(fixture):
    participants = _sm_unwrap(fixture.get("participants")) or []
    result = {}
    for team in participants:
        meta = team.get("meta") or {}
        location = str(meta.get("location", "")).lower()
        if location in ("home", "away"):
            result[location] = {"id": team.get("id"), "name": team.get("name")}
    return result


def _sm_scores(fixture, participants):
    scores = _sm_unwrap(fixture.get("scores")) or []
    goals = {}
    for item in scores:
        description = str(item.get("description", "")).upper()
        if description in ("CURRENT", "2ND_HALF"):
            score = item.get("score") or {}
            location = str(score.get("participant", "")).lower()
            value = score.get("goals")
            if location in ("home", "away") and isinstance(value, int):
                goals[location] = value
    if len(goals) != 2:
        # Fallback: use the latest score row per participant, ignoring half-time rows.
        for item in scores:
            score = item.get("score") or {}
            location = str(score.get("participant", "")).lower()
            value = score.get("goals")
            if location in ("home", "away") and isinstance(value, int):
                goals[location] = max(goals.get(location, 0), value)
    return goals if len(goals) == 2 else None


def _sm_statistics(fixture):
    stats = _sm_unwrap(fixture.get("statistics")) or []
    result = {"home": None, "away": None}
    participants = _sm_participants(fixture)
    for stat in stats:
        if stat.get("type_id") != SPORTMONKS_CORNER_TYPE_ID:
            continue
        location = str(stat.get("location", "")).lower()
        value = (stat.get("data") or {}).get("value")
        if location not in ("home", "away"):
            pid = stat.get("participant_id")
            location = next((side for side, team in participants.items() if team.get("id") == pid), "")
        try:
            if location in result and value is not None:
                result[location] = float(value)
        except (TypeError, ValueError):
            pass
    return result


def _sm_completed(fixture):
    state_id = fixture.get("state_id")
    state = _sm_unwrap(fixture.get("state")) or {}
    state_name = str(state.get("name", "")).lower()
    return state_id == SPORTMONKS_FINISHED_STATE_ID or state_name in ("full time", "finished", "after extra time", "after penalties")


def _sm_fixture_summary(fixture, league_name=""):
    participants = _sm_participants(fixture)
    goals = _sm_scores(fixture, participants)
    return {
        "id": fixture.get("id"), "date": fixture.get("starting_at"),
        "home_team": (participants.get("home") or {}).get("name", "Home"),
        "away_team": (participants.get("away") or {}).get("name", "Away"),
        "home_team_id": (participants.get("home") or {}).get("id"),
        "away_team_id": (participants.get("away") or {}).get("id"),
        "competition": league_name or (( _sm_unwrap(fixture.get("league")) or {}).get("name", "League")),
        "status": "FINISHED" if _sm_completed(fixture) else str((_sm_unwrap(fixture.get("state")) or {}).get("name", "SCHEDULED")),
        "home_goals": goals.get("home") if goals else None,
        "away_goals": goals.get("away") if goals else None,
    }


def _sm_fixtures_for_league(league_id, page=1):
    return _sm_rows(sm_get("/fixtures", {
        "filters": f"fixtureLeagues:{league_id};fixtureStates:{SPORTMONKS_FINISHED_STATE_ID}",
        "include": "participants;scores;statistics",
        "per_page": 50, "page": page, "order": "desc",
    }))


def _sm_last_five(team_id, kickoff, league_id):
    target_time = str(kickoff or "")
    chosen = []
    # Sportmonks returns the league's completed fixtures newest-first; paginate until the team has 5 pre-match rows.
    for page in range(1, 9):
        rows = _sm_fixtures_for_league(league_id, page)
        if not rows:
            break
        for fixture in rows:
            if not _sm_completed(fixture):
                continue
            starting = str(fixture.get("starting_at", ""))
            if target_time and starting >= target_time:
                continue
            sides = _sm_participants(fixture)
            home = sides.get("home") or {}
            away = sides.get("away") or {}
            if home.get("id") != team_id and away.get("id") != team_id:
                continue
            goals = _sm_scores(fixture, sides)
            if not goals:
                continue
            is_home = home.get("id") == team_id
            corners = _sm_statistics(fixture)
            gf = goals["home"] if is_home else goals["away"]
            ga = goals["away"] if is_home else goals["home"]
            cf = corners["home"] if is_home else corners["away"]
            ca = corners["away"] if is_home else corners["home"]
            chosen.append({
                "fixture_id": fixture.get("id"), "date": starting,
                "opponent": (away if is_home else home).get("name"),
                "venue": "HOME" if is_home else "AWAY",
                "goals_for": gf, "goals_against": ga,
                "team_over_1_5": gf >= 2,
                "at_least_one_team_over_1_5": gf >= 2 or ga >= 2,
                "corners_for": cf, "corners_against": ca,
            })
        chosen.sort(key=lambda x: x["date"], reverse=True)
        if len(chosen) >= 5:
            break
    return chosen[:5]


def _sm_team_summary(matches):
    def metric(values):
        valid = [x for x in values if x is not None]
        return {"count": sum(1 for x in valid if x), "sample_size": len(valid), "percentage": round(sum(1 for x in valid if x) * 100 / len(valid), 1) if valid else None}
    corner_for = [x["corners_for"] for x in matches if x["corners_for"] is not None]
    corner_against = [x["corners_against"] for x in matches if x["corners_against"] is not None]
    corner_matches = [x for x in matches if x["corners_for"] is not None]
    return {
        "sample_size": len(matches), "matches": matches,
        "goals_scored_total": sum(x["goals_for"] for x in matches),
        "goals_conceded_total": sum(x["goals_against"] for x in matches),
        "team_over_1_5": metric([x["team_over_1_5"] for x in matches]),
        "at_least_one_team_over_1_5": metric([x["at_least_one_team_over_1_5"] for x in matches]),
        "corners_sample_size": len(corner_matches),
        "corners_for_total": sum(corner_for) if corner_for else None,
        "corners_against_total": sum(corner_against) if corner_against else None,
        "average_corners_for": round(sum(corner_for) / len(corner_for), 2) if corner_for else None,
        "average_corners_against": round(sum(corner_against) / len(corner_against), 2) if corner_against else None,
        "over_3_5": metric([x["corners_for"] >= 4 if x["corners_for"] is not None else None for x in matches]),
        "over_4_5": metric([x["corners_for"] >= 5 if x["corners_for"] is not None else None for x in matches]),
        "over_5_5": metric([x["corners_for"] >= 6 if x["corners_for"] is not None else None for x in matches]),
    }


@app.get("/sm/status")
def sportmonks_status():
    leagues = _sm_leagues()
    return {"provider": "Sportmonks", "token_configured": bool(SPORTMONKS_TOKEN), "leagues": leagues,
            "corner_statistic_type_id": SPORTMONKS_CORNER_TYPE_ID,
            "note": "A league is marked available only when it is visible to this subscription and has a current season."}


@app.get("/sm/fixtures")
def sportmonks_fixtures(match_date: _date = Query(default_factory=current_bangladesh_date, alias="date")):
    leagues = _sm_leagues()
    available = [x for x in leagues if x.get("available")]
    if not available:
        raise HTTPException(status_code=502, detail={"message": "None of the five requested leagues are available in this Sportmonks subscription", "leagues": leagues})
    ids = ",".join(str(x["league_id"]) for x in available)
    payload = sm_get(f"/fixtures/date/{match_date.isoformat()}", {
        "filters": f"fixtureLeagues:{ids}", "include": "participants;league;state;scores",
        "per_page": 50,
    })
    league_names = {x["league_id"]: x["name"] for x in available}
    fixtures = []
    for row in _sm_rows(payload):
        league_id = row.get("league_id")
        item = _sm_fixture_summary(row, league_names.get(league_id, "League"))
        if item.get("id"):
            fixtures.append(item)
    return {"provider": "Sportmonks", "date": match_date.isoformat(), "results": len(fixtures), "response": fixtures, "league_status": leagues}


@app.get("/sm/research/{fixture_id}")
def sportmonks_research(fixture_id: int):
    fixture_payload = sm_get(f"/fixtures/{fixture_id}", {"include": "participants;league;season;state;scores"})
    rows = _sm_rows(fixture_payload)
    if not rows:
        raise HTTPException(status_code=404, detail="Fixture not found in Sportmonks")
    fixture = rows[0]
    sides = _sm_participants(fixture)
    home, away = sides.get("home"), sides.get("away")
    league = _sm_unwrap(fixture.get("league")) or {}
    if not home or not away or not league.get("id"):
        raise HTTPException(status_code=502, detail="Fixture is missing team or league data")
    kickoff = fixture.get("starting_at")
    home_rows = _sm_last_five(home["id"], kickoff, league["id"])
    away_rows = _sm_last_five(away["id"], kickoff, league["id"])
    home_summary = _sm_team_summary(home_rows)
    away_summary = _sm_team_summary(away_rows)
    any_two = sum(1 for x in home_rows if x["at_least_one_team_over_1_5"])
    return {
        "provider": "Sportmonks", "fixture_id": fixture_id,
        "match": {"competition": league.get("name"), "date": kickoff, "home_team": home["name"], "away_team": away["name"]},
        "research_scope": "Each team’s five most recent completed matches in this same domestic league, strictly before this fixture. Cup and continental matches excluded.",
        "home_team_last_5": home_summary, "away_team_last_5": away_summary,
        "combined_goal_signal": {"matches_with_at_least_one_team_scoring_2_plus": any_two, "sample_size": len(home_rows), "note": "Home and away teams' recent samples are separate; this combined count is based on the home team's five fixtures only and is shown as context, not a prediction."},
        "markets": {
            "at_least_one_team_over_1_5": {"decision": "RESEARCH ONLY", "home_team_recent_5": home_summary["at_least_one_team_over_1_5"], "away_team_recent_5": away_summary["at_least_one_team_over_1_5"]},
            "team_wise_over_corners": {"thresholds": ["Over 3.5", "Over 4.5", "Over 5.5"], "home_team": {"average_for": home_summary["average_corners_for"], "average_against": home_summary["average_corners_against"], "over_3_5": home_summary["over_3_5"], "over_4_5": home_summary["over_4_5"], "over_5_5": home_summary["over_5_5"], "sample_size": home_summary["corners_sample_size"]}, "away_team": {"average_for": away_summary["average_corners_for"], "average_against": away_summary["average_corners_against"], "over_3_5": away_summary["over_3_5"], "over_4_5": away_summary["over_4_5"], "over_5_5": away_summary["over_5_5"], "sample_size": away_summary["corners_sample_size"]}},
        },
        "data_quality": {"home_matches": len(home_rows), "away_matches": len(away_rows), "home_corner_matches": home_summary["corners_sample_size"], "away_corner_matches": away_summary["corners_sample_size"], "sufficient_for_five_match_review": len(home_rows) == 5 and len(away_rows) == 5},
        "warning": "Historical sample frequencies only. They are not calibrated future probabilities or guaranteed betting picks. Missing corner statistics are excluded from corner denominators, never treated as zero.",
    }


# Open Matchday CSV integration (free, no API key). Data is refreshed upstream daily.
# Source terms: informational/non-commercial use with attribution; see repository README.
OPEN_MATCHDAY_BASE = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"
OPEN_MATCHDAY_LEAGUES = {
    "brazil-serie-a": {"name": "Brazilian Serie A", "folder": "BRA_1_serie-a", "country": "Brazil"},
    "norway-eliteserien": {"name": "Norway Eliteserien", "folder": "NOR_1_eliteserien", "country": "Norway"},
    "la-liga": {"name": "La Liga", "folder": "ESP_1_la-liga", "country": "Spain"},
    "ligue-1": {"name": "Ligue 1", "folder": "FRA_1_ligue-1", "country": "France"},
    "national-league": {"name": "National League", "folder": "ENG_5_national-league", "country": "England"},
    "conference-league": {"name": "UEFA Conference League", "folder": "UEFA_1_conference-league", "country": "Europe"},
}
_om_csv_cache: Dict[str, Any] = {}
_om_csv_expiry: Dict[str, datetime] = {}
OM_CACHE_SECONDS = 900


def _om_read_csv(league_key: str, file_kind: str):
    league = OPEN_MATCHDAY_LEAGUES.get(league_key)
    if not league:
        raise HTTPException(status_code=404, detail="Unknown Open Matchday competition")
    if file_kind not in ("fixtures", "results"):
        raise HTTPException(status_code=400, detail="Invalid Open Matchday file type")
    url = f"{OPEN_MATCHDAY_BASE}/{league['folder']}/{file_kind}_2627.csv"
    now = datetime.now(timezone.utc)
    if url in _om_csv_cache and _om_csv_expiry.get(url, now) > now:
        return _om_csv_cache[url]
    try:
        response = _session.get(url, timeout=25)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Open Matchday connection error: {exc}")
    if response.status_code == 404:
        raise HTTPException(status_code=404, detail=f"Open Matchday has no {file_kind} file for {league['name']}")
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Open Matchday returned HTTP {response.status_code}")
    try:
        rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not parse Open Matchday CSV: {exc}")
    _om_csv_cache[url] = rows
    _om_csv_expiry[url] = now + timedelta(seconds=OM_CACHE_SECONDS)
    return rows


def _om_num(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _om_fixture_key(league_key: str, match_date: str, home: str, away: str) -> str:
    raw = "|".join([league_key, match_date, home, away]).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _om_decode_fixture_key(fixture_key: str):
    try:
        padded = fixture_key + "=" * (-len(fixture_key) % 4)
        parts = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8").split("|", 3)
        if len(parts) != 4 or parts[0] not in OPEN_MATCHDAY_LEAGUES:
            raise ValueError("bad fixture key")
        return parts
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid Open Matchday fixture key")


def _om_completed_rows(league_key: str):
    rows = _om_read_csv(league_key, "results")
    completed = []
    for row in rows:
        day = str(row.get("date") or "")[:10]
        home, away = str(row.get("home") or "").strip(), str(row.get("away") or "").strip()
        hg, ag = _om_num(row.get("ft_home")), _om_num(row.get("ft_away"))
        if len(day) == 10 and home and away and hg is not None and ag is not None:
            completed.append({**row, "date": day, "home": home, "away": away, "ft_home": hg, "ft_away": ag})
    return completed


def _om_team_research(team: str, target_date: str, results: List[dict]):
    prior = []
    team_fold = team.casefold()
    for row in results:
        if row["date"] >= target_date:
            continue
        is_home = row["home"].casefold() == team_fold
        is_away = row["away"].casefold() == team_fold
        if not (is_home or is_away):
            continue
        gf = row["ft_home"] if is_home else row["ft_away"]
        ga = row["ft_away"] if is_home else row["ft_home"]
        cf = _om_num(row.get("home_corners" if is_home else "away_corners"))
        ca = _om_num(row.get("away_corners" if is_home else "home_corners"))
        prior.append({
            "fixture_id": _om_fixture_key("history", row["date"], row["home"], row["away"]),
            "date": row["date"], "opponent": row["away"] if is_home else row["home"],
            "venue": "HOME" if is_home else "AWAY", "goals_for": gf, "goals_against": ga,
            "team_over_1_5": gf >= 2, "at_least_one_team_over_1_5": gf >= 2 or ga >= 2,
            "corners_for": cf, "corners_against": ca,
        })
    prior.sort(key=lambda x: x["date"], reverse=True)
    matches = prior[:5]

    def metric(values):
        valid = [v for v in values if v is not None]
        hits = sum(1 for v in valid if v)
        return {"count": hits, "sample_size": len(valid), "percentage": round(hits * 100 / len(valid), 1) if valid else None}

    corner_rows = [m for m in matches if m["corners_for"] is not None]
    corner_for = [m["corners_for"] for m in corner_rows]
    corner_against = [m["corners_against"] for m in matches if m["corners_against"] is not None]
    return {
        "sample_size": len(matches), "matches": matches,
        "goals_scored_total": sum(m["goals_for"] for m in matches),
        "goals_conceded_total": sum(m["goals_against"] for m in matches),
        "team_over_1_5": metric([m["team_over_1_5"] for m in matches]),
        "at_least_one_team_over_1_5": metric([m["at_least_one_team_over_1_5"] for m in matches]),
        "corners_sample_size": len(corner_rows),
        "corners_for_total": sum(corner_for) if corner_for else None,
        "corners_against_total": sum(corner_against) if corner_against else None,
        "average_corners_for": round(sum(corner_for) / len(corner_for), 2) if corner_for else None,
        "average_corners_against": round(sum(corner_against) / len(corner_against), 2) if corner_against else None,
        "over_3_5": metric([m["corners_for"] >= 4 if m["corners_for"] is not None else None for m in matches]),
        "over_4_5": metric([m["corners_for"] >= 5 if m["corners_for"] is not None else None for m in matches]),
        "over_5_5": metric([m["corners_for"] >= 6 if m["corners_for"] is not None else None for m in matches]),
    }


@app.get("/om/status")
def open_matchday_status():
    status = []
    for key, league in OPEN_MATCHDAY_LEAGUES.items():
        status.append({"key": key, "name": league["name"], "available": True, "provider": "Open Matchday", "corners": "optional"})
    return {"provider": "Open Matchday", "free": True, "api_key_required": False,
            "update_cadence": "Upstream dataset is refreshed daily; this API caches CSVs for 15 minutes.",
            "competitions": status,
            "license_note": "Informational, non-commercial use with attribution only; review source terms before commercial use.",
            "source": "https://github.com/oladeeayo/open-matchday"}


@app.get("/om/fixtures")
def open_matchday_fixtures(match_date: _date = Query(default_factory=current_bangladesh_date, alias="date")):
    day = match_date.isoformat()
    found = []
    unavailable = []
    for key, league in OPEN_MATCHDAY_LEAGUES.items():
        try:
            rows = _om_read_csv(key, "fixtures")
            # Fixtures files contain scheduled games; include matching date only.
            for row in rows:
                if str(row.get("date") or "")[:10] != day:
                    continue
                home, away = str(row.get("home") or "").strip(), str(row.get("away") or "").strip()
                if not home or not away:
                    continue
                found.append({"id": _om_fixture_key(key, day, home, away), "date": day, "kickoff_time": str(row.get("time") or "").strip() or None,
                              "home_team": home, "away_team": away, "competition": league["name"],
                              "status": "SCHEDULED", "home_goals": None, "away_goals": None,
                              "provider": "Open Matchday", "league_key": key})
        except HTTPException as exc:
            unavailable.append({"competition": league["name"], "reason": str(exc.detail)})
    return {"provider": "Open Matchday", "date": day, "results": len(found), "response": found,
            "unavailable": unavailable, "note": "Fixtures refresh with the upstream daily CSV build."}


@app.get("/om/research/{fixture_key}")
def open_matchday_research(fixture_key: str):
    league_key, target_date, home, away = _om_decode_fixture_key(fixture_key)
    results = _om_completed_rows(league_key)
    home_summary = _om_team_research(home, target_date, results)
    away_summary = _om_team_research(away, target_date, results)
    sufficient = home_summary["sample_size"] == 5 and away_summary["sample_size"] == 5
    return {
        "provider": "Open Matchday", "fixture_id": fixture_key,
        "match": {"competition": OPEN_MATCHDAY_LEAGUES[league_key]["name"], "date": target_date, "home_team": home, "away_team": away},
        "research_scope": "Each team's five most recent completed matches in this same competition, strictly before the fixture date. Other competitions are excluded.",
        "home_team_last_5": home_summary, "away_team_last_5": away_summary,
        "combined_goal_signal": {"matches_with_at_least_one_team_scoring_2_plus": home_summary["at_least_one_team_over_1_5"]["count"],
                                 "sample_size": home_summary["at_least_one_team_over_1_5"]["sample_size"],
                                 "note": "This is the home team's own prior-match sample; the away team's sample is reported separately."},
        "markets": {
            "at_least_one_team_over_1_5": {"decision": "RESEARCH ONLY", "home_team_recent_5": home_summary["at_least_one_team_over_1_5"], "away_team_recent_5": away_summary["at_least_one_team_over_1_5"]},
            "team_wise_over_corners": {"thresholds": ["Over 3.5", "Over 4.5", "Over 5.5"],
                "home_team": {"average_for": home_summary["average_corners_for"], "average_against": home_summary["average_corners_against"], "over_3_5": home_summary["over_3_5"], "over_4_5": home_summary["over_4_5"], "over_5_5": home_summary["over_5_5"], "sample_size": home_summary["corners_sample_size"]},
                "away_team": {"average_for": away_summary["average_corners_for"], "average_against": away_summary["average_corners_against"], "over_3_5": away_summary["over_3_5"], "over_4_5": away_summary["over_4_5"], "over_5_5": away_summary["over_5_5"], "sample_size": away_summary["corners_sample_size"]}},
        },
        "data_quality": {"home_matches": home_summary["sample_size"], "away_matches": away_summary["sample_size"],
                         "home_corner_matches": home_summary["corners_sample_size"], "away_corner_matches": away_summary["corners_sample_size"],
                         "sufficient_for_five_match_review": sufficient},
        "warning": "Historical sample frequencies only, not calibrated future probabilities. Corner fields that are blank are MISSING and excluded from corner denominators, never treated as zero. The source dataset is refreshed daily but may have coverage gaps.",
    }

# Public prediction-page adapters. Only public HTML pages are requested.
# Tofiko's public index links to league pages; league pages link to individual
# match previews. The adapter follows those public links and reads the 1X2
# model probabilities shown on each match preview. It does not use private APIs.
PREDICTION_SOURCES = [
    {"key": "tofiko", "name": "Tofiko", "url": "https://tofiko.com/predictions", "discovery_urls": ["https://tofiko.com/predictions"], "markets": ["WIN"], "mode": "PUBLIC_PAGE"},
    {"key": "squawka", "name": "Squawka Signal", "url": "https://www.squawka.com/en/news/", "discovery_urls": ["https://www.squawka.com/en/news/", "https://www.squawka.com/en/bet/football-tips/"], "markets": ["WIN", "BTTS", "OVER_1_5"], "mode": "PUBLIC_ARTICLES"},
    {"key": "matchoutlook", "name": "MatchOutlook", "url": "https://www.matchoutlook.com/todays-football-predictions/", "discovery_urls": ["https://www.matchoutlook.com/todays-football-predictions/", "https://www.matchoutlook.com/"], "markets": ["WIN", "BTTS", "OVER_1_5"], "mode": "PUBLIC_ARTICLES"},
    {"key": "opta", "name": "Opta Analyst", "url": "https://theanalyst.com/articles/opta-football-predictions", "discovery_urls": ["https://theanalyst.com/articles/opta-football-predictions", "https://theanalyst.com/competition/match-preview/articles"], "markets": ["WIN"], "mode": "PUBLIC_ARTICLES"},
]
_prediction_page_cache = {}
_prediction_page_cache_at = {}
_tofiko_match_cache = {}


def _prediction_page_text(html: str) -> str:
    """Extract readable HTML text and useful public JSON payload strings."""
    import json
    import re
    from html import unescape
    pieces = []
    for match in re.finditer(r"(?is)<(script|style|noscript|svg)\b[^>]*>(.*?)</\1>", html):
        tag, body = match.group(1).lower(), match.group(2)
        if tag == "script" and re.search(r'application/ld\+json|application/json|__NEXT_DATA__|__NUXT__|apollo|hydration', match.group(0), re.I):
            try:
                obj = json.loads(body.strip())
                def walk(value):
                    if isinstance(value, dict):
                        for v in value.values(): walk(v)
                    elif isinstance(value, list):
                        for v in value: walk(v)
                    elif isinstance(value, (str, int, float)):
                        pieces.append(str(value))
                walk(obj)
            except Exception:
                pieces.append(re.sub(r"<[^>]+>", " ", body))
    visible = re.sub(r"(?is)<(script|style|noscript|svg)\b.*?</\1>", " ", html)
    visible = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6])>", " ", visible)
    pieces.insert(0, re.sub(r"<[^>]+>", " ", visible))
    return " ".join(unescape(" ".join(pieces)).split())


def _prediction_links(html: str, base_url: str):
    """Extract same-site prediction links from ordinary server-rendered HTML."""
    from html.parser import HTMLParser
    from urllib.parse import urljoin, urlparse
    from html import unescape

    class AnchorParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.items = []
            self.href = None
            self.label = []

        def handle_starttag(self, tag, attrs):
            if tag.lower() == "a":
                self.href = dict(attrs).get("href")
                self.label = []

        def handle_data(self, data):
            if self.href is not None:
                self.label.append(data)

        def handle_endtag(self, tag):
            if tag.lower() == "a" and self.href is not None:
                self.items.append((self.href, " ".join(self.label)))
                self.href = None
                self.label = []

    parser = AnchorParser()
    try:
        parser.feed(html or "")
    except Exception:
        pass

    found = []
    for href, label in parser.items:
        if not href:
            continue
        url = urljoin(base_url, unescape(href)).split("#", 1)[0]
        parsed = urlparse(url)
        if parsed.netloc.lower() not in ("tofiko.com", "www.tofiko.com"):
            continue
        if not parsed.path.startswith("/predictions/"):
            continue
        found.append({"url": url, "label": " ".join(unescape(label).split())})

    # Some pages expose canonical prediction paths in embedded markup rather
    # than normal anchors. Accept only same-site relative paths from this HTML.
    if not found:
        import re
        for raw in re.findall(r"(?:href|url)\s*[:=]\s*[\"\']([^\"\']*/predictions/[^\"\']+)[\"\']", html or "", re.I):
            url = urljoin(base_url, raw.replace("\\/", "/")).split("#", 1)[0]
            parsed = urlparse(url)
            if parsed.netloc.lower() in ("tofiko.com", "www.tofiko.com"):
                found.append({"url": url, "label": ""})

    unique, seen = [], set()
    for item in found:
        if item["url"] not in seen:
            seen.add(item["url"])
            unique.append(item)
    return unique



def _generic_article_links(html: str, base_url: str, source_key: str):
    """Find same-site public prediction/preview articles; never follow off-site links."""
    from html.parser import HTMLParser
    from urllib.parse import urljoin, urlparse
    from html import unescape
    import re

    host = urlparse(base_url).netloc.lower().replace("www.", "")
    class Parser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True); self.items=[]; self.href=None; self.label=[]
        def handle_starttag(self, tag, attrs):
            if tag.lower()=="a": self.href=dict(attrs).get("href"); self.label=[]
        def handle_data(self, data):
            if self.href is not None: self.label.append(data)
        def handle_endtag(self, tag):
            if tag.lower()=="a" and self.href is not None:
                self.items.append((self.href," ".join(self.label))); self.href=None; self.label=[]
    parser=Parser()
    try: parser.feed(html or "")
    except Exception: pass
    out=[]; seen=set()
    for href,label in parser.items:
        if not href: continue
        url=urljoin(base_url,unescape(href)).split("#",1)[0]
        u=urlparse(url); link_host=u.netloc.lower().replace("www.","")
        if link_host != host or u.scheme not in ("http","https"): continue
        path=u.path.lower().rstrip("/")
        if not path or path=="/": continue
        if source_key=="squawka":
            allowed=path.startswith("/en/news/") or path.startswith("/en/bet/")
        elif source_key=="matchoutlook":
            allowed=any(x in path for x in ("prediction","preview","news","football-tips"))
        elif source_key=="opta":
            allowed=path.startswith("/articles/") or "/match-preview/" in path
        else: allowed=False
        label=" ".join(unescape(label).split())
        if not allowed or not re.search(r"predict|preview|tip|bet|match|football|supercomputer",path+" "+label,re.I): continue
        if url not in seen: seen.add(url); out.append({"url":url,"label":label})
    return out

def _public_get(url: str):
    response = _session.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; GOAL-IQ public research reader/1.0)"},
        timeout=18,
    )
    response.raise_for_status()
    if "text/html" not in response.headers.get("content-type", "text/html").lower():
        raise ValueError("Source did not return an HTML page")
    return response.text


def _get_prediction_page(source: dict) -> dict:
    import re
    from urllib.parse import urlparse
    key=source["key"]; now=datetime.now(timezone.utc)
    if key in _prediction_page_cache and (now-_prediction_page_cache_at.get(key,now)).total_seconds()<600:
        return _prediction_page_cache[key]
    result={"key":key,"name":source["name"],"url":source["url"],"status":"UNAVAILABLE",
            "matches_parsed":0,"error":None,"text":"","article_texts":[],"article_links_found":0,
            "articles_scanned":0,"articles_failed":0,"article_errors":[],"attempted_pages":[],
            "page_text_chars":0,"fixture_links":[],"league_links_found":0,"league_pages_scanned":0,
            "league_pages_failed":0,"league_page_errors":[],"fixture_links_found":0}
    successful=[]; errors=[]
    urls=source.get("discovery_urls") or [source["url"]]
    for index_url in urls:
        try:
            html=_public_get(index_url); successful.append(index_url)
            text=_prediction_page_text(html)
            result["text"] += " " + text
            result["attempted_pages"].append({"url":index_url,"status":"PAGE_REACHABLE"})
            if key=="tofiko":
                league_links=[]
                for item in _prediction_links(html,index_url):
                    path=urlparse(item["url"]).path.rstrip("/"); parts=[x for x in path.split("/") if x]
                    if len(parts)==2 and parts[0]=="predictions": league_links.append(item)
                result["league_links_found"] += len(league_links)
                for league in league_links[:20]:
                    try:
                        league_html=_public_get(league["url"]); result["league_pages_scanned"]+=1
                        result["text"] += " " + _prediction_page_text(league_html)
                        for link in _prediction_links(league_html,league["url"]):
                            parts=[x for x in urlparse(link["url"]).path.rstrip("/").split("/") if x]
                            if len(parts)==3 and parts[0]=="predictions" and "-vs-" in parts[-1]:
                                result["fixture_links"].append({"url":link["url"],"label":link["label"],"league_url":league["url"]})
                    except Exception as exc:
                        result["league_pages_failed"]+=1
                        if len(result["league_page_errors"])<5: result["league_page_errors"].append({"url":league["url"],"error":str(exc)[:180]})
                continue
            if source.get("mode")=="PUBLIC_ARTICLES":
                links=_generic_article_links(html,index_url,key)
                for link in links:
                    if link["url"] not in {x["url"] for x in result["article_texts"]}:
                        result["article_texts"].append({"url":link["url"],"label":link["label"],"text":""})
        except Exception as exc:
            err=str(exc)[:220]; errors.append({"url":index_url,"error":err})
            result["attempted_pages"].append({"url":index_url,"status":"UNAVAILABLE","error":err})
    # Fetch a bounded number of same-site article pages; respect HTTP 403/robots/access controls.
    result["article_links_found"]=len(result["article_texts"])
    for article in result["article_texts"][:18]:
        try:
            article["text"]=_prediction_page_text(_public_get(article["url"]))
            result["articles_scanned"]+=1
        except Exception as exc:
            result["articles_failed"]+=1
            if len(result["article_errors"])<5: result["article_errors"].append({"url":article["url"],"error":str(exc)[:180]})
    # MatchOutlook's daily list itself is useful even if its article index is empty.
    result["article_texts"]=[x for x in result["article_texts"] if x.get("text")]
    if key=="tofiko":
        unique=[]; seen=set()
        for item in result["fixture_links"]:
            if item["url"] not in seen: seen.add(item["url"]); unique.append(item)
        result["fixture_links"]=unique; result["fixture_links_found"]=len(unique)
        if not result["league_links_found"]: result["parser_note"]="Landing page loaded, but no public league links were detected."
        elif not unique: result["parser_note"]="League pages loaded, but no public match-preview links were detected."
    if successful:
        result["status"]="PAGE_REACHABLE"
        result["page_text_chars"]=len(result["text"])+sum(len(x.get("text", "")) for x in result["article_texts"])
    else:
        result["error"]="; ".join(x["error"] for x in errors[:3]) or "No public page could be loaded"
    if source.get("mode")=="PUBLIC_ARTICLES" and not result["article_texts"]:
        result["parser_note"]="Index page may load, but no readable public prediction articles were extracted."
    _prediction_page_cache[key]=result; _prediction_page_cache_at[key]=now
    return result

def _team_pos(text: str, team: str):
    import re
    words = [x for x in re.split(r"[^a-z0-9]+", (team or "").lower()) if x]
    if not words:
        return -1
    phrase = " ".join(words)
    if len(phrase) < 3:
        return -1
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text.lower()).start() if re.search(
        r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text.lower()
    ) else -1


def _normal_team_name(value: str) -> str:
    import re
    value = (value or "").lower().replace("&", " and ")
    value = re.sub(r"\b(fc|cf|afc|sc|club|the|football club)\b", " ", value)
    tokens = re.findall(r"[a-z0-9]+", value)
    aliases = {"utd": "united", "man": "manchester", "spurs": "tottenham", "wolves": "wolverhampton"}
    tokens = [aliases.get(token, token) for token in tokens if token not in {"fc", "cf", "afc", "sc"}]
    return " ".join(tokens)


def _team_name_matches(left: str, right: str) -> bool:
    """Conservative name match allowing common FC/United/short-name variants."""
    a = set(_normal_team_name(left).split())
    b = set(_normal_team_name(right).split())
    if not a or not b:
        return False
    if a == b or a.issubset(b) or b.issubset(a):
        return True
    overlap = len(a & b)
    return overlap >= 2 and overlap / max(len(a), len(b)) >= 0.60



def _tofiko_slug_teams(url: str):
    """Read the two team labels from a public Tofiko match-preview URL slug."""
    import re
    from urllib.parse import urlparse
    slug = urlparse(url).path.rstrip("/").split("/")[-1]
    sides = slug.split("-vs-")
    if len(sides) != 2:
        return "", ""
    def clean(value):
        value = value.replace("-", " ").strip()
        value = re.sub(r"\b(u21|u19|women|w)\b", lambda m: m.group(0).upper(), value, flags=re.I)
        return " ".join(value.split()).title()
    return clean(sides[0]), clean(sides[1])


def _tofiko_explicit_date(text: str, target_date: date):
    """Accept only a date explicitly present on the public match page."""
    import re
    from datetime import datetime
    value = text or ""
    iso = re.search(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b", value)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            pass
    month_map = {m.lower(): i for i, m in enumerate(
        ["January","February","March","April","May","June","July","August","September","October","November","December"], 1)}
    month_pattern = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    patterns = [
        rf"\b(\d{{1,2}})\s+{month_pattern}\s+(20\d{{2}})\b",
        rf"\b{month_pattern}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, value, re.I)
        if not m:
            continue
        groups = m.groups()
        if pattern.startswith(r"\b(\d"):
            day, month, year = int(groups[0]), groups[1], int(groups[2])
        else:
            month, day, year = groups[0], int(groups[1]), int(groups[2])
        key = month[:3].lower()
        month_num = next((v for k, v in month_map.items() if k[:3] == key), None)
        if month_num:
            try:
                return date(year, month_num, day)
            except ValueError:
                pass
    # Some public match cards omit the year. Accept a day/month only when it
    # exactly matches the requested date; never infer a different day.
    no_year = re.search(rf"\b(\d{{1,2}})\s+{month_pattern}\b", value, re.I)
    if no_year:
        day, month = int(no_year.group(1)), no_year.group(2)
        month_num = next((v for k, v in month_map.items() if k[:3] == month[:3].lower()), None)
        if month_num == target_date.month and day == target_date.day:
            return target_date
    return None


def _tofiko_native_fixtures(page: dict, match_date: date):
    """Use Tofiko's own public match-preview pages as the fixture source."""
    from urllib.parse import urlparse
    import re
    fixtures, errors, scanned, dated_out = [], [], 0, 0
    links_by_league = {}
    for link in page.get("fixture_links", []):
        league_url = link.get("league_url", "")
        links_by_league.setdefault(league_url, [])
        links_by_league[league_url].append(link)

    # A small, balanced scan per league avoids hammering the public site.
    # Only pages with an explicit matching date are admitted as fixtures.
    max_per_league = 8
    for league_url, links in links_by_league.items():
        for link in links[:max_per_league]:
            if scanned >= 160:
                break
            scanned += 1
            url = link.get("url", "")
            try:
                html = _public_get(url)
                text = _prediction_page_text(html)
                page_date = _tofiko_explicit_date(text, match_date)
                if page_date != match_date:
                    dated_out += 1
                    continue
                home, away = _tofiko_slug_teams(url)
                if not home or not away:
                    continue
                league_slug = urlparse(league_url).path.rstrip("/").split("/")[-1]
                competition = " ".join(x.capitalize() for x in league_slug.replace("-", " ").split())
                fixtures.append({
                    "date": match_date.isoformat(), "home_team": home, "away_team": away,
                    "competition": competition, "provider": "Tofiko public website",
                    "id": url, "source_url": url, "source_text": text,
                    "source_link_label": link.get("label", "")
                })
            except Exception as exc:
                if len(errors) < 12:
                    errors.append({"url": url, "error": str(exc)[:180]})
    unique, seen = [], set()
    for item in fixtures:
        key = (item["home_team"].lower(), item["away_team"].lower(), item["date"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique, {
        "provider": "Tofiko public website", "league_groups": len(links_by_league),
        "fixture_links_available": len(page.get("fixture_links", [])),
        "match_pages_scanned": scanned, "matching_date_pages": len(unique),
        "other_or_unreadable_date_pages": dated_out, "errors": errors
    }


def _tofiko_public_win_pick(fixture: dict):
    """Extract an explicitly labelled home/draw/away probability from Tofiko text."""
    import re
    text = fixture.get("source_text", "")
    # Tofiko states that public match pages expose home/draw/away probabilities.
    patterns = [
        # Current Tofiko match pages publish the model in home/draw/away order,
        # e.g. "Our model 31% / 23% / 46%" beneath the three team labels.
        r"(?:our\s+)?model\s*(?:probabilit(?:y|ies))?\s*[:\-]?\s*(\d{1,2}(?:\.\d+)?)\s*%\s*/\s*(\d{1,2}(?:\.\d+)?)\s*%\s*/\s*(\d{1,2}(?:\.\d+)?)\s*%",
        r"home(?:\s+win)?\s*[:\-]?\s*(\d{1,2}(?:\.\d+)?)\s*%[\s\S]{0,100}?draw\s*[:\-]?\s*(\d{1,2}(?:\.\d+)?)\s*%[\s\S]{0,100}?away(?:\s+win)?\s*[:\-]?\s*(\d{1,2}(?:\.\d+)?)\s*%",
        r"home\s+(\d{1,2}(?:\.\d+)?)\s*%[\s\S]{0,100}?draw\s+(\d{1,2}(?:\.\d+)?)\s*%[\s\S]{0,100}?away\s+(\d{1,2}(?:\.\d+)?)\s*%",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.I)
        if m:
            home_p, draw_p, away_p = map(float, m.groups())
            if all(0 <= x <= 100 for x in (home_p, draw_p, away_p)) and abs(home_p + draw_p + away_p - 100) <= 8:
                if home_p > max(draw_p, away_p):
                    return {"market":"WIN","selection":"HOME","model_probability":home_p}
                if away_p > max(draw_p, home_p):
                    return {"market":"WIN","selection":"AWAY","model_probability":away_p}
                return None
    return None


def _tofiko_match_page(source: dict, page: dict, fixture: dict):
    """Find the public Tofiko preview whose home/away sides match the fixture."""
    from urllib.parse import urlparse
    home = fixture.get("home_team", "")
    away = fixture.get("away_team", "")

    for link in page.get("fixture_links", []):
        slug = urlparse(link["url"]).path.rstrip("/").split("/")[-1]
        sides = slug.split("-vs-")
        matched = False
        if len(sides) == 2:
            left, right = (x.replace("-", " ") for x in sides)
            matched = (_team_name_matches(left, home) and _team_name_matches(right, away)) or (_team_name_matches(right, home) and _team_name_matches(left, away))
        if not matched:
            # Anchor labels sometimes include the full team names while the
            # URL slug uses shortened names. Check each side independently.
            label = link.get("label", "")
            matched = bool(label) and _team_pos(label, home) >= 0 and _team_pos(label, away) >= 0
        if not matched:
            continue

        url = link["url"]
        if url not in _tofiko_match_cache:
            try:
                _tofiko_match_cache[url] = _prediction_page_text(_public_get(url))
            except Exception:
                _tofiko_match_cache[url] = ""
        if _tofiko_match_cache[url]:
            return _tofiko_match_cache[url], url
    return "", ""


def _prediction_for_fixture(source: dict, page: dict, fixture: dict):
    import re
    if page.get("status") != "PAGE_REACHABLE":
        return None

    if source.get("key") == "tofiko":
        pick = _tofiko_public_win_pick(fixture)
        if not pick:
            return None
        selected_team = fixture.get("home_team") if pick["selection"] == "HOME" else fixture.get("away_team")
        return {
            "source": source["name"], "source_url": fixture.get("source_url", ""),
            "market": "WIN", "selection": pick["selection"],
            "selected_team": selected_team,
            "model_probability": pick["model_probability"],
            "evidence": "Tofiko public match page explicitly labels home/draw/away probabilities",
            "snippet": fixture.get("source_text", "")[:420],
        }

    home,away=fixture.get("home_team",""),fixture.get("away_team","")
    units=[]
    if page.get("text"): units.append({"url":source["url"],"text":page["text"]})
    units.extend({"url":a.get("url",source["url"]),"text":a.get("text","")} for a in page.get("article_texts",[]))
    for unit in units:
        text=unit["text"]
        hp,ap=_team_pos(text,home),_team_pos(text,away)
        if hp<0 or ap<0 or abs(hp-ap)>650: continue
        lo=max(0,min(hp,ap)-220); hi=min(len(text),max(hp,ap)+650)
        window=text[lo:hi]; low=window.lower()
        market=selection=evidence=None
        # Prefer explicit published tip labels over generic narrative language.
        if re.search(r"both teams to score|both teams score|\bbtts\b",low):
            market,selection,evidence="BTTS","YES","article explicitly labels Both Teams To Score"
        elif re.search(r"over\s*1\.5(?:\s+goals)?|more than one goal|at least two goals",low):
            market,selection,evidence="OVER_1_5","OVER 1.5","article explicitly labels Over 1.5 goals"
        if not market:
            # Opta's public match prediction cards publish ordered Home/Draw/Away percentages.
            prob_match=re.search(r"win probability:\s*[^%]{0,100}?([0-9]+(?:\.[0-9]+)?)%\s*[^%]{0,80}?([0-9]+(?:\.[0-9]+)?)%\s*[^%]{0,80}?([0-9]+(?:\.[0-9]+)?)%",low)
            if prob_match:
                vals=[float(x) for x in prob_match.groups()]
                if vals[0]>vals[1] and vals[0]>vals[2]: market,selection="WIN","HOME"
                elif vals[2]>vals[1] and vals[2]>vals[0]: market,selection="WIN","AWAY"
                if market: evidence="article publishes explicit three-way win probabilities"
        if not market:
            # Use explicit match-pick wording only; don't interpret generic 'backed' prose.
            if re.search(r"\b(home win|home team to win|hosts to win|home victory)\b",low):
                market,selection,evidence="WIN","HOME","article explicitly predicts a home win"
            elif re.search(r"\b(away win|away team to win|visitors to win|away victory)\b",low):
                market,selection,evidence="WIN","AWAY","article explicitly predicts an away win"
        if market:
            return {"source":source["name"],"source_url":unit["url"],"market":market,
                    "selection":selection,"evidence":evidence,"snippet":window[:420]}
    return None

def _daily_fixture_candidates(match_date: date):
    """Load fixture feeds and retain compact diagnostics without guessing fixtures."""
    fixtures = []
    errors = []
    providers = []
    for provider_name, loader in (("Sportmonks", sportmonks_fixtures), ("Open Matchday", open_matchday_fixtures)):
        try:
            data = loader(match_date)
            rows = data.get("response", []) if isinstance(data, dict) else []
            if not isinstance(rows, list):
                rows = []
            fixtures.extend(rows)
            providers.append({"provider": provider_name, "returned": len(rows),
                              "sample": [{"date": str(x.get("date", ""))[:10],
                                          "home_team": x.get("home_team"), "away_team": x.get("away_team"),
                                          "competition": x.get("competition"), "id": x.get("id")}
                                         for x in rows[:5] if isinstance(x, dict)]})
        except Exception as exc:
            message = str(getattr(exc, "detail", exc))[:220]
            errors.append({"provider": provider_name, "error": message})
            providers.append({"provider": provider_name, "returned": 0, "error": message})
    if not fixtures and not errors:
        errors.append({"provider": "fixture_feeds", "error": "Both fixture providers returned no fixtures for this date; no fixture dates are inferred from prediction pages."})
    unique, seen = [], set()
    invalid_rows = 0
    for f in fixtures:
        if not isinstance(f, dict) or not f.get("home_team") or not f.get("away_team"):
            invalid_rows += 1
            continue
        key = (str(f.get("date", ""))[:10], str(f.get("home_team", "")).lower(), str(f.get("away_team", "")).lower())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    diagnostics = {"provider_counts": providers, "raw_fixture_rows": len(fixtures),
                   "unique_valid_fixtures": len(unique), "invalid_fixture_rows": invalid_rows,
                   "fixture_samples": [{"date": str(x.get("date", ""))[:10],
                                        "home_team": x.get("home_team"), "away_team": x.get("away_team"),
                                        "competition": x.get("competition"), "provider": x.get("provider"),
                                        "id": x.get("id")} for x in unique[:10]]}
    return unique, errors, diagnostics


def _tofiko_fixture_link_diagnostic(page: dict, fixture: dict) -> bool:
    """Check slug/label name matching only; does not fetch or infer a prediction."""
    from urllib.parse import urlparse
    home, away = fixture.get("home_team", ""), fixture.get("away_team", "")
    for link in page.get("fixture_links", []):
        slug = urlparse(link.get("url", "")).path.rstrip("/").split("/")[-1]
        sides = slug.split("-vs-")
        matched = False
        if len(sides) == 2:
            left, right = (x.replace("-", " ") for x in sides)
            matched = ((_team_name_matches(left, home) and _team_name_matches(right, away)) or
                       (_team_name_matches(right, home) and _team_name_matches(left, away)))
        if not matched:
            label = link.get("label", "")
            matched = bool(label) and _team_pos(label, home) >= 0 and _team_pos(label, away) >= 0
        if matched:
            return True
    return False


@app.get("/sources/status")
def prediction_source_status():
    statuses = []
    for source in PREDICTION_SOURCES:
        page = _get_prediction_page(source)
        statuses.append({k: v for k, v in page.items() if k not in ("text", "fixture_links", "article_texts")})
    reachable = sum(1 for x in statuses if x["status"] == "PAGE_REACHABLE")
    return {"version": VERSION, "sources": statuses, "selected_source_count": len(PREDICTION_SOURCES),
            "reachable_public_pages": reachable,
            "note": "PAGE_REACHABLE means the public page loaded; it does not guarantee that every match or market could be parsed. No private or premium endpoints are used."}


@app.get("/predictions")
def daily_best_available_predictions(match_date: date = Query(default_factory=current_bangladesh_date, alias="date")):
    # The selected source pages are current-day public pages, not a historical
    # archive API. Never reuse today's page to claim picks for another date.
    pages = {s["key"]: _get_prediction_page(s) for s in PREDICTION_SOURCES}
    if match_date != current_bangladesh_date():
        source_status = [{"name": pages[s["key"]]["name"], "url": s["url"],
                          "status": pages[s["key"]]["status"], "matches_parsed": 0}
                         for s in PREDICTION_SOURCES]
        return {"date": match_date.isoformat(), "engine": "GOAL IQ Best Available 5",
                "target_slots": [{"market": "WIN", "count": 2}, {"market": "BTTS", "count": 2}, {"market": "OVER_1_5", "count": 1}],
                "selections": [], "ready": False,
                "reachable_public_pages": sum(1 for x in source_status if x["status"] == "PAGE_REACHABLE"),
                "sources": source_status, "fixture_errors": [],
                "message": "The four selected sources expose current-day public prediction pages, not a verified historical-date feed. No picks are shown for a different date.",
                "warning": "Public-page predictions are not official API feeds and may have limited competition coverage. Research scores are not future probabilities."}
    tofiko_page = pages.get("tofiko", {})
    fixtures, tofiko_fixture_diagnostics = _tofiko_native_fixtures(tofiko_page, match_date)
    fixture_errors = [{"provider": "Tofiko public website", "error": x["error"]}
                      for x in tofiko_fixture_diagnostics.get("errors", [])]
    fixture_diagnostics = {
        "fixture_mode": "WEBSITE_ONLY",
        "external_fixture_apis_used": False,
        "primary_fixture_source": "Tofiko public match-preview pages",
        "tofiko": tofiko_fixture_diagnostics,
        "fixture_samples": [{"date": f.get("date"), "home_team": f.get("home_team"),
                             "away_team": f.get("away_team"), "competition": f.get("competition"),
                             "source_url": f.get("source_url")} for f in fixtures[:10]],
    }
    source_by_key = {s["key"]: s for s in PREDICTION_SOURCES}
    candidates = []
    for fixture in fixtures:
        evidence = []
        for key, source in source_by_key.items():
            pick = _prediction_for_fixture(source, pages[key], fixture)
            if pick:
                evidence.append(pick)
        if not evidence:
            continue
        for market in ("WIN", "BTTS", "OVER_1_5"):
            votes = [x for x in evidence if x["market"] == market]
            if votes:
                selections = {x["selection"] for x in votes}
                # For WIN, require agreement on the same side. Do not merge
                # conflicting home/away calls into a false consensus.
                if market == "WIN" and len(selections) > 1:
                    continue
                candidates.append({"date": match_date.isoformat(), "competition": fixture.get("competition"),
                    "home_team": fixture.get("home_team"), "away_team": fixture.get("away_team"),
                    "market": market, "selection": votes[0]["selection"],
                    "research_score": min(100, len(votes) * 25), "source_count": len(votes),
                    "source_evidence": votes, "fixture_provider": fixture.get("provider"),
                    "fixture_id": fixture.get("id")})
    # Fill target slots by source agreement only; never pad with unsupported picks.
    targets = {"WIN": 2, "BTTS": 2, "OVER_1_5": 1}
    selected, used = [], set()
    for market, count in targets.items():
        ranked = sorted((x for x in candidates if x["market"] == market),
                        key=lambda x: (x["research_score"], x["source_count"]), reverse=True)
        taken = 0
        for item in ranked:
            match_key = (item["home_team"], item["away_team"])
            if match_key in used:
                continue
            selected.append(item)
            used.add(match_key)
            taken += 1
            if taken >= count:
                break
    source_status = [{"name": pages[s["key"]]["name"], "url": s["url"],
                      "status": pages[s["key"]]["status"],
                      "matches_parsed": sum(1 for f in fixtures if _prediction_for_fixture(s, pages[s["key"]], f)),
                      "league_links_found": pages[s["key"]].get("league_links_found", 0),
                      "league_pages_scanned": pages[s["key"]].get("league_pages_scanned", 0),
                      "league_pages_failed": pages[s["key"]].get("league_pages_failed", 0),
                      "fixture_links_found": pages[s["key"]].get("fixture_links_found", 0),
                      "article_links_found": pages[s["key"]].get("article_links_found", 0),
                      "articles_scanned": pages[s["key"]].get("articles_scanned", 0),
                      "articles_failed": pages[s["key"]].get("articles_failed", 0),
                      "attempted_pages": pages[s["key"]].get("attempted_pages", []),
                      "article_errors": pages[s["key"]].get("article_errors", []),
                      "parser_note": pages[s["key"]].get("parser_note")}
                     for s in PREDICTION_SOURCES]
    complete = len(selected) == 5
    return {"date": match_date.isoformat(), "engine": "GOAL IQ Best Available 5", "research_mode": "WEBSITE_ONLY",
        "target_slots": [{"market": k, "count": v} for k, v in targets.items()],
        "selections": selected, "ready": complete, "reachable_public_pages": sum(1 for x in source_status if x["status"] == "PAGE_REACHABLE"),
        "sources": source_status, "fixture_errors": fixture_errors,
        "fixture_diagnostics": fixture_diagnostics,
        "message": ("Five selections assembled from public-page evidence. Research score is source agreement, not a calibrated probability." if complete else
                    f"Only {len(selected)} of 5 target slots had verifiable public-source evidence for this date. No unsupported picks were added."),
        "warning": "Daily fixture discovery uses only Tofiko public match-preview pages; Sportmonks and Open Matchday are not used by this engine. Other selected websites contribute only when their public pages/articles are readable. HTTP 403 and access restrictions are never bypassed. Only explicit published predictions are counted; no market is inferred from historical frequency. Research scores are evidence-ranking scores, not future probabilities."}

