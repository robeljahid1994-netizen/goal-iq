import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

VERSION = "3.6.0"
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
        "football_data_token_configured": bool(FOOTBALL_DATA_TOKEN),
        "api_football_key_configured": bool(API_FOOTBALL_KEY),
        "active_markets": MARKETS,
        "btts_enabled": False,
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
