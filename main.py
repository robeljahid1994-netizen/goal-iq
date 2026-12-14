import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

VERSION = "3.5"
app = FastAPI(
    title="GOAL IQ API",
    version=VERSION,
    description="Experimental football research and chronological backtesting. No calibrated future probabilities or guaranteed picks.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://robeljahid1994-netizen.github.io"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY")
FOOTBALL_DATA_TOKEN = os.getenv("FOOTBALL_DATA_TOKEN")
FOOTBALL_DATA_URL = "https://api.football-data.org/v4"
API_FOOTBALL_URL = "https://v3.football.api-sports.io"

FREE_COMPETITIONS = [
    {"code":"PL","name":"Premier League","country":"England"},
    {"code":"BL1","name":"Bundesliga","country":"Germany"},
    {"code":"PD","name":"La Liga","country":"Spain"},
    {"code":"SA","name":"Serie A","country":"Italy"},
    {"code":"FL1","name":"Ligue 1","country":"France"},
    {"code":"DED","name":"Eredivisie","country":"Netherlands"},
    {"code":"PPL","name":"Primeira Liga","country":"Portugal"},
    {"code":"EL1","name":"Championship","country":"England"},
    {"code":"CL","name":"UEFA Champions League","country":"Europe"},
    {"code":"BSA","name":"Brazil Serie A","country":"Brazil"},
]
MARKETS = {
    "home_team_over_1_5": "Home Team Over 1.5",
    "away_team_over_1_5": "Away Team Over 1.5",
    "at_least_one_team_over_1_5": "At Least One Team Over 1.5",
}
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
        try: body = response.json()
        except ValueError: body = response.text[:500]
        raise HTTPException(status_code=502, detail={"provider_status":response.status_code,"provider_error":body})
    try: data = response.json()
    except ValueError: raise HTTPException(status_code=502, detail="Data provider returned invalid JSON")
    _cache[key] = data
    _cache_expiry[key] = now + timedelta(seconds=CACHE_SECONDS)
    return data

def fd_get(path: str, params: Optional[dict] = None):
    if not FOOTBALL_DATA_TOKEN:
        raise HTTPException(status_code=503, detail="FOOTBALL_DATA_TOKEN is missing in Render Environment Variables")
    return cached_get(f"{FOOTBALL_DATA_URL}{path}", {"X-Auth-Token":FOOTBALL_DATA_TOKEN}, params)

def af_get(path: str, params: Optional[dict] = None):
    if not API_FOOTBALL_KEY:
        raise HTTPException(status_code=503, detail="API_FOOTBALL_KEY is missing in Render Environment Variables")
    return cached_get(f"{API_FOOTBALL_URL}{path}", {"x-apisports-key":API_FOOTBALL_KEY}, params)

def valid_finished_match(match: dict) -> bool:
    score = (match.get("score") or {}).get("fullTime") or {}
    return match.get("status") == "FINISHED" and isinstance(score.get("home"), int) and isinstance(score.get("away"), int)

def summarize_team_matches(matches: List[dict], team_id: int, venue: Optional[str] = None):
    selected = []
    for match in matches:
        if not valid_finished_match(match): continue
        home, away = match.get("homeTeam") or {}, match.get("awayTeam") or {}
        is_home, is_away = home.get("id") == team_id, away.get("id") == team_id
        if not (is_home or is_away): continue
        if venue == "HOME" and not is_home: continue
        if venue == "AWAY" and not is_away: continue
        score = match["score"]["fullTime"]
        gf = score["home"] if is_home else score["away"]
        ga = score["away"] if is_home else score["home"]
        selected.append({
            "date":match.get("utcDate"), "opponent":(away if is_home else home).get("name"),
            "venue":"HOME" if is_home else "AWAY", "goals_for":gf, "goals_against":ga,
            "btts":gf > 0 and ga > 0, "over_1_5":gf + ga > 1,
            "team_over_1_5":gf >= 2, "opponent_over_1_5":ga >= 2,
            "at_least_one_team_over_1_5":gf >= 2 or ga >= 2,
        })
    selected.sort(key=lambda x:x.get("date") or "", reverse=True)
    selected = selected[:10]
    n = len(selected)
    def count(key): return sum(bool(x[key]) for x in selected)
    def metric(key):
        c = count(key)
        return {"count":c, "percentage":round(c*100/n,1) if n else None}
    gf_total = sum(x["goals_for"] for x in selected)
    ga_total = sum(x["goals_against"] for x in selected)
    return {
        "sample_size":n, "matches":selected,
        "goals_scored_total":gf_total, "goals_conceded_total":ga_total,
        "average_goals_scored":round(gf_total/n,2) if n else None,
        "average_goals_conceded":round(ga_total/n,2) if n else None,
        "btts_yes":metric("btts"), "over_1_5":metric("over_1_5"),
        "team_over_1_5":metric("team_over_1_5"),
        "opponent_over_1_5":metric("opponent_over_1_5"),
        "at_least_one_team_over_1_5":metric("at_least_one_team_over_1_5"),
    }

def parse_match_day(match: dict) -> Optional[date]:
    value = match.get("utcDate")
    if not value: return None
    try: return datetime.fromisoformat(value.replace("Z","+00:00")).date()
    except (ValueError, AttributeError): return None

def event_probability(history: List[dict], home_id: int, away_id: int, market: str) -> Optional[float]:
    """Historical-frequency baseline only; not a calibrated forecast."""
    contexts = [
        summarize_team_matches(history, home_id),
        summarize_team_matches(history, away_id),
        summarize_team_matches(history, home_id, "HOME"),
        summarize_team_matches(history, away_id, "AWAY"),
    ]
    if any(s["sample_size"] < minimum for s, minimum in zip(contexts,[5,5,3,3])):
        return None
    values = []
    for index, summary in enumerate(contexts):
        if market == "home_team_over_1_5":
            key = "team_over_1_5" if index in (0,2) else "opponent_over_1_5"
        elif market == "away_team_over_1_5":
            key = "opponent_over_1_5" if index in (0,2) else "team_over_1_5"
        else:
            key = "at_least_one_team_over_1_5"
        value = summary[key]["percentage"]
        if value is None: return None
        values.append(value/100.0)
    return sum(values)/len(values)

def market_report(rows: List[dict], threshold_percent: int):
    tested = len(rows)
    selected = [r for r in rows if r["probability"]*100 >= threshold_percent]
    hits = sum(r["actual"] for r in selected)
    brier_all = round(sum((r["probability"]-r["actual"])**2 for r in rows)/tested,4) if tested else None
    brier_picks = round(sum((r["probability"]-r["actual"])**2 for r in selected)/len(selected),4) if selected else None
    return {
        "matches_tested":tested, "qualifying_picks":len(selected),
        "coverage_percent":round(len(selected)*100/tested,1) if tested else None,
        "hits":hits, "misses":len(selected)-hits,
        "hit_rate_percent":round(hits*100/len(selected),1) if selected else None,
        "brier_score_all_tested":brier_all, "brier_score_qualifying_picks":brier_picks,
        "threshold_percent":threshold_percent,
        "note":"Historical-rule results only; not future accuracy or calibrated probability.",
    }

def threshold_sweep(rows):
    return {str(t):market_report(rows,t) for t in (80,85,90)}

def calibration_summary(rows):
    bands = [(0,50),(50,60),(60,70),(70,80),(80,90),(90,101)]
    result=[]
    for low,high in bands:
        group=[r for r in rows if low <= r["probability"]*100 < high]
        result.append({
            "band":f"{low}-{min(high,100)}%",
            "matches":len(group),
            "mean_estimated_frequency_percent":round(sum(r["probability"] for r in group)*100/len(group),1) if group else None,
            "actual_event_rate_percent":round(sum(r["actual"] for r in group)*100/len(group),1) if group else None,
        })
    return result

def season_start_for(code: str, date_from: date):
    return date(date_from.year,1,1) if code == "BSA" else date(date_from.year if date_from.month >= 7 else date_from.year-1,7,1)

def build_backtest(code: str, date_from: date, date_to: date):
    season_start=season_start_for(code,date_from)
    data=fd_get(f"/competitions/{code}/matches",{"dateFrom":season_start.isoformat(),"dateTo":date_to.isoformat(),"limit":500})
    all_matches=data.get("matches",[])
    if not isinstance(all_matches,list): raise HTTPException(status_code=502,detail="Unexpected matches response")
    finished=[m for m in all_matches if valid_finished_match(m)]
    targets=sorted([m for m in finished if (parse_match_day(m) and date_from <= parse_match_day(m) <= date_to)],key=lambda m:m.get("utcDate") or "")
    rows={k:[] for k in MARKETS}
    skipped=0
    for target in targets:
        day=parse_match_day(target); home=target.get("homeTeam") or {}; away=target.get("awayTeam") or {}
        score=(target.get("score") or {}).get("fullTime") or {}
        if not day or not home.get("id") or not away.get("id"):
            skipped+=1; continue
        prior=[m for m in finished if parse_match_day(m) and parse_match_day(m)<day]
        actuals={
            "home_team_over_1_5":int(score["home"]>=2),
            "away_team_over_1_5":int(score["away"]>=2),
            "at_least_one_team_over_1_5":int(score["home"]>=2 or score["away"]>=2),
        }
        common={"match_id":target.get("id"),"date":target.get("utcDate"),"home_team":home.get("name"),"away_team":away.get("name"),"score":f'{score["home"]}-{score["away"]}'}
        for key in MARKETS:
            probability=event_probability(prior,home["id"],away["id"],key)
            if probability is not None: rows[key].append({**common,"probability":probability,"actual":actuals[key]})
    return {
        "provider":"football-data.org","competition":code,"date_from":date_from.isoformat(),"date_to":date_to.isoformat(),
        "history_start_used":season_start.isoformat(),"matches_returned_by_provider":len(all_matches),
        "finished_matches_in_history_window":len(finished),"target_finished_matches_in_date_range":len(targets),
        "matches_tested_with_sufficient_history":min((len(v) for v in rows.values()),default=0),
        "skipped_invalid_targets":skipped,
        "method":"Chronological same-competition historical baseline. Only finished matches on strictly earlier calendar days are used. Four team contexts are averaged.",
        "markets":{k:{"label":MARKETS[k],"report":market_report(v,80),"threshold_comparison":threshold_sweep(v),"calibration":calibration_summary(v),"sample_rows":v} for k,v in rows.items()},
        "warning":"Experimental historical frequencies only. They are not calibrated future probabilities. Provider coverage, season dates and 500-match limit may restrict data. No guaranteed picks.",
    }

@app.get("/")
def home():
    return {"status":"GOAL IQ Backend is running","version":VERSION,"football_data_token_configured":bool(FOOTBALL_DATA_TOKEN),"api_football_key_configured":bool(API_FOOTBALL_KEY),"active_markets":MARKETS,"btts_enabled":False}

@app.get("/competitions")
def competitions():
    return {"count":len(FREE_COMPETITIONS),"competitions":FREE_COMPETITIONS,"note":"Provider plan access is not guaranteed."}

@app.get("/fd/fixtures")
def football_data_fixtures(match_date: date = Query(default_factory=date.today,alias="date")):
    data=fd_get("/matches",{"date":match_date.isoformat()})
    results=[]
    for item in data.get("matches",[]):
        home=item.get("homeTeam") or {}; away=item.get("awayTeam") or {}; comp=item.get("competition") or {}
        full=((item.get("score") or {}).get("fullTime") or {})
        results.append({"match_id":item.get("id"),"date_utc":item.get("utcDate"),"status":item.get("status"),"competition_code":comp.get("code"),"competition":comp.get("name"),"home_team":home.get("name"),"away_team":away.get("name"),"home_team_id":home.get("id"),"away_team_id":away.get("id"),"home_goals":full.get("home"),"away_goals":full.get("away")})
    return {"provider":"football-data.org","date":match_date.isoformat(),"results":len(results),"response":results}

@app.get("/fd/research/{match_id}")
def football_data_research(match_id:int):
    match=fd_get(f"/matches/{match_id}")
    competition=match.get("competition") or {}; season=match.get("season") or {}
    home=match.get("homeTeam") or {}; away=match.get("awayTeam") or {}
    code=competition.get("code"); hid=home.get("id"); aid=away.get("id"); kickoff=match.get("utcDate")
    if not all([code,hid,aid,kickoff]): raise HTTPException(status_code=502,detail="Match response is missing required fields")
    day=parse_match_day(match)
    if not day: raise HTTPException(status_code=502,detail="Could not read match date")
    start=season.get("startDate") or f"{day.year}-01-01"
    history=fd_get(f"/competitions/{code}/matches",{"dateFrom":start,"dateTo":(day-timedelta(days=1)).isoformat(),"status":"FINISHED","limit":500}).get("matches",[])
    ha=summarize_team_matches(history,hid); aa=summarize_team_matches(history,aid)
    hh=summarize_team_matches(history,hid,"HOME"); aw=summarize_team_matches(history,aid,"AWAY")
    h2h=[]
    for old in history:
        oh=(old.get("homeTeam") or {}).get("id"); oa=(old.get("awayTeam") or {}).get("id")
        if {oh,oa}=={hid,aid} and valid_finished_match(old):
            sc=old["score"]["fullTime"]
            h2h.append({"date":old.get("utcDate"),"home_team":(old.get("homeTeam") or {}).get("name"),"away_team":(old.get("awayTeam") or {}).get("name"),"score":f'{sc["home"]}-{sc["away"]}'})
    h2h=sorted(h2h,key=lambda x:x.get("date") or "",reverse=True)[:10]
    sufficient=ha["sample_size"]>=5 and aa["sample_size"]>=5 and hh["sample_size"]>=3 and aw["sample_size"]>=3
    predictions={}
    for key in MARKETS:
        predictions[key]={"estimated_probability_percent":None,"minimum_threshold_percent":80,"decision":"NO PICK","reason":"No calibrated and independently validated future-probability model is deployed."}
    predictions["btts_yes"]={"enabled":False,"decision":"DISABLED","reason":"BTTS is temporarily disabled by design."}
    return {
        "provider":"football-data.org",
        "match":{"match_id":match_id,"competition":competition.get("name"),"competition_code":code,"season_start":season.get("startDate"),"season_end":season.get("endDate"),"date_utc":kickoff,"status":match.get("status"),"home_team":home.get("name"),"away_team":away.get("name")},
        "research_scope":"Same competition and season; finished matches strictly before target match day only.",
        "home_team_recent_10":ha,"away_team_recent_10":aa,"home_team_home_only":hh,"away_team_away_only":aw,"head_to_head_last_10":h2h,
        "data_quality":{"sufficient_for_historical_review":sufficient,"minimum_requirements":{"each_team_recent_matches":5,"home_team_home_matches":3,"away_team_away_matches":3}},
        "predictions":predictions,
        "warning":"Historical frequencies are not future probabilities. No live picks are generated from historical percentages alone.",
    }

@app.get("/fd/backtest")
def football_data_backtest(competition_code:str=Query(...,min_length=2,max_length=8),date_from:date=Query(...,alias="dateFrom"),date_to:date=Query(...,alias="dateTo"),threshold:int=Query(80,ge=50,le=100)):
    if date_from>date_to: raise HTTPException(status_code=400,detail="dateFrom must be on or before dateTo")
    if (date_to-date_from).days>370: raise HTTPException(status_code=400,detail="Choose a date range of 370 days or less")
    result=build_backtest(competition_code.upper(),date_from,date_to)
    for item in result["markets"].values(): item["report"]=market_report_from_threshold(item["sample_rows"],threshold)
    result["threshold_percent"]=threshold
    return result

def market_report_from_threshold(rows,threshold):
    return market_report(rows,threshold)

@app.get("/fd/backtest/multi")
def football_data_backtest_multi(date_from:date=Query(...,alias="dateFrom"),date_to:date=Query(...,alias="dateTo"),threshold:int=Query(80,ge=50,le=100)):
    if date_from>date_to: raise HTTPException(status_code=400,detail="dateFrom must be on or before dateTo")
    if (date_to-date_from).days>370: raise HTTPException(status_code=400,detail="Choose a date range of 370 days or less")
    reports=[]; unavailable=[]
    combined={k:[] for k in MARKETS}
    for comp in FREE_COMPETITIONS[:5]:
        code=comp["code"]
        try:
            result=build_backtest(code,date_from,date_to)
            for key in MARKETS:
                rows=result["markets"][key]["sample_rows"]
                # sample_rows are intentionally capped for display; fetch full rows from internal result below
                # Rebuild full rows is avoided; per-competition summary is retained from report.
                report=result["markets"][key]["report"]
                combined[key].append({"competition":code,**report})
            reports.append({"competition":code,"status":"ok","report":result})
        except HTTPException as exc:
            unavailable.append({"competition":code,"status":"unavailable","detail":exc.detail})
    return {
        "provider":"football-data.org","version":VERSION,"date_from":date_from.isoformat(),"date_to":date_to.isoformat(),
        "threshold_percent":threshold,"successful_competitions":len(reports),"unavailable_competitions":len(unavailable),
        "by_competition":reports,"unavailable":unavailable,
        "combined_market_reports_by_competition":combined,
        "note":"Per-league results are reported separately. Do not pool hit rates without pooling the underlying full match-level observations.",
        "warning":"Experimental historical baseline only; no calibrated future probabilities or guaranteed outcomes.",
    }

# Backward-compatible API-Football endpoints
@app.get("/fixtures")
def api_football_fixtures(match_date:date=Query(default_factory=date.today)):
    return af_get("/fixtures",{"date":match_date.isoformat()})

@app.get("/research/{fixture_id}")
def api_football_research(fixture_id:int):
    data=af_get("/fixtures",{"id":fixture_id})
    items=data.get("response",[])
    if not items: raise HTTPException(status_code=404,detail="Fixture not found")
    fixture=items[0]; league=fixture.get("league") or {}; teams=fixture.get("teams") or {}
    home=teams.get("home") or {}; away=teams.get("away") or {}
    return {"provider":"API-Football","fixture_id":fixture_id,"league":league.get("name"),"home_team":home.get("name"),"away_team":away.get("name"),"predictions":{"home_team_over_1_5":{"decision":"NO PICK"},"away_team_over_1_5":{"decision":"NO PICK"},"at_least_one_team_over_1_5":{"decision":"NO PICK"},"btts_yes":{"decision":"DISABLED"}},"warning":"Legacy endpoint; football-data.org research is the active source."}
