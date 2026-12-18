import os
import time
import json
import hashlib
import math
import logging
import re
import unicodedata
import threading
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from flask import Flask, jsonify, request
from dotenv import load_dotenv

# v26 stable fast-command state
_FAST_STATE = {
    "last_scan_signature": None,
    "last_scan_time": None,
    "last_check_time": None,
    "last_check_signature": None,
}
_FAST_CACHE_TTL = 25

def _fast_signature(value):
    try:
        return hashlib.sha256(
            json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
    except Exception:
        return str(value)[:200]


def _check_changes(current_payload):
    sig = _fast_signature(current_payload)
    previous = _FAST_STATE.get("last_check_signature")
    changed = previous is not None and previous != sig
    _FAST_STATE["last_check_signature"] = sig
    _FAST_STATE["last_check_time"] = now()
    return changed, sig


def _fast_reply(send, chat_id, message):
    send(message, chat_id)


# ============================================================
# MASTER OF AI v5
# Multi-source football predictor:
#   1) Football-Data.co.uk -> historical/current CSV data
#   2) API-Football -> small fallback for fixtures only
#   3) Local CSV cache -> no repeated downloads
#
# IMPORTANT:
# - Never put API keys directly in this file.
# - Put them in Render Environment Variables / .env locally.
# - This is a statistical predictor, NOT a guarantee of results.
# ============================================================

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

load_dotenv(ROOT / ".env")

# ---------------- CONFIG ----------------
API_KEY = os.getenv("API_FOOTBALL_KEY", "").strip()
# FlashScore history via Apify. Bookmaker odds returned by the actor are NEVER
# used by the prediction engine. The integration reads only match results/H2H.
APIFY_TOKEN = os.getenv("APIFY_TOKEN", "").strip()
APIFY_ACTOR_ID = os.getenv("APIFY_ACTOR_ID", "statanow/flashscore-scraper-live").strip()
APIFY_HISTORY_ENABLED = os.getenv("APIFY_HISTORY_ENABLED", "1").lower() in ("1", "true", "yes", "on")
APIFY_HISTORY_REFRESH_HOURS = float(os.getenv("APIFY_HISTORY_REFRESH_HOURS", "24"))
APIFY_HISTORY_YEAR = int(os.getenv("APIFY_HISTORY_YEAR", "2020"))
APIFY_DAY_OFFSETS = [x.strip() for x in os.getenv("APIFY_DAY_OFFSETS", "0,1").split(",") if x.strip()]
APIFY_TIMEOUT = int(os.getenv("APIFY_TIMEOUT", "1800"))
TSDB_KEY = os.getenv("THESPORTSDB_API_KEY", "123").strip() or "123"
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()

TZ = os.getenv("TIMEZONE", "Europe/Warsaw")
SCAN = int(os.getenv("SCAN_MINUTES", "120"))
AUTO_SCAN = os.getenv("AUTO_SCAN", "1").lower() in ("1", "true", "yes", "on")
# Automatic daily delivery window (Europe/Warsaw by default): 09:00 through 20:00.
AUTO_SEND_HOURS = tuple(
    int(x.strip()) for x in os.getenv(
        "AUTO_SEND_HOURS", "9,10,11,12,13,14,15,16,17,18,19,20"
    ).split(",") if x.strip()
)
MARKET_MIN_PROB = float(os.getenv("MARKET_MIN_PROB", "0.72"))
MARKET_STRONG_PROB = float(os.getenv("MARKET_STRONG_PROB", "0.78"))
MARKET_MAX_LEGS = int(os.getenv("MARKET_MAX_LEGS", "7"))
# TEST MODE: /typy shows the best markets found even when no market
# reaches the production AKO threshold. This is for validation/backtesting.
TEST_MODE = os.getenv("TEST_MODE", "1").lower() in ("1", "true", "yes", "on")
TEST_TOP_MARKETS = int(os.getenv("TEST_TOP_MARKETS", "10"))
EXACT_WATCH_INTERVAL_MINUTES = int(os.getenv("EXACT_WATCH_INTERVAL_MINUTES", "30"))
EXACT_WATCH_TOP_SCORES = int(os.getenv("EXACT_WATCH_TOP_SCORES", "5"))
EXACT_WATCH_INTERNAL_SCORES = int(os.getenv("EXACT_WATCH_INTERNAL_SCORES", "14"))
EXACT_SCORE_MAX_GOALS = int(os.getenv("EXACT_SCORE_MAX_GOALS", "9"))
EXACT_LONG_TAIL_MIN_TOTAL = int(os.getenv("EXACT_LONG_TAIL_MIN_TOTAL", "4"))
EXACT_LONG_TAIL_MIN_RELATIVE = float(os.getenv("EXACT_LONG_TAIL_MIN_RELATIVE", "0.28"))
EXACT_LONG_TAIL_MAX_BOOST = float(os.getenv("EXACT_LONG_TAIL_MAX_BOOST", "1.35"))
EXACT_WATCH_RANK_BLEND = os.getenv("EXACT_WATCH_RANK_BLEND", "1").lower() in ("1", "true", "yes", "on")
EXACT_WATCH_CONTEXT_STRENGTH = float(os.getenv("EXACT_WATCH_CONTEXT_STRENGTH", "0.12"))
EXACT_WATCH_DIXON_COLES_RHO = float(os.getenv("EXACT_WATCH_DIXON_COLES_RHO", "-0.08"))
EXACT_WATCH_CALIBRATION_FILE = DATA / "exact_watch_calibration.json"
EXACT_WATCH_TOP_COMBINATIONS = int(os.getenv("EXACT_WATCH_TOP_COMBINATIONS", "7"))
# EXACT DOUBLE INTELLIGENCE: stricter ensemble selection inspired by the
# observed "five independent double coupons" workflow. No bookmaker odds.
EXACT_ENGINE_VERSION = "71.0-FROSINONE-LAZIO-LECCE-INTER-USER-H2H-STATS"
EXACT_SCORE_ENSEMBLE_BLEND = float(os.getenv("EXACT_SCORE_ENSEMBLE_BLEND", "0.72"))
EXACT_SCORE_CALIBRATION_WEIGHT = float(os.getenv("EXACT_SCORE_CALIBRATION_WEIGHT", "0.10"))
EXACT_SCORE_MIN_FIXTURE_QUALITY = float(os.getenv("EXACT_SCORE_MIN_FIXTURE_QUALITY", "0.085"))
EXACT_PAIR_MIN_STRENGTH = float(os.getenv("EXACT_PAIR_MIN_STRENGTH", "0.018"))
# Adaptive exact-score gate: exact-score probabilities are naturally much lower
# than 1X2/goal-market probabilities. Do not require an unrealistically high
# product of two single-score probabilities.
EXACT_PAIR_SOFT_STRENGTH = float(os.getenv("EXACT_PAIR_SOFT_STRENGTH", "0.012"))
EXACT_PAIR_DIVERSITY_PENALTY = float(os.getenv("EXACT_PAIR_DIVERSITY_PENALTY", "0.10"))
EXACT_ENGINE_MAX_SCORE_GOALS = int(os.getenv("EXACT_ENGINE_MAX_SCORE_GOALS", "7"))
# v15: reverse-engineered presentation/selection style from observed public examples: BASELINE -> AI RANKING -> AI LIFT -> TOP3 -> TOP5 DOUBLE.
# Baseline is a pure Poisson score probability; AI ranking adds the existing
# empirical/Dixon-Coles/context/history ensemble. No bookmaker odds are used.
EXACT_V13_AI_LIFT_WEIGHT = float(os.getenv("EXACT_V13_AI_LIFT_WEIGHT", "0.16"))
EXACT_V13_STABILITY_WEIGHT = float(os.getenv("EXACT_V13_STABILITY_WEIGHT", "0.18"))
EXACT_V13_LIFT_CAP = float(os.getenv("EXACT_V13_LIFT_CAP", "1.60"))
EXACT_V13_TOP3_MASS_WEIGHT = float(os.getenv("EXACT_V13_TOP3_MASS_WEIGHT", "0.10"))
# v15: extra independent signals. They are used only when the historical
# dataset actually contains the corresponding columns.
EXACT_V15_XG_WEIGHT = float(os.getenv("EXACT_V15_XG_WEIGHT", "0.16"))
EXACT_V15_RECENCY_WEIGHT = float(os.getenv("EXACT_V15_RECENCY_WEIGHT", "0.18"))
EXACT_V15_MONTE_CARLO_SIMS = int(os.getenv("EXACT_V15_MONTE_CARLO_SIMS", "12000"))
EXACT_V15_BAYES_SHRINK = float(os.getenv("EXACT_V15_BAYES_SHRINK", "0.18"))
EXACT_V15_FORM_STABILITY_WEIGHT = float(os.getenv("EXACT_V15_FORM_STABILITY_WEIGHT", "0.12"))
# v26: advanced signals discussed as plausible extensions of the observed
# "baseline -> AI ranking" design. They never invent unavailable data.
EXACT_V17_LINEUP_WEIGHT = float(os.getenv("EXACT_V17_LINEUP_WEIGHT", "0.10"))
EXACT_V17_STYLE_WEIGHT = float(os.getenv("EXACT_V17_STYLE_WEIGHT", "0.08"))
EXACT_V17_STRENGTH_WEIGHT = float(os.getenv("EXACT_V17_STRENGTH_WEIGHT", "0.10"))
EXACT_V17_CALIBRATION_WEIGHT = float(os.getenv("EXACT_V17_CALIBRATION_WEIGHT", "0.12"))
EXACT_V17_LATE_SIGNAL_WEIGHT = float(os.getenv("EXACT_V17_LATE_SIGNAL_WEIGHT", "0.10"))
EXACT_WATCH_STATE = DATA / "exact_watch_state_frosinone_lazio_lecce_inter_v680.json"

# Safety: never allow the bot to intentionally use more than this many
# API-Football requests in one UTC day.
API_DAILY_BUDGET = int(os.getenv("API_DAILY_BUDGET", "100"))
# Rezerwujemy część limitu wyłącznie na historię 4 ręcznie wskazanych drużyn.
API_HISTORY_RESERVE = int(os.getenv("API_HISTORY_RESERVE", "50"))
API_MIN_INTERVAL = float(os.getenv("API_MIN_INTERVAL", "3.0"))

# UEFA-first intelligence mode.
# 3 = Champions League, 2 = Europa League, 1 = Conference League.
UEFA_PRIORITY_ENABLED = os.getenv("UEFA_PRIORITY_ENABLED", "1").lower() in ("1", "true", "yes", "on")
UEFA_STRICT_FOCUS = os.getenv("UEFA_STRICT_FOCUS", "1").lower() in ("1", "true", "yes", "on")
UEFA_REPLACEMENT_TIER_LOCK = os.getenv("UEFA_REPLACEMENT_TIER_LOCK", "1").lower() in ("1", "true", "yes", "on")
HISTORY_SEASONS = int(os.getenv("HISTORY_SEASONS", "12"))
MAX_DAILY_SIGNAL_UPDATES = int(os.getenv("MAX_DAILY_SIGNAL_UPDATES", "5"))

MAXM = int(os.getenv("MAX_MATCHES", "2"))
MINP = float(os.getenv("MIN_SCORE_PROB", "0.05"))

# STRICT EXACT-SCORE MODE
# - The active coupon is always exactly 2 matches.
# - Both legs are exact-score predictions.
# - The same 2 fixtures are kept while they remain upcoming.
# - A later signal is accepted only when BOTH legs remain at least as strong
#   as the current pair and at least one leg becomes meaningfully stronger.
# - Weak exact-score candidates are rejected and never announced.
EXACT_SCORE_MIN_PROB = float(os.getenv("EXACT_SCORE_MIN_PROB", "0.10"))
EXACT_SCORE_MIN_AGREEMENT = float(os.getenv("EXACT_SCORE_MIN_AGREEMENT", "0.75"))
EXACT_SCORE_MIN_EDGE = float(os.getenv("EXACT_SCORE_MIN_EDGE", "0.02"))
EXACT_SCORE_HISTORY_MIN = int(os.getenv("EXACT_SCORE_HISTORY_MIN", "6"))
EXACT_SCORE_MIN_MARGIN = float(os.getenv("EXACT_SCORE_MIN_MARGIN", "0.008"))
EXACT_PAIR_REPLACEMENT_EDGE = float(os.getenv("EXACT_PAIR_REPLACEMENT_EDGE", "0.02"))
DIAGNOSTIC_LIMIT = int(os.getenv("DIAGNOSTIC_LIMIT", "5"))

# Exact-score signal strength tiers.
STRONG_SIGNAL_P = 0.75
VERY_STRONG_SIGNAL_P = 0.85
INCREDIBLE_SIGNAL_P = 0.92

# User requested a fixed hourly check.
SIGNAL_CHECK_MINUTES = 60

# Current season is determined automatically:
# football season 2026/27 => 2026
CURRENT_SEASON = int(os.getenv("CURRENT_SEASON", str(datetime.now().year)))

# Football-Data league codes.
# Champions League is intentionally NOT included here because
# Football-Data's standard league CSVs do not cover every competition.
FD_LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "I1": "Serie A",
    "I2": "Serie B",
    "D1": "Bundesliga",
    "D2": "2. Bundesliga",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "P1": "Primeira Liga",
    "B1": "Belgian Pro League",
    "G1": "Greece",
    "T1": "Turkey",
    "HR1": "Croatia",
    "SC0": "Scottish Premiership",
    "PL": "Poland",
}

# API-Football IDs corresponding to the old project.
# They are used ONLY as a fallback for fixtures.
API_LEAGUES = {
    39: "Premier League",
    140: "La Liga",
    135: "Serie A",
    78: "Bundesliga",
    61: "Ligue 1",
    88: "Eredivisie",
    94: "Primeira Liga",
    106: "Ekstraklasa",
    210: "Croatia HNL",
    2: "UEFA Champions League",
    3: "UEFA Europa League",
    848: "UEFA Europa Conference League",
    128: "Argentina Primera Division",
    129: "Argentina Primera Nacional",
    130: "Argentina Primera B",
}

# Normalized competition tiers used by the selector.
UEFA_COMPETITION_TIERS = {
    "uefa champions league": 3,
    "champions league": 3,
    "uefa europa league": 2,
    "europa league": 2,
    "uefa europa conference league": 1,
    "uefa conference league": 1,
    "europa conference league": 1,
    "conference league": 1,
}

NON_UEFA_TIER = 0

BASE_API = "https://v3.football.api-sports.io"
FD_BASE = "https://www.football-data.co.uk/mmz4281"

log = logging.getLogger("master_of_ai")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

_api_lock = threading.Lock()
_api_last_call = 0.0
_api_used_file = DATA / "api_usage.json"

HISTORY_CACHE = DATA / "master_history_frosinone_lazio_lecce_inter_v680.csv"
FIXTURE_CACHE = DATA / "upcoming_frosinone_lazio_lecce_inter_v680.csv"
TSDB_HISTORY_CACHE = DATA / "tsdb_team_history.csv"
APIFY_HISTORY_CACHE = DATA / "flashscore_apify_frosinone_lazio_lecce_inter_v680.csv"
APIFY_RUN_STATE = DATA / "flashscore_apify_frosinone_lazio_lecce_inter_run_v680.json"
PREDICTIONS_LOG = DATA / "predictions.csv"
LAST_COUPON = DATA / "last_coupon_frosinone_lazio_lecce_inter_v680.json"
LAST_SIGNAL = DATA / "last_signal_frosinone_lazio_lecce_inter_v680.json"
EXACT_PAIR_STATE = DATA / "exact_pair_state_frosinone_lazio_lecce_inter_v680.json"
REJECTION_LOG = DATA / "rejected_signals.csv"
DAILY_SIGNAL_STATE = DATA / "daily_signal_state_frosinone_lazio_lecce_inter_v680.json"
AUTO_SLOT_STATE = DATA / "auto_slot_state.json"

HISTORY_CACHE_HOURS = int(os.getenv("HISTORY_CACHE_HOURS", "12"))
FIXTURE_CACHE_MINUTES = int(os.getenv("FIXTURE_CACHE_MINUTES", "15"))
TSDB_DAYS_AHEAD = int(os.getenv("TSDB_DAYS_AHEAD", "7"))
# Do not reject a real fixture merely because a team has little/no history.
# The predictor already contains sensible league-average priors for this case.
MIN_TEAM_HISTORY = int(os.getenv("MIN_TEAM_HISTORY", "0"))
TSDB_BASE = "https://www.thesportsdb.com/api/v1/json"

# ============================================================
# BASIC HELPERS
# ============================================================

def now():
    return datetime.now(ZoneInfo(TZ))


def season_code(year):
    """2025 -> '2526', 2026 -> '2627'."""
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


# Referee context is from the 2026/27 referee sample, only a tiny bounded
# tempo term is permitted in the goal model. Penalty frequency is not verified;
# 0.18 is retained as a neutral baseline and is explicitly not a measured value.
REFEREE_PROFILES = {
    "frosinone|lazio": {
        "name": "Simone Sozza", "source": "official Lazio appointment + CardStats 2026/27 sample",
        "matches_sample": 5, "cards_per_match": 3.6, "yellow_cards_per_match": 3.6,
        "red_cards_per_match": 0.20, "fouls_per_match": 19.0,
        "penalties_per_match": 0.18, "penalties_verified": False,
        "style": "próba 5 meczów 2026/27: ok. 3,6 kartki i 19,0 faulu na mecz; brak potwierdzonej średniej karnych",
    },
    "lecce|internazionale": {
        "name": "Juan Luca Sacchi", "source": "official Lecce appointment + CardStats 2026/27 sample",
        "matches_sample": 6, "cards_per_match": 3.3, "yellow_cards_per_match": 3.3,
        "red_cards_per_match": 0.17, "fouls_per_match": 20.2,
        "penalties_per_match": 0.18, "penalties_verified": False,
        "style": "próba 6 meczów 2026/27: ok. 3,3 kartki i 20,2 faulu na mecz; brak potwierdzonej średniej karnych",
    },
}
FIXTURE_REFEREES = {
    "frosinone|lazio": "Simone Sozza",
    "lecce|internazionale": "Juan Luca Sacchi",
}

def _referee_context(home, away):
    key = f"{norm_team(home)}|{norm_team(away)}"
    profile = REFEREE_PROFILES.get(key)
    return dict(profile) if profile else {"name": FIXTURE_REFEREES.get(key), "available": False}


def norm_team(name):
    """Normalizes team names so different sources can be matched."""
    if not isinstance(name, str):
        return ""
    x = (
        name.lower()
        .replace(" fc", "")
        .replace(" afc", "")
        .replace(" cf", "")
        .replace(" sc", "")
        .replace(" fk", "")
        .replace("  ", " ")
        .strip()
    )
    # Match API/Flashscore/TheSportsDB spellings such as Tristán/Tristan.
    x = "".join(
        ch for ch in unicodedata.normalize("NFKD", x)
        if not unicodedata.combining(ch)
    )
    aliases = {
        "man united": "manchester united",
        "man utd": "manchester united",
        "man city": "manchester city",
        "tottenham": "tottenham hotspur",
        "spurs": "tottenham hotspur",
        "wolves": "wolverhampton wanderers",
        "psg": "paris saint-germain",
        "paris sg": "paris saint-germain",
        "inter": "internazionale",
        "internazionale": "internazionale",
        "ath madrid": "atletico madrid",
        "athletic bilbao": "athletic club",
        "ath bilbao": "athletic club",
        "gimnasia y tiro de salta": "gimnasia y tiro",
        "gimnasia y tiro": "gimnasia y tiro",
        "tristan suarez": "tristan suarez",
        "central cordoba santiago del estero": "central cordoba",
        "central cordoba de santiago del estero": "central cordoba",
        "londrina ec": "londrina",
        "londrina pr": "londrina",
        "ponte preta ec": "ponte preta",
        "independiente rivadavia m": "independiente rivadavia",
        "independiente rivadavia (m)": "independiente rivadavia",
        "independiente rivadavia de mendoza": "independiente rivadavia",
        "atletico tucuman": "atletico tucuman",
        "atlético tucumán": "atletico tucuman",
        "atletico tucumán": "atletico tucuman",
        "gremio porto alegre": "gremio",
        "gremio fbpa": "gremio",
        "holland": "netherlands",
        "the netherlands": "netherlands",
        "nederland": "netherlands",
        "deutschland": "germany",
        "norge": "norway",
        "danmark": "denmark",
        "pontepreta": "ponte preta",
        "cologne": "koln",
        "fc cologne": "koln",
        "fc koln": "koln",
        "fc köln": "koln",
        "1. fc koln": "koln",
        "1 fc koln": "koln",
        "1. koln": "koln",
        "koln": "koln",
        "cologne": "koln",
        "ein frankfurt": "eintracht frankfurt",
        "frankfurt": "eintracht frankfurt",
        "eintracht frankfurt": "eintracht frankfurt",
        "frosinone calcio": "frosinone",
        "frosinone": "frosinone",
        "ss lazio": "lazio",
        "s.s. lazio": "lazio",
        "societa sportiva lazio": "lazio",
        "lazio": "lazio",
        "us lecce": "lecce",
        "unione sportiva lecce": "lecce",
        "lecce": "lecce",
        "fc internazionale milano": "internazionale",
        "internazionale": "internazionale",
        "inter milan": "internazionale",
        "us sassuolo calcio": "sassuolo",
        "u.s. sassuolo": "sassuolo",
        "sassuolo": "sassuolo",
        "1. fc koln": "koln",
        "1 fc koln": "koln",
        "1. fc köln": "koln",
        "nautico pe": "nautico",
        "nautico pe": "nautico",
        "operario pr": "operario",
        "operario ferroviário": "operario",
        "operario ferroviario": "operario",
        "tsg hoffenheim": "hoffenheim",
        "tsg 1899 hoffenheim": "hoffenheim",
        "1899 hoffenheim": "hoffenheim",
        "1899 hoffenheim": "hoffenheim",
        "hoffenheim": "hoffenheim",
        "olympique lyonnais": "lyon",
        "lyon": "lyon",
        "fc copenhagen": "copenhagen",
        "jagiellonia bialystok": "jagiellonia bialystok",
        "jagiellonia": "jagiellonia bialystok",
        "rsc anderlecht": "anderlecht",
        "anderlecht": "anderlecht",
        "bayern": "bayern munich",
        "fc bayern": "bayern munich",
        "bayern munich": "bayern munich",
        "bayern münchen": "bayern munich",
        "arsenal fc": "arsenal",
        "club brugge": "club brugge",
        "club brugge kv": "club brugge",
        "brugge": "club brugge",
        "rc lens": "lens",
        "racing club de lens": "lens",
        "rc de lens": "lens",
        "lens": "lens",
        "braga": "sc braga",
        "sporting braga": "sc braga",
        "sc braga": "sc braga",
        "egnatia": "egnatia",
        "kf egnatia": "egnatia",
        "egnatia rogozhine": "egnatia",
        "egnatia rrogozhine": "egnatia",
        "fk jablonec": "jablonec",
        "jablonec": "jablonec",
        "iberia tbilisi": "iberia 1999",
        "fc iberia 1999": "iberia 1999",
        "iberia 1999": "iberia 1999",
        "botafogo rj": "botafogo",
        "botafogo-rj": "botafogo",
        "red bull bragantino": "bragantino",
        "rb bragantino": "bragantino",
        "santos fc": "santos",
        "cruzeiro ec": "cruzeiro",
    }
    return aliases.get(x, x)


def safe_float(v):
    try:
        return float(v)
    except Exception:
        return float("nan")



# ============================================================
# MASTER OF AI — CLUB MATCH HISTORY v68.0
# ============================================================
# The four watched Serie A clubs are Frosinone, Lazio, Lecce and Inter.
# All 15 completed Serie A fixtures available before 18 Dec 2026 are embedded
# for each club. Venue splits: Frosinone 8H/7A, Lazio 8H/7A, Lecce 7H/8A,
# Inter 8H/7A. The engine additionally tries to load up to 25 home + 25 away
# league matches from the local football-data archives.
# Verified H2H rows are stored separately and do not replace venue splits.
# No bookmaker odds are used. Missing match statistics are left missing.

INTERNATIONAL_HOME_TARGET = 25
INTERNATIONAL_AWAY_TARGET = 25
INTERNATIONAL_H2H_TARGET = 9999  # all available manually verified H2H rows

INTERNATIONAL_TARGETS = ["Frosinone", "Lazio", "Lecce", "Inter"]

INTERNATIONAL_RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
INTERNATIONAL_RESULTS_CACHE = DATA / "international_results_1872_2024.csv"
OPENFOOTBALL_INT_BASE = "https://raw.githubusercontent.com/openfootball/internationals/master/"
OPENFOOTBALL_INT_FILES = [
    ("friendly/2025_friendly.txt", "Friendly", 2025),
    ("friendly/2026_friendly.txt", "Friendly", 2026),
    ("uefa_nations_league/2025_uefa_nations_league.txt", "UEFA Nations League", 2025),
    ("fifa_world_cup_qualification/2025_fifa_world_cup_qualification.txt", "FIFA World Cup qualification 2026", 2025),
    ("fifa_world_cup_qualification/2026_fifa_world_cup_qualification.txt", "FIFA World Cup qualification 2026", 2026),
    ("fifa_world_cup/2026_fifa_world_cup.txt", "FIFA World Cup 2026", 2026),
]
OPENFOOTBALL_INT_CACHE = DATA / "openfootball_recent_internationals.csv"

STATIC_TEAM_META = {
    "frosinone": {
        "season": "2026/27", "competition": "Serie A", "as_of": "2026-12-18",
        "stadium": "Stadio Benito Stirpe", "home_matches_embedded": 8,
        "away_matches_embedded": 7, "venue_sample_target": 25,
        "venue_context": "wyniki dom/wyjazd liczone osobno; przewaga gospodarza pozostaje umiarkowana",
    },
    "lazio": {
        "season": "2026/27", "competition": "Serie A", "as_of": "2026-12-18",
        "stadium": "Stadio Olimpico", "home_matches_embedded": 8,
        "away_matches_embedded": 7, "venue_sample_target": 25,
        "venue_context": "wyniki dom/wyjazd liczone osobno; przewaga gospodarza pozostaje umiarkowana",
    },
    "lecce": {
        "season": "2026/27", "competition": "Serie A", "as_of": "2026-12-18",
        "stadium": "Stadio Ettore Giardiniero – Via del Mare", "home_matches_embedded": 7,
        "away_matches_embedded": 8, "venue_sample_target": 25,
        "venue_context": "wyniki dom/wyjazd liczone osobno; przewaga gospodarza pozostaje umiarkowana",
    },
    "internazionale": {
        "season": "2026/27", "competition": "Serie A", "as_of": "2026-12-18",
        "stadium": "Stadio Giuseppe Meazza (dom Interu); mecz rozgrywany na Via del Mare",
        "home_matches_embedded": 8, "away_matches_embedded": 7, "venue_sample_target": 25,
        "venue_context": "wyniki dom/wyjazd liczone osobno; Inter analizowany jako gość",
    },
}
STATIC_TEAM_MATCHES = []
STATIC_H2H_VERIFIED = []
STATIC_CLUB_H2H_ROWS = [
    # Frosinone-Lazio: available recent meetings; last five listed were Lazio wins.
    ("2026-08-09", "Frosinone", "Lazio", 1, 2, "Friendly"),
    ("2024-08-03", "Frosinone", "Lazio", 0, 2, "Friendly"),
    ("2024-03-16", "Frosinone", "Lazio", 2, 3, "Serie A"),
    ("2023-12-29", "Lazio", "Frosinone", 3, 1, "Serie A"),
    ("2019-02-04", "Frosinone", "Lazio", 0, 1, "Serie A"),
    ("2018-09-02", "Lazio", "Frosinone", 1, 0, "Serie A"),
    ("2016-02-21", "Frosinone", "Lazio", 0, 0, "Serie A"),
    ("2015-10-04", "Lazio", "Frosinone", 2, 0, "Serie A"),
    # Lecce-Inter: six most recent H2H meetings, older matches excluded from main H2H.
    ("2026-02-21", "Lecce", "Inter", 0, 2, "Serie A"),
    ("2026-01-14", "Inter", "Lecce", 1, 0, "Serie A"),
    ("2025-01-26", "Lecce", "Inter", 0, 4, "Serie A"),
    ("2024-08-24", "Inter", "Lecce", 2, 0, "Serie A"),
    ("2024-02-25", "Lecce", "Inter", 0, 4, "Serie A"),
    ("2023-12-23", "Inter", "Lecce", 2, 0, "Serie A"),
]

# Legacy statistics imported from World Soccer Data / Statz.ai for the 60
# team-match rows (duplicate fixtures collapse by match key). These rows are
# NOT Flashscore reports. Their source is preserved per row. Verified Flashscore
# match-centre overrides are appended below and take precedence on duplicate keys.
STATIC_VERIFIED_MATCH_STATS = []
def _add_static_match_stats(date, home, away, hg, ag, shots_h, shots_a, sot_h, sot_a,
                            home_xg=None, away_xg=None, source="World Soccer Data match logs 2026/27",
                            home_possession=None, away_possession=None,
                            home_corners=None, away_corners=None,
                            home_fouls=None, away_fouls=None,
                            home_big_chances=None, away_big_chances=None,
                            home_touches_box=None, away_touches_box=None,
                            source_url=None, stats_status="legacy_source"):
    row = {
        "date": date, "home": home, "away": away, "hg": int(hg), "ag": int(ag),
        "league": "Serie A", "source": source,
        "stats_status": stats_status,
        "home_shots": int(shots_h), "away_shots": int(shots_a),
        "home_shots_on_target": int(sot_h), "away_shots_on_target": int(sot_a),
    }
    optional_values = {
        "home_xg": home_xg, "away_xg": away_xg,
        "home_possession": home_possession, "away_possession": away_possession,
        "home_corners": home_corners, "away_corners": away_corners,
        "home_fouls": home_fouls, "away_fouls": away_fouls,
        "home_big_chances": home_big_chances, "away_big_chances": away_big_chances,
        "home_touches_box": home_touches_box, "away_touches_box": away_touches_box,
    }
    for key, value in optional_values.items():
        if value is not None:
            row[key] = float(value) if key.endswith("_xg") else int(value) if key.endswith(("_shots", "_on_target", "_corners", "_fouls", "_big_chances", "_touches_box")) else float(value)
    if source_url:
        row["source_url"] = source_url
    STATIC_VERIFIED_MATCH_STATS.append(row)

# User-transcribed Flashscore H2H match report: Lecce 0-2 Inter, 2026-02-21.
# Values are stored in home-away order exactly as supplied by the user.
_add_static_match_stats(
    "2026-02-21", "Lecce", "Inter", 0, 2,
    3, 24, 0, 9,
    home_xg=0.12, away_xg=2.46,
    source="Flashscore — statystyki przepisane przez użytkownika",
    home_possession=32, away_possession=68,
    home_corners=2, away_corners=10,
    home_big_chances=0, away_big_chances=4,
    stats_status="flashscore_user_transcribed",
)
STATIC_VERIFIED_MATCH_STATS[-1].update({
    "home_passes_completed": 211, "home_passes_attempted": 285,
    "away_passes_completed": 511, "away_passes_attempted": 592,
    "home_pass_accuracy": 74, "away_pass_accuracy": 86,
    "home_yellow_cards": 1, "away_yellow_cards": 2,
    "match_type": "H2H",
})


# Additional user-transcribed Flashscore H2H reports. All values are stored
# in home-away order. Missing fields are intentionally left unset (not guessed).
def _add_user_h2h_stats(date, home, away, hg, ag, shots_h, shots_a, sot_h, sot_a,
                        xg_h, xg_a, poss_h, poss_a, corners_h, corners_a,
                        passes_h, attempts_h, accuracy_h, passes_a, attempts_a,
                        accuracy_a, yellow_h, yellow_a, red_h=None, red_a=None,
                        big_h=None, big_a=None):
    _add_static_match_stats(
        date, home, away, hg, ag, shots_h, shots_a, sot_h, sot_a,
        home_xg=xg_h, away_xg=xg_a,
        source="Flashscore — statystyki przepisane przez użytkownika",
        home_possession=poss_h, away_possession=poss_a,
        home_corners=corners_h, away_corners=corners_a,
        home_big_chances=big_h, away_big_chances=big_a,
        stats_status="flashscore_user_transcribed",
    )
    row = STATIC_VERIFIED_MATCH_STATS[-1]
    row.update({
        "home_passes_completed": passes_h, "home_passes_attempted": attempts_h,
        "away_passes_completed": passes_a, "away_passes_attempted": attempts_a,
        "home_pass_accuracy": accuracy_h, "away_pass_accuracy": accuracy_a,
        "home_yellow_cards": yellow_h, "away_yellow_cards": yellow_a,
        "home_red_cards": red_h, "away_red_cards": red_a,
        "match_type": "H2H",
    })

_add_user_h2h_stats(
    "2026-01-14", "Inter", "Lecce", 1, 0, 21, 10, 7, 1,
    1.83, 0.49, 68, 32, 11, 3,
    439, 516, 85, 162, 253, 64, 2, 1, big_h=2, big_a=0,
)
_add_user_h2h_stats(
    "2025-01-26", "Lecce", "Inter", 0, 4, 17, 9, 4, 5,
    0.88, 2.13, 49, 51, 7, 0,
    375, 433, 87, 411, 463, 89, 0, 2, big_h=0, big_a=4,
)
_add_user_h2h_stats(
    "2024-08-24", "Inter", "Lecce", 2, 0, 11, 10, 3, 4,
    2.14, 0.38, 61, 39, 10, 6,
    522, 645, 81, 317, 385, 82, 0, 2,
)
_add_user_h2h_stats(
    "2024-02-25", "Lecce", "Inter", 0, 4, 14, 11, 2, 7,
    0.81, 3.22, 39, 61, 7, 10,
    293, 353, 83, 485, 557, 87, 1, 2,
)
_add_user_h2h_stats(
    "2023-12-23", "Inter", "Lecce", 2, 0, 20, 11, 8, 5,
    2.80, 1.16, 68, 32, 16, 2,
    525, 583, 90, 218, 273, 80, 1, 3, red_h=0, red_a=1,
)

# Frosinone, 15 league matches.
_add_static_match_stats("2026-12-11", "Udinese", "Frosinone", 2, 3, 19, 19, 5, 11, away_xg=2.09, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-12-05", "Frosinone", "Inter", 4, 4, 19, 30, 9, 11, home_xg=2.32, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-28", "Frosinone", "Parma", 3, 0, 22, 14, 10, 4, home_xg=1.97, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-22", "AC Milan", "Frosinone", 5, 1, 12, 15, 8, 3, away_xg=1.03, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-07", "Cagliari", "Frosinone", 1, 0, 14, 29, 4, 9, away_xg=2.19, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-01", "Frosinone", "Torino", 2, 0, 20, 12, 8, 3, home_xg=1.89, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-29", "Frosinone", "Lecce", 5, 1, 26, 15, 9, 6, home_xg=3.08, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-25", "Atalanta", "Frosinone", 4, 4, 22, 24, 9, 10, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-10-16", "Frosinone", "Sassuolo", 4, 2, 21, 14, 10, 6, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-10-10", "Napoli", "Frosinone", 3, 0, 19, 17, 8, 1, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-09-20", "Frosinone", "Como", 2, 0, 22, 27, 6, 8, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-09-12", "Genoa", "Frosinone", 1, 1, 17, 27, 5, 6, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-09-06", "Frosinone", "Venezia", 3, 2, 13, 15, 8, 4, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-08-29", "Fiorentina", "Frosinone", 0, 3, 25, 12, 4, 6, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-08-23", "Frosinone", "Juventus", 0, 1, 11, 20, 2, 5, source="World Soccer Data 2026/27")

# Lazio, 15 league matches.
_add_static_match_stats("2026-12-13", "Lazio", "Roma", 2, 1, 6, 18, 2, 2, home_xg=2.14, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-12-06", "Lazio", "Atalanta", 2, 2, 15, 14, 5, 8, home_xg=1.07, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-28", "Torino", "Lazio", 1, 2, 12, 20, 7, 4, away_xg=1.79, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-21", "Lazio", "Lecce", 3, 0, 10, 10, 6, 2, home_xg=1.13, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-08", "Napoli", "Lazio", 1, 1, 15, 15, 6, 6, away_xg=0.86, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-01", "Lazio", "Cagliari", 2, 1, 11, 9, 4, 3, home_xg=0.99, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-27", "Sassuolo", "Lazio", 2, 6, 9, 16, 1, 8, away_xg=3.39, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-24", "Lazio", "Parma", 2, 1, 21, 10, 5, 4, home_xg=1.74, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-18", "Juventus", "Lazio", 0, 3, 9, 9, 2, 3, away_xg=0.54, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-11", "Lazio", "Monza", 3, 1, 17, 14, 7, 6, home_xg=1.51, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-09-19", "Venezia", "Lazio", 0, 2, 17, 11, 6, 2, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-09-12", "Lazio", "AC Milan", 2, 2, 8, 16, 6, 7, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-09-07", "Udinese", "Lazio", 1, 2, 10, 19, 6, 6, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-08-30", "Lazio", "Genoa", 1, 0, 15, 8, 2, 1, source="World Soccer Data 2026/27")
_add_static_match_stats("2026-08-24", "Bologna", "Lazio", 0, 1, 14, 10, 5, 3, source="World Soccer Data 2026/27")

# Lecce, 15 league matches.
_add_static_match_stats("2026-12-12", "Lecce", "Sassuolo", 0, 1, 15, 11, 3, 2)
_add_static_match_stats("2026-12-05", "Napoli", "Lecce", 0, 1, 5, 24, 3, 4)
_add_static_match_stats("2026-11-30", "Lecce", "Atalanta", 1, 2, 20, 8, 8, 4)
_add_static_match_stats("2026-11-21", "Lazio", "Lecce", 3, 0, 10, 10, 2, 6)
_add_static_match_stats("2026-11-07", "Torino", "Lecce", 1, 1, 6, 9, 1, 2)
_add_static_match_stats("2026-11-01", "Lecce", "Genoa", 1, 2, 18, 13, 7, 3)
_add_static_match_stats("2026-10-29", "Frosinone", "Lecce", 5, 1, 26, 15, 9, 6)
_add_static_match_stats("2026-10-25", "Lecce", "Juventus", 0, 2, 16, 8, 4, 2)
_add_static_match_stats("2026-10-18", "Udinese", "Lecce", 0, 3, 17, 14, 11, 2)
_add_static_match_stats("2026-10-11", "Lecce", "Bologna", 1, 2, 19, 10, 5, 5)
_add_static_match_stats("2026-09-20", "AC Milan", "Lecce", 3, 0, 6, 10, 3, 4)
_add_static_match_stats("2026-09-13", "Lecce", "Monza", 3, 2, 7, 19, 3, 11)
_add_static_match_stats("2026-09-07", "Cagliari", "Lecce", 1, 0, 10, 20, 3, 9)
_add_static_match_stats("2026-08-31", "Lecce", "Roma", 0, 4, 7, 15, 3, 8)
_add_static_match_stats("2026-08-23", "Venezia", "Lecce", 0, 2, 12, 19, 5, 7)

# Inter, 15 league matches.
_add_static_match_stats("2026-12-13", "Inter", "Torino", 3, 3, 24, 12, 7, 5, home_xg=2.68, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-12-05", "Frosinone", "Inter", 4, 4, 19, 30, 9, 11, away_xg=2.48, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-28", "Inter", "Genoa", 4, 0, 15, 11, 4, 3, home_xg=2.37, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-22", "Atalanta", "Inter", 4, 4, 15, 16, 10, 6, away_xg=3.38, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-11-08", "Inter", "Como", 2, 0, 14, 5, 4, 1, home_xg=1.86, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-31", "AC Milan", "Inter", 3, 1, 19, 7, 8, 4, away_xg=1.78, source="World Soccer Data + Statz.ai 2026/27")
_add_static_match_stats("2026-10-28", "Venezia", "Inter", 0, 2, 16, 12, 2, 4)
_add_static_match_stats("2026-10-25", "Inter", "Fiorentina", 2, 1, 33, 7, 11, 2)
_add_static_match_stats("2026-10-17", "Bologna", "Inter", 1, 3, 17, 11, 8, 4)
_add_static_match_stats("2026-10-10", "Inter", "Parma", 3, 0, 19, 9, 6, 2)
_add_static_match_stats("2026-09-19", "Roma", "Inter", 2, 2, 16, 18, 5, 4)
_add_static_match_stats("2026-09-14", "Inter", "Udinese", 5, 3, 27, 6, 12, 5)
_add_static_match_stats("2026-09-05", "Inter", "Napoli", 3, 2, 29, 16, 8, 7)
_add_static_match_stats("2026-08-30", "Cagliari", "Inter", 0, 1, 10, 30, 0, 7)
_add_static_match_stats("2026-08-22", "Inter", "Monza", 4, 1, 13, 7, 5, 3)


# Flashscore match-centre overrides.
# Only values visible on the corresponding Flashscore match card > Statistics
# report are entered here. Missing fields are intentionally left empty.
# These rows override conflicting older World Soccer Data/Statz.ai entries
# during match-key de-duplication, while preserving the original score history.
_add_static_match_stats(
    "2026-09-07", "Cagliari", "Lecce", 1, 0, 20, 10, 9, 3,
    home_xg=1.61, away_xg=0.50, source="Flashscore Match > Stats",
    home_possession=42, away_possession=58, home_corners=7, away_corners=5,
    home_fouls=9, away_fouls=13, home_big_chances=2, away_big_chances=1,
    home_touches_box=31, away_touches_box=13,
    source_url="https://www.flashscore.com/match/football/cagliari-SCGVmKHb/lecce-G8lYsMgU/summary/stats/overall/?mid=4AZflCV7",
    stats_status="flashscore_verified_full_report")
_add_static_match_stats(
    "2026-11-07", "Cagliari", "Frosinone", 1, 0, 14, 29, 0, 0,
    home_xg=0.97, away_xg=2.11, source="Flashscore Match > Stats (visible fields only)",
    home_possession=36, away_possession=64, home_big_chances=1, away_big_chances=4,
    home_touches_box=15, away_touches_box=52,
    source_url="https://www.flashscore.com/match/football/cagliari-SCGVmKHb/frosinone-pfo9H1Wp/summary/stats/",
    stats_status="flashscore_verified_partial_report")
# Shots-on-target were not exposed in the indexed summary for this report;
# zero values above are not measurements. Replace with NaN after row creation.
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-11-01", "Lecce", "Genoa", 1, 2, 18, 13, 0, 0,
    home_xg=1.19, away_xg=1.34, source="Flashscore Match > Stats (visible fields only)",
    home_possession=53, away_possession=47, home_big_chances=2, away_big_chances=4,
    home_touches_box=34, away_touches_box=24,
    source_url="https://www.flashscore.com/match/football/genoa-d0PJxeie/lecce-G8lYsMgU/?mid=vyfXD5Tr",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-11-08", "Napoli", "Lazio", 1, 1, 15, 15, 6, 6,
    home_xg=2.32, away_xg=0.86, source="Flashscore Match > Stats",
    home_possession=49, away_possession=51, home_corners=6, away_corners=6,
    home_fouls=12, away_fouls=11, home_big_chances=2, away_big_chances=0,
    home_touches_box=32, away_touches_box=24,
    source_url="https://www.flashscore.com/match/football/lazio-URcSl02h/napoli-69Dxbc61/summary/stats/?mid=SY7oSelg",
    stats_status="flashscore_verified_full_report")
_add_static_match_stats(
    "2026-10-31", "AC Milan", "Inter", 3, 1, 7, 19, 0, 0,
    home_xg=0.62, away_xg=1.68, source="Flashscore Match > Stats (visible fields only)",
    home_possession=43, away_possession=57, home_big_chances=2, away_big_chances=4,
    home_touches_box=11, away_touches_box=27,
    source_url="https://www.flashscore.com/match/football/ac-milan-8Sa8HInO/inter-Iw7eKK25/?mid=QihuCqbe",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-11-22", "Atalanta", "Inter", 4, 4, 15, 16, 0, 0,
    home_xg=2.92, away_xg=3.38, source="Flashscore Match > Stats (visible fields only)",
    home_possession=41, away_possession=59, home_big_chances=4, away_big_chances=7,
    home_touches_box=32, away_touches_box=36,
    source_url="https://www.flashscore.com/match/football/atalanta-8C9JjMXu/inter-Iw7eKK25/?mid=jkjRvZXb",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-11-08", "Inter", "Como", 2, 0, 14, 5, 0, 0,
    home_xg=1.82, away_xg=0.21, source="Flashscore Match > Stats (visible fields only)",
    home_possession=43, away_possession=57, home_big_chances=4, away_big_chances=0,
    home_touches_box=33, away_touches_box=11,
    source_url="https://www.flashscore.com/match/football/como-ttyLthOA/inter-Iw7eKK25/summary/stats/",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-11-28", "Inter", "Genoa", 4, 0, 15, 11, 0, 0,
    home_xg=2.35, away_xg=0.90, source="Flashscore Match > Stats (visible fields only)",
    home_possession=71, away_possession=29, home_big_chances=3, away_big_chances=2,
    home_touches_box=38, away_touches_box=15,
    source_url="https://www.flashscore.com/match/football/genoa-d0PJxeie/inter-Iw7eKK25/?mid=jZ5Vvfkd",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-11-28", "Frosinone", "Parma", 3, 0, 22, 14, 0, 0,
    home_xg=1.99, away_xg=0.61, source="Flashscore Match > Stats (visible fields only)",
    home_possession=55, away_possession=45, home_big_chances=6, away_big_chances=1,
    home_touches_box=54, away_touches_box=11,
    source_url="https://www.flashscore.com/match/football/frosinone-pfo9H1Wp/parma-6DxlaxHN/?mid=IL7NtGKq",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-12-05", "Frosinone", "Inter", 4, 4, 19, 30, 9, 11,
    home_xg=2.41, away_xg=2.51, source="Flashscore Match > Stats",
    home_possession=30, away_possession=70, home_corners=5, away_corners=7,
    home_fouls=20, away_fouls=11, home_big_chances=3, away_big_chances=5,
    home_touches_box=23, away_touches_box=55,
    source_url="https://www.flashscore.com/match/football/frosinone-pfo9H1Wp/inter-Iw7eKK25/summary/stats/",
    stats_status="flashscore_verified_full_report")
_add_static_match_stats(
    "2026-12-05", "Napoli", "Lecce", 0, 1, 24, 5, 4, 3,
    home_xg=3.05, away_xg=1.34, source="Flashscore Match > Stats",
    home_possession=68, away_possession=32, home_corners=12, away_corners=3,
    home_fouls=10, away_fouls=8, home_big_chances=6, away_big_chances=2,
    home_touches_box=52, away_touches_box=14,
    source_url="https://www.flashscore.com/match/football/lecce-G8lYsMgU/napoli-69Dxbc61/summary/stats/overall/?mid=QPusO49t",
    stats_status="flashscore_verified_full_report")
_add_static_match_stats(
    "2026-12-06", "Lazio", "Atalanta", 2, 2, 15, 14, 0, 0,
    home_xg=1.10, away_xg=1.98, source="Flashscore Match > Stats (visible fields only)",
    home_possession=57, away_possession=43, home_big_chances=1, away_big_chances=3,
    home_touches_box=37, away_touches_box=13,
    source_url="https://www.flashscore.com/match/football/atalanta-8C9JjMXu/lazio-URcSl02h/?mid=djaH7qPa",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None
_add_static_match_stats(
    "2026-12-13", "Inter", "Torino", 3, 3, 24, 12, 7, 5,
    home_xg=2.81, away_xg=1.11, source="Flashscore Match > Stats",
    home_possession=67, away_possession=33, home_corners=9, away_corners=6,
    home_fouls=10, away_fouls=12, home_big_chances=6, away_big_chances=1,
    home_touches_box=47, away_touches_box=17,
    source_url="https://www.flashscore.com/match/football/inter-Iw7eKK25/torino-MZFZnvX4/summary/stats/",
    stats_status="flashscore_verified_full_report")
_add_static_match_stats(
    "2026-12-13", "Lazio", "Roma", 2, 1, 6, 18, 0, 0,
    home_xg=2.15, away_xg=1.76, source="Flashscore Match > Stats (visible fields only)",
    home_possession=46, away_possession=54, home_big_chances=3, away_big_chances=3,
    home_touches_box=16, away_touches_box=37,
    source_url="https://www.flashscore.com/match/football/as-roma-zVqqL0ma/lazio-URcSl02h/",
    stats_status="flashscore_verified_partial_report")
STATIC_VERIFIED_MATCH_STATS[-1]["home_shots_on_target"] = None
STATIC_VERIFIED_MATCH_STATS[-1]["away_shots_on_target"] = None

# Audit all current-season unique fixtures and all H2H rows. A missing detailed
# Flashscore report is not filled from guesses: the original third-party rows
# remain explicitly tagged by their own source, while the audit records the gap.
def _build_flashscore_data_audit():
    fixture_map = {}
    for row in STATIC_TEAM_MATCHES:
        key = (str(row.get("date", "")), str(row.get("home", "")), str(row.get("away", "")))
        fixture_map[key] = row
    verified = {}
    for row in STATIC_VERIFIED_MATCH_STATS:
        if str(row.get("stats_status", "")).startswith("flashscore_verified"):
            key = (str(row.get("date", "")), str(row.get("home", "")), str(row.get("away", "")))
            verified[key] = row
    fixtures = []
    for key, row in sorted(fixture_map.items()):
        stats = verified.get(key)
        fixtures.append({
            "date": key[0], "home": key[1], "away": key[2],
            "hg": row.get("hg"), "ag": row.get("ag"),
            "date_result_source": "Flashscore team results pages (2026/27)",
            "stats_status": stats.get("stats_status") if stats else "not_verified_in_accessible_flashscore_report",
            "stats_source_url": stats.get("source_url") if stats else None,
            "missing_stats": [
                label for label, home_field, away_field in (
                    ("xG", "home_xg", "away_xg"),
                    ("possession", "home_possession", "away_possession"),
                    ("total_shots", "home_shots", "away_shots"),
                    ("shots_on_target", "home_shots_on_target", "away_shots_on_target"),
                    ("corners", "home_corners", "away_corners"),
                    ("fouls", "home_fouls", "away_fouls"),
                    ("yellow_cards", "home_yellow_cards", "away_yellow_cards"),
                    ("red_cards", "home_red_cards", "away_red_cards"),
                ) if not stats or stats.get(home_field) is None or stats.get(away_field) is None
            ],
        })
    h2h = []
    for date, home, away, hg, ag, comp in STATIC_CLUB_H2H_ROWS:
        h2h.append({
            "date": date, "home": home, "away": away, "hg": int(hg), "ag": int(ag),
            "competition": comp,
            "stats_status": "not_verified_in_accessible_flashscore_report",
            "note": "Wynik/H2H pozostawiony z archiwum V68; szczegółowe statystyki nie zostały potwierdzone w dostępnej karcie Flashscore.",
        })
    return {"current_season_unique_fixtures": fixtures, "h2h": h2h}

STATIC_FLASHScore_DATA_AUDIT = _build_flashscore_data_audit()
STATIC_FLASHScore_DATA_AUDIT_SOURCES = {
    "Frosinone_results": "https://www.flashscore.com/team/frosinone/pfo9H1Wp/results/",
    "Lazio_results": "https://www.flashscore.com/team/lazio/URcSl02h/results/",
    "Lecce_results": "https://www.flashscore.com/team/lecce/G8lYsMgU/results/",
    "Inter_results": "https://www.flashscore.com/team/inter/Iw7eKK25/results/",
    "Serie_A_schedule": "https://www.flashscore.com/football/italy/serie-a/fixtures/",
}
STATIC_FLASHScore_DATA_AUDIT_SUMMARY = {
    "unique_current_season_fixtures": len(STATIC_FLASHScore_DATA_AUDIT["current_season_unique_fixtures"]),
    "h2h_rows": len(STATIC_FLASHScore_DATA_AUDIT["h2h"]),
    "flashscore_stats_rows": sum(1 for r in STATIC_FLASHScore_DATA_AUDIT["current_season_unique_fixtures"] if str(r["stats_status"]).startswith("flashscore_verified")),
    "flashscore_full_reports": sum(1 for r in STATIC_FLASHScore_DATA_AUDIT["current_season_unique_fixtures"] if r["stats_status"] == "flashscore_verified_full_report"),
    "flashscore_partial_reports": sum(1 for r in STATIC_FLASHScore_DATA_AUDIT["current_season_unique_fixtures"] if r["stats_status"] == "flashscore_verified_partial_report"),
    "without_accessible_flashscore_stats": sum(1 for r in STATIC_FLASHScore_DATA_AUDIT["current_season_unique_fixtures"] if not str(r["stats_status"]).startswith("flashscore_verified")),
    "h2h_with_flashscore_stats_verified": 0,
    "note": "Licznik obejmuje raporty o pełnych lub częściowych danych; brakujących wartości nie uzupełnia się szacunkami. H2H wymaga dalszego sprawdzenia statystyka po statystyce.",
}

def _static_club_h2h_df():
    """Small verified H2H fallback for offline starts; never fabricates scores."""
    cols = ["date", "home", "away", "hg", "ag", "league"]
    out = pd.DataFrame(STATIC_CLUB_H2H_ROWS, columns=cols)
    out["date"] = pd.to_datetime(out["date"], utc=True, errors="coerce")
    out["hg"] = pd.to_numeric(out["hg"], errors="coerce")
    out["ag"] = pd.to_numeric(out["ag"], errors="coerce")
    out["source"] = "verified-static-h2h"
    out["home_key"] = out["home"].map(norm_team)
    out["away_key"] = out["away"].map(norm_team)
    return out.dropna(subset=["date", "hg", "ag"]).reset_index(drop=True)


def _international_row(home, away, hg, ag, date, tournament, source):
    return {
        "date": pd.to_datetime(date, utc=True, errors="coerce"),
        "home": str(home).strip(),
        "away": str(away).strip(),
        "hg": int(hg),
        "ag": int(ag),
        "league": str(tournament or "International"),
        "source": str(source),
    }


def _load_international_bulk_history():
    """Load the large 1872-2024 CC0 international-results CSV with caching."""
    try:
        if INTERNATIONAL_RESULTS_CACHE.exists():
            age = time.time() - INTERNATIONAL_RESULTS_CACHE.stat().st_mtime
            # The source ends in 2024, so a long cache is fine. Refresh weekly.
            if age < 7 * 24 * 3600:
                raw = pd.read_csv(INTERNATIONAL_RESULTS_CACHE)
            else:
                raw = None
        else:
            raw = None

        if raw is None:
            rr = requests.get(INTERNATIONAL_RESULTS_URL, timeout=45)
            rr.raise_for_status()
            INTERNATIONAL_RESULTS_CACHE.write_bytes(rr.content)
            raw = pd.read_csv(INTERNATIONAL_RESULTS_CACHE)

        need = {"date", "home_team", "away_team", "home_score", "away_score", "tournament"}
        if not need.issubset(raw.columns):
            log.warning("INTERNATIONAL bulk: missing columns %s", sorted(need - set(raw.columns)))
            return pd.DataFrame()

        out = pd.DataFrame({
            "date": pd.to_datetime(raw["date"], utc=True, errors="coerce"),
            "home": raw["home_team"].astype(str),
            "away": raw["away_team"].astype(str),
            "hg": pd.to_numeric(raw["home_score"], errors="coerce"),
            "ag": pd.to_numeric(raw["away_score"], errors="coerce"),
            "league": raw["tournament"].astype(str),
            "source": "martj42-international_results-CC0",
        })
        out = out.dropna(subset=["date", "hg", "ag"])
        out["hg"] = out["hg"].astype(int)
        out["ag"] = out["ag"].astype(int)
        return out
    except Exception as exc:
        log.warning("INTERNATIONAL bulk load failed: %s", exc)
        return pd.DataFrame()


def _parse_openfootball_international_text(text, tournament, default_year):
    """Parse the simple Football.TXT match lines used by OpenFootball."""
    if not text:
        return pd.DataFrame()

    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }
    date_re = re.compile(
        r"^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})$"
    )
    match_re = re.compile(
        r"^(.+?)\s+(\d+)\s*-\s*(\d+)\s+(.+?)(?:\s+@.*)?$"
    )
    rows = []
    current_date = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("="):
            continue
        if line.startswith("(") or line.startswith("["):
            continue

        dm = date_re.match(line)
        if dm:
            mon, day = dm.group(1), int(dm.group(2))
            try:
                current_date = pd.Timestamp(year=int(default_year), month=month_map[mon], day=day, tz="UTC")
            except Exception:
                current_date = None
            continue

        mm = match_re.match(line)
        if not mm or current_date is None:
            continue

        home, hg, ag, away = mm.groups()
        home = home.strip()
        away = away.strip()
        # Ignore obvious non-team header/group lines.
        if not home or not away or len(home) > 60 or len(away) > 60:
            continue
        if home.startswith("Group ") or away.startswith("Group "):
            continue

        rows.append({
            "date": current_date,
            "home": home,
            "away": away,
            "hg": int(hg),
            "ag": int(ag),
            "league": tournament,
            "source": "openfootball-internationals-CC0",
        })

    return pd.DataFrame(rows)


def _load_openfootball_recent_international_history():
    frames = []
    for rel_path, tournament, year in OPENFOOTBALL_INT_FILES:
        cache_name = re.sub(r"[^A-Za-z0-9._-]+", "_", rel_path)
        cache_path = DATA / f"{cache_name}.cache"
        try:
            text = None
            if cache_path.exists():
                age = time.time() - cache_path.stat().st_mtime
                if age < 7 * 24 * 3600:
                    text = cache_path.read_text(encoding="utf-8")
            if text is None:
                rr = requests.get(OPENFOOTBALL_INT_BASE + rel_path, timeout=30)
                if rr.status_code != 200:
                    log.warning("OPENFOOTBALL INT %s -> HTTP %s", rel_path, rr.status_code)
                    continue
                text = rr.text
                cache_path.write_text(text, encoding="utf-8")
            parsed = _parse_openfootball_international_text(text, tournament, year)
            if not parsed.empty:
                frames.append(parsed)
        except Exception as exc:
            log.warning("OPENFOOTBALL INT %s failed: %s", rel_path, exc)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True, sort=False)
    return out


def _normalise_international_history(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "home", "away", "hg", "ag", "league", "source", "home_key", "away_key"])
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True, errors="coerce")
    out["hg"] = pd.to_numeric(out["hg"], errors="coerce")
    out["ag"] = pd.to_numeric(out["ag"], errors="coerce")
    out = out.dropna(subset=["date", "hg", "ag", "home", "away"])
    out["hg"] = out["hg"].astype(int)
    out["ag"] = out["ag"].astype(int)
    out["home_key"] = out["home"].map(norm_team)
    out["away_key"] = out["away"].map(norm_team)
    out = out[out["home_key"].ne("") & out["away_key"].ne("")]
    # When the same score exists in multiple sources, prefer the row with more
    # real match details (xG, possession, shots, corners, event data). This avoids
    # a score-only cache overwriting a richer Flashscore record.
    detail_cols = [c for c in (
        "home_xg", "away_xg", "home_possession", "away_possession",
        "home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target",
        "home_corners", "away_corners", "home_fouls", "away_fouls",
        "home_big_chances", "away_big_chances", "home_touches_box", "away_touches_box",
        "scorers_json", "assists_json",
        "statistics_json", "incidents_json"
    ) if c in out.columns]
    if detail_cols:
        out["_detail_score"] = out[detail_cols].notna().sum(axis=1)
        out = out.sort_values(["_detail_score", "date"], ascending=[True, True])
        out = out.drop_duplicates(subset=["date", "home_key", "away_key", "hg", "ag"], keep="last")
        out = out.drop(columns=["_detail_score"], errors="ignore")
    else:
        out = out.drop_duplicates(subset=["date", "home_key", "away_key", "hg", "ag"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def _static_team_database_df():
    if not STATIC_TEAM_MATCHES:
        return pd.DataFrame()
    return _normalise_international_history(pd.DataFrame(STATIC_TEAM_MATCHES))



def _team_venue_stats(df, team, venue, n=20, before=None):
    """Calculate reproducible venue stats from completed score rows only."""
    empty = {"matches": 0, "wins": 0, "draws": 0, "losses": 0,
             "gf": 0, "ga": 0, "avg_gf": 0.0, "avg_ga": 0.0,
             "avg_total": 0.0, "btts_pct": 0.0, "over15_pct": 0.0,
             "over25_pct": 0.0, "clean_sheets": 0, "failed_to_score": 0}
    if df is None or df.empty:
        return empty
    key = norm_team(team)
    hkey = df.get("home_key", df.get("home", pd.Series(dtype=str)).map(norm_team))
    akey = df.get("away_key", df.get("away", pd.Series(dtype=str)).map(norm_team))
    mask = hkey.eq(key) if venue == "home" else akey.eq(key)
    cols = [c for c in ("date", "hg", "ag") if c in df.columns]
    work = df.loc[mask, cols].copy()
    if work.empty:
        return empty
    work["date"] = pd.to_datetime(work["date"], utc=True, errors="coerce")
    work["hg"] = pd.to_numeric(work["hg"], errors="coerce")
    work["ag"] = pd.to_numeric(work["ag"], errors="coerce")
    work = work.dropna(subset=["date", "hg", "ag"])
    if before is not None:
        cutoff = pd.to_datetime(before, utc=True, errors="coerce")
        if not pd.isna(cutoff):
            work = work[work["date"] < cutoff]
    work = work.sort_values("date", ascending=False).head(max(1, int(n)))
    if work.empty:
        return empty
    gf = work["hg"].astype(int).to_numpy() if venue == "home" else work["ag"].astype(int).to_numpy()
    ga = work["ag"].astype(int).to_numpy() if venue == "home" else work["hg"].astype(int).to_numpy()
    wins = int((gf > ga).sum())
    draws = int((gf == ga).sum())
    losses = int((gf < ga).sum())
    total = gf + ga
    count = len(work)
    return {
        "matches": count, "wins": wins, "draws": draws, "losses": losses,
        "gf": int(gf.sum()), "ga": int(ga.sum()),
        "avg_gf": float(gf.mean()), "avg_ga": float(ga.mean()),
        "avg_total": float(total.mean()),
        "btts_pct": float(((gf > 0) & (ga > 0)).mean()),
        "over15_pct": float((total >= 2).mean()),
        "over25_pct": float((total >= 3).mean()),
        "clean_sheets": int((ga == 0).sum()),
        "failed_to_score": int((gf == 0).sum()),
    }

def _static_team_meta(team):
    return STATIC_TEAM_META.get(norm_team(team), {})


def _load_openfootball_history():
    """Compatibility wrapper used by the rest of the v52 engine."""
    bulk = _load_international_bulk_history()
    recent = _load_openfootball_recent_international_history()
    frames = [x for x in (bulk, recent) if x is not None and not x.empty]
    if not frames:
        return pd.DataFrame()
    combined = _normalise_international_history(pd.concat(frames, ignore_index=True, sort=False))
    target_keys = {norm_team(t) for t in INTERNATIONAL_TARGETS}
    relevant = combined[
        combined["home_key"].isin(target_keys) | combined["away_key"].isin(target_keys)
    ].copy()
    relevant = relevant.sort_values("date").reset_index(drop=True)

    # We only need completed history before the current test fixtures.
    # Exclude future rows while allowing every completed match available today.
    cutoff = pd.Timestamp.now(tz="UTC")
    relevant = relevant[relevant["date"] < cutoff].copy()

    for team in INTERNATIONAL_TARGETS:
        k = norm_team(team)
        h = int((relevant["home_key"] == k).sum())
        a = int((relevant["away_key"] == k).sum())
        log.warning(
            "INTERNATIONAL SOURCE %s => HOME=%d/%d AWAY=%d/%d",
            team, h, INTERNATIONAL_HOME_TARGET, a, INTERNATIONAL_AWAY_TARGET
        )
    return relevant

# ============================================================
# API-FOOTBALL: HARD BUDGET
# ============================================================

def _utc_day():
    return datetime.utcnow().strftime("%Y-%m-%d")


def _load_api_usage():
    if not _api_used_file.exists():
        return {"date": _utc_day(), "used": 0}
    try:
        data = json.loads(_api_used_file.read_text(encoding="utf-8"))
        if data.get("date") != _utc_day():
            return {"date": _utc_day(), "used": 0}
        return data
    except Exception:
        return {"date": _utc_day(), "used": 0}


def _save_api_usage(data):
    _api_used_file.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def api_budget_available():
    return _load_api_usage()["used"] < API_DAILY_BUDGET

def api_general_budget_available():
    """General API calls may not consume the history reserve."""
    return _load_api_usage()["used"] < max(0, API_DAILY_BUDGET - API_HISTORY_RESERVE)


def api(path, params):
    """
    API-Football fallback with a strict local daily budget.
    If the budget is exhausted, the application DOES NOT call the API.
    """
    global _api_last_call

    if not API_KEY:
        raise RuntimeError("Brak API_FOOTBALL_KEY — API-Football jest wyłączone.")

    usage = _load_api_usage()
    if usage["used"] >= API_DAILY_BUDGET:
        raise RuntimeError(
            f"Lokalny limit bezpieczeństwa API-Football osiągnięty "
            f"({usage['used']}/{API_DAILY_BUDGET})."
        )

    with _api_lock:
        wait = API_MIN_INTERVAL - (time.monotonic() - _api_last_call)
        if wait > 0:
            time.sleep(wait)

        _api_last_call = time.monotonic()

        r = requests.get(
            BASE_API + path,
            headers={"x-apisports-key": API_KEY},
            params=params,
            timeout=30,
        )

        # Count every actual API request.
        usage["used"] += 1
        _save_api_usage(usage)

    if r.status_code == 429:
        raise RuntimeError("API-Football zwróciło 429 — limit/rate limit.")

    r.raise_for_status()
    payload = r.json()

    if payload.get("errors"):
        raise RuntimeError(str(payload["errors"]))

    remaining = r.headers.get("x-ratelimit-requests-remaining")
    if remaining is not None:
        log.info("API-Football remaining: %s", remaining)

    return payload.get("response", [])


# ============================================================
# FOOTBALL-DATA.CO.UK
# ============================================================

def football_data_url(season_year, league_code):
    return f"{FD_BASE}/{season_code(season_year)}/{league_code}.csv"


def download_fd(season_year, league_code):
    """
    Downloads one CSV and caches it locally.
    Football-Data publishes CSV files for many leagues/seasons,
    including current and historical seasons.
    """
    cache = DATA / f"fd_{season_year}_{league_code}.csv"

    # Keep an existing file unless explicitly refreshed.
    if cache.exists() and time.time() - cache.stat().st_mtime < 24 * 3600:
        try:
            return pd.read_csv(cache, encoding="latin1")
        except Exception:
            pass

    url = football_data_url(season_year, league_code)

    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200 or len(r.content) < 100:
            return pd.DataFrame()

        cache.write_bytes(r.content)

        return pd.read_csv(
            cache,
            encoding="latin1",
            on_bad_lines="skip",
        )
    except Exception as exc:
        log.warning("Football-Data %s %s: %s", season_year, league_code, exc)
        return pd.DataFrame()


def fd_to_internal(df, league_code, season_year):
    """
    Converts Football-Data columns to the common format used by the model.
    """
    if df.empty:
        return pd.DataFrame()

    required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce",
    )
    out["home"] = df["HomeTeam"].astype(str).str.strip()
    out["away"] = df["AwayTeam"].astype(str).str.strip()
    out["hg"] = pd.to_numeric(df["FTHG"], errors="coerce")
    out["ag"] = pd.to_numeric(df["FTAG"], errors="coerce")
    out["league_code"] = league_code
    out["league"] = FD_LEAGUES.get(league_code, league_code)
    out["season"] = season_year

    # Optional market probabilities.
    if "B365H" in df.columns:
        out["odd_h"] = pd.to_numeric(df["B365H"], errors="coerce")
    else:
        out["odd_h"] = float("nan")

    if "B365D" in df.columns:
        out["odd_d"] = pd.to_numeric(df["B365D"], errors="coerce")
    else:
        out["odd_d"] = float("nan")

    if "B365A" in df.columns:
        out["odd_a"] = pd.to_numeric(df["B365A"], errors="coerce")
    else:
        out["odd_a"] = float("nan")

    # For historical model training, only completed matches are useful.
    out = out.dropna(subset=["date", "hg", "ag"])
    return out


def _tsdb_team_history(team_name, limit=20):
    """Fetch recent completed matches for one team from TheSportsDB.

    This is a targeted fallback for the exact-score watcher. It is intentionally
    separate from the broad league history so current-season fixtures still get
    team-specific evidence when Football-Data has no current CSV yet.
    """
    try:
        payload = tsdb_get("searchteams.php", {"t": team_name})
        teams = payload.get("teams") or []
        wanted = norm_team(team_name)
        team = next((x for x in teams if norm_team(x.get("strTeam", "")) == wanted), None)
        if team is None and teams:
            team = teams[0]
        if not team or not team.get("idTeam"):
            return pd.DataFrame()

        payload = tsdb_get("eventslast.php", {"id": team["idTeam"]})
        events = payload.get("results") or payload.get("events") or []
        rows = []
        for e in events[:max(1, int(limit))]:
            home = str(e.get("strHomeTeam") or "").strip()
            away = str(e.get("strAwayTeam") or "").strip()
            hg = pd.to_numeric(e.get("intHomeScore"), errors="coerce")
            ag = pd.to_numeric(e.get("intAwayScore"), errors="coerce")
            dt = _tsdb_event_datetime(e)
            if not home or not away or pd.isna(dt) or pd.isna(hg) or pd.isna(ag):
                continue
            # eventslast is supposed to be completed, but keep only matches with scores.
            rows.append({
                "date": dt, "home": home, "away": away,
                "hg": float(hg), "ag": float(ag),
                "league": str(e.get("strLeague") or ""),
                "source": "thesportsdb-history",
            })
        if not rows:
            log.warning("HISTORY RESCUE %s: API zwróciło 0 zakończonych meczów", team_name)
            return pd.DataFrame()
        out = pd.DataFrame(rows)
        out["date"] = pd.to_datetime(out["date"], utc=True, errors="coerce")
        out["home_key"] = out["home"].map(norm_team)
        out["away_key"] = out["away"].map(norm_team)
        return out.dropna(subset=["date", "hg", "ag"]).sort_values("date")
    except Exception as exc:
        log.warning("TheSportsDB historia %s: %s", team_name, exc)
        return pd.DataFrame()


def _tsdb_league_season_history(league_id, season_label):
    """Fetch a compact season slice from TheSportsDB.

    The team-specific v1 schedule is limited to one recent match on the free
    key, so for the exact-watch teams we also use the season endpoint.  We then
    keep only completed matches involving one of the four watched teams.
    """
    try:
        payload = tsdb_get("eventsseason.php", {"id": int(league_id), "s": season_label})
        events = payload.get("events") or []
        rows = []
        for e in events:
            home = str(e.get("strHomeTeam") or "").strip()
            away = str(e.get("strAwayTeam") or "").strip()
            hg = pd.to_numeric(e.get("intHomeScore"), errors="coerce")
            ag = pd.to_numeric(e.get("intAwayScore"), errors="coerce")
            dt = _tsdb_event_datetime(e)
            if not home or not away or pd.isna(dt) or pd.isna(hg) or pd.isna(ag):
                continue
            rows.append({
                "date": dt, "home": home, "away": away,
                "hg": float(hg), "ag": float(ag),
                "league": str(e.get("strLeague") or ""),
                "source": "thesportsdb-season",
            })
        if not rows:
            return pd.DataFrame()
        out = pd.DataFrame(rows)
        out["date"] = pd.to_datetime(out["date"], utc=True, errors="coerce")
        out["home_key"] = out["home"].map(norm_team)
        out["away_key"] = out["away"].map(norm_team)
        return out.dropna(subset=["date", "hg", "ag"]).sort_values("date")
    except Exception as exc:
        log.warning("TheSportsDB sezon %s/%s: %s", league_id, season_label, exc)
        return pd.DataFrame()


def _api_h2h_history(home_team, away_team, last=10):
    """Real H2H history from API-Football; used only when the targeted source is short."""
    if not API_KEY or not api_budget_available():
        return pd.DataFrame()
    try:
        home_id = api_team_search(home_team)
        away_id = api_team_search(away_team)
        if not home_id or not away_id or not api_budget_available():
            return pd.DataFrame()
        data = api("/fixtures/headtohead", {
            "h2h": f"{int(home_id)}-{int(away_id)}",
            "last": int(last),
            "status": "FT-AET-PEN",
        })
        rows = []
        for f in data:
            teams = f.get("teams", {})
            home = str((teams.get("home") or {}).get("name") or "").strip()
            away = str((teams.get("away") or {}).get("name") or "").strip()
            goals = f.get("goals") or {}
            hg = pd.to_numeric(goals.get("home"), errors="coerce")
            ag = pd.to_numeric(goals.get("away"), errors="coerce")
            dt = pd.to_datetime((f.get("fixture") or {}).get("date"), utc=True, errors="coerce")
            if not home or not away or pd.isna(hg) or pd.isna(ag) or pd.isna(dt):
                continue
            rows.append({
                "date": dt, "home": home, "away": away,
                "hg": float(hg), "ag": float(ag),
                "league": str((f.get("league") or {}).get("name") or ""),
                "source": "api-football-h2h",
            })
        if not rows:
            return pd.DataFrame()
        out = pd.DataFrame(rows)
        out["home_key"] = out["home"].map(norm_team)
        out["away_key"] = out["away"].map(norm_team)
        return out.drop_duplicates(subset=["date", "home_key", "away_key"]).sort_values("date")
    except Exception as exc:
        log.warning("API-Football H2H %s-%s: %s", home_team, away_team, exc)
        return pd.DataFrame()


def _api_team_history(team_name, limit=60):
    """Fetch deep real team history and keep trying until >=20 H + >=20 A."""
    if not API_KEY or not api_budget_available():
        return pd.DataFrame()
    try:
        team_id = api_team_search(team_name)
        if not team_id:
            return pd.DataFrame()
        rows = []

        def collect(data, source_label):
            for f in data or []:
                teams = f.get("teams", {})
                home = str((teams.get("home") or {}).get("name") or "").strip()
                away = str((teams.get("away") or {}).get("name") or "").strip()
                goals = f.get("goals") or {}
                hg = pd.to_numeric(goals.get("home"), errors="coerce")
                ag = pd.to_numeric(goals.get("away"), errors="coerce")
                dt = pd.to_datetime((f.get("fixture") or {}).get("date"), utc=True, errors="coerce")
                status_short = str(((f.get("fixture") or {}).get("status") or {}).get("short") or "").upper()
                if status_short and status_short not in {"FT", "AET", "PEN"}:
                    continue
                if not home or not away or pd.isna(hg) or pd.isna(ag) or pd.isna(dt):
                    continue
                rows.append({"date": dt, "home": home, "away": away,
                             "hg": float(hg), "ag": float(ag),
                             "league": str((f.get("league") or {}).get("name") or ""),
                             "source": source_label})

        # One cross-season request first; this is the key fix for the old 8/3 etc. samples.
        if api_budget_available():
            try:
                data = api("/fixtures", {"team": int(team_id), "last": max(100, int(limit))})
                collect(data, "api-football-last100")
            except Exception as exc:
                log.warning("API-Football historia %s last=100: %s", team_name, exc)

        seasons = []
        for y in (CURRENT_SEASON, CURRENT_SEASON-1, CURRENT_SEASON-2, CURRENT_SEASON-3, CURRENT_SEASON-4, 2024):
            if y not in seasons:
                seasons.append(y)
        hk = norm_team(team_name)
        for season in seasons:
            tmp = pd.DataFrame(rows)
            if not tmp.empty:
                tmp["home_key"] = tmp["home"].map(norm_team)
                tmp["away_key"] = tmp["away"].map(norm_team)
                if int((tmp["home_key"] == hk).sum()) >= 20 and int((tmp["away_key"] == hk).sum()) >= 20:
                    break
            if not api_budget_available():
                break
            try:
                data = api("/fixtures", {"team": int(team_id), "season": int(season), "last": int(limit)})
                collect(data, f"api-football-{season}")
            except Exception as exc:
                log.warning("API-Football historia %s sezon %s: %s", team_name, season, exc)

        if not rows:
            return pd.DataFrame()
        out = pd.DataFrame(rows)
        out["date"] = pd.to_datetime(out["date"], utc=True, errors="coerce")
        out["home_key"] = out["home"].map(norm_team)
        out["away_key"] = out["away"].map(norm_team)
        return out.dropna(subset=["date", "hg", "ag"]).drop_duplicates(
            subset=["date", "home_key", "away_key"]
        ).sort_values("date")
    except Exception as exc:
        log.warning("API-Football historia %s: %s", team_name, exc)
        return pd.DataFrame()

def _tsdb_brazil_target_history(targets, home_n=20, away_n=20, h2h_n=5):
    """Build a real targeted sample for the watched Brazilian Serie B teams.

    TheSportsDB's team-specific ``eventslast`` endpoint only exposes a small
    recent slice, so asking it for ``limit=100`` does *not* actually give the
    model 100 matches.  For the current Brazil test we therefore use the
    league-season endpoint (league 4404 = Brazilian Serie B) and collect
    completed matches across multiple real seasons.

    Guarantees, when the source contains enough historical fixtures:
      * last up to 25 HOME matches for every watched team
      * last up to 25 AWAY matches for every watched team
      * last 5 H2H meetings for every watched pair

    We never manufacture missing matches.  If a source genuinely has fewer
    than the requested amount, the returned sample is smaller and diagnostics
    can report the shortage.
    """
    target_names = list(dict.fromkeys(str(x) for x in targets))
    target_keys = {norm_team(x) for x in target_names}
    if len(target_names) < 2:
        return pd.DataFrame()

    pairs = []
    for i, a in enumerate(target_names):
        for b in target_names[i + 1:]:
            pairs.append((norm_team(a), norm_team(b)))

    frames = []
    # Current season first, then previous seasons.  2019 is a safety net for
    # H2H pairs that do not reach five meetings in the last few campaigns.
    years = list(range(CURRENT_SEASON, max(2019, CURRENT_SEASON - 7) - 1, -1))

    def _pair_match(row, a, b):
        hk, ak = row["home_key"], row["away_key"]
        return (hk == a and ak == b) or (hk == b and ak == a)

    for year in years:
        x = _tsdb_league_season_history(4404, str(year))
        if x.empty:
            # Some TheSportsDB seasons are exposed with a split label.  Try it
            # only when the plain season label returned nothing.
            x = _tsdb_league_season_history(4404, f"{year}-{year + 1}")
        if x.empty:
            continue

        mask = x["home_key"].isin(target_keys) | x["away_key"].isin(target_keys)
        x = x.loc[mask].copy()
        if x.empty:
            continue
        frames.append(x)

        # Stop once the requested real sample is already available.
        tmp = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["date", "home_key", "away_key"]
        )
        enough_teams = True
        for key in target_keys:
            h = int((tmp["home_key"] == key).sum())
            a = int((tmp["away_key"] == key).sum())
            if h < home_n or a < away_n:
                enough_teams = False
                break
        enough_h2h = all(
            int(tmp.apply(lambda r, aa=a, bb=b: _pair_match(r, aa, bb), axis=1).sum()) >= h2h_n
            for a, b in pairs
        )
        if enough_teams and enough_h2h:
            break

    if not frames:
        return pd.DataFrame()

    all_matches = pd.concat(frames, ignore_index=True)
    all_matches["date"] = pd.to_datetime(all_matches["date"], utc=True, errors="coerce")
    all_matches = (
        all_matches.dropna(subset=["date", "hg", "ag"])
        .drop_duplicates(subset=["date", "home_key", "away_key"])
        .sort_values("date")
    )

    selected = []
    # Exactly the requested recent venue samples: up to 25 at home + 25 away.
    for key in target_keys:
        home_rows = all_matches.loc[all_matches["home_key"] == key].tail(home_n)
        away_rows = all_matches.loc[all_matches["away_key"] == key].tail(away_n)
        selected.extend([home_rows, away_rows])

    # Always add at least the latest five H2H meetings when they exist, even if
    # they fall outside the selected venue windows.
    for a, b in pairs:
        h2h = all_matches.loc[
            all_matches.apply(lambda r, aa=a, bb=b: _pair_match(r, aa, bb), axis=1)
        ].tail(h2h_n)
        selected.append(h2h)

    out = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    if out.empty:
        return out
    out = out.drop_duplicates(subset=["date", "home_key", "away_key"]).sort_values("date")
    out["source"] = out.get("source", "thesportsdb-brazil-serie-b-targeted").fillna(
        "thesportsdb-brazil-serie-b-targeted"
    )
    return out.reset_index(drop=True)



def _apify_actor_call(run_input):
    """Run FlashScore Scraper Live on Apify and return its Dataset items.

    This is intentionally isolated from the prediction engine. If Apify is
    unavailable, the existing cached history remains usable and the bot does
    not fabricate any matches.
    """
    if not APIFY_TOKEN or not APIFY_HISTORY_ENABLED:
        return []
    url = f"https://api.apify.com/v2/acts/{APIFY_ACTOR_ID.replace('/', '~')}/runs"
    try:
        r = requests.post(
            url,
            params={"token": APIFY_TOKEN},
            json=run_input,
            timeout=min(APIFY_TIMEOUT, 60),
        )
        r.raise_for_status()
        run = r.json().get("data") or {}
        run_id = run.get("id")
        dataset_id = run.get("defaultDatasetId")
        if not dataset_id:
            raise RuntimeError(f"Apify nie zwróciło defaultDatasetId (run={run_id})")
        state = {"run_id": run_id, "dataset_id": dataset_id, "started_at": now().isoformat()}
        APIFY_RUN_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        # The synchronous endpoint may return after the actor run is finished;
        # if not, poll the run until terminal state.
        status_url = f"https://api.apify.com/v2/actor-runs/{run_id}"
        deadline = time.time() + APIFY_TIMEOUT
        while time.time() < deadline:
            rr = requests.get(status_url, params={"token": APIFY_TOKEN}, timeout=30)
            rr.raise_for_status()
            status = ((rr.json().get("data") or {}).get("status") or "").upper()
            if status in {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}:
                if status != "SUCCEEDED":
                    raise RuntimeError(f"Apify run zakończył się statusem {status}")
                break
            time.sleep(5)
        else:
            raise TimeoutError("Przekroczono czas oczekiwania na Apify")

        items_url = f"https://api.apify.com/v2/datasets/{dataset_id}/items"
        rr = requests.get(
            items_url,
            params={"token": APIFY_TOKEN, "clean": "true", "format": "json", "limit": 5000},
            timeout=120,
        )
        rr.raise_for_status()
        items = rr.json()
        if not isinstance(items, list):
            raise RuntimeError("Apify Dataset nie zwrócił listy rekordów")
        log.warning("FLASHSCORE/APIFY: pobrano %d rekordów", len(items))
        return items
    except Exception as exc:
        log.warning("FLASHSCORE/APIFY: %s", exc)
        return []


def _apify_parse_score(obj):
    score = obj.get("score") if isinstance(obj, dict) else None
    if isinstance(score, dict):
        hg = pd.to_numeric(score.get("home"), errors="coerce")
        ag = pd.to_numeric(score.get("away"), errors="coerce")
        if pd.notna(hg) and pd.notna(ag):
            return float(hg), float(ag)
    if isinstance(score, str):
        m = re.search(r"(\d+)\s*[-:]\s*(\d+)", score)
        if m:
            return float(m.group(1)), float(m.group(2))
    hg = pd.to_numeric(obj.get("home_score"), errors="coerce") if isinstance(obj, dict) else float("nan")
    ag = pd.to_numeric(obj.get("away_score"), errors="coerce") if isinstance(obj, dict) else float("nan")
    if pd.notna(hg) and pd.notna(ag):
        return float(hg), float(ag)
    return float("nan"), float("nan")


def _apify_parse_date(obj):
    if not isinstance(obj, dict):
        return pd.NaT
    for key in ("date", "start_time", "datetime", "match_date"):
        if obj.get(key):
            dt = pd.to_datetime(obj.get(key), utc=True, errors="coerce", dayfirst=True)
            if pd.notna(dt):
                return dt
    return pd.NaT


def _flashscore_stat_pair(statistics, *aliases):
    """Return (home, away) values from Flashscore's variable statistic schema."""
    if not isinstance(statistics, dict):
        return None, None
    wanted = {str(a).strip().lower().replace("_", " ") for a in aliases}
    for key, value in statistics.items():
        if str(key).strip().lower().replace("_", " ") not in wanted:
            continue
        if isinstance(value, dict):
            h = value.get("home", value.get("home_value", value.get("1")))
            a = value.get("away", value.get("away_value", value.get("2")))
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            h, a = value[0], value[1]
        else:
            continue
        def num(x):
            if x is None:
                return None
            m = re.search(r"-?\d+(?:[.,]\d+)?", str(x).replace("%", ""))
            return float(m.group(0).replace(",", ".")) if m else None
        return num(h), num(a)
    return None, None


def _apify_snapshot_matches(item):
    """Flatten Flashscore historical snapshots while retaining verified stats/events.

    Statistics are stored only when the Flashscore snapshot actually supplies them.
    Missing xG, possession, shots, corners, scorers, assists or injury information
    remain empty; no values are inferred from the scoreline.
    """
    snap = item.get("historical_snapshot") if isinstance(item, dict) else None
    if not isinstance(snap, dict):
        return []
    hd = snap.get("historical_data") or {}
    rows = []
    buckets = [
        ("home_team", hd.get("home_team") or {}),
        ("away_team", hd.get("away_team") or {}),
        ("h2h", hd.get("h2h") or {}),
    ]
    for bucket, data in buckets:
        matches = data.get("matches") or [] if isinstance(data, dict) else []
        for m in matches:
            if not isinstance(m, dict):
                continue
            home = str(m.get("home_team") or m.get("home") or "").strip()
            away = str(m.get("away_team") or m.get("away") or "").strip()
            dt = _apify_parse_date(m)
            hg, ag = _apify_parse_score(m)
            if not home or not away or pd.isna(dt) or pd.isna(hg) or pd.isna(ag):
                continue
            stats = m.get("statistics") or m.get("stats") or {}
            if not isinstance(stats, dict):
                stats = {}
            xgh, xga = _flashscore_stat_pair(stats, "Expected Goals", "xG", "Expected goals (xG)")
            poss_h, poss_a = _flashscore_stat_pair(stats, "Ball Possession", "Possession")
            shots_h, shots_a = _flashscore_stat_pair(stats, "Total Shots", "Shots")
            sot_h, sot_a = _flashscore_stat_pair(stats, "Shots on Target", "On Target")
            corners_h, corners_a = _flashscore_stat_pair(stats, "Corner Kicks", "Corners")
            incidents = m.get("incidents") or m.get("events") or m.get("history") or []
            if not isinstance(incidents, list):
                incidents = []
            scorers, assists = [], []
            for ev in incidents:
                if not isinstance(ev, dict):
                    continue
                action = str(ev.get("action") or ev.get("type") or ev.get("incident") or "").lower()
                player = str(ev.get("player") or ev.get("player_name") or "").strip()
                assist = str(ev.get("assist") or ev.get("assist_player") or ev.get("assisted_by") or "").strip()
                if "goal" in action and player:
                    scorers.append(player)
                if assist:
                    assists.append(assist)
            rows.append({
                "date": dt, "home": home, "away": away, "hg": hg, "ag": ag,
                "league": str(m.get("league") or item.get("league") or ""),
                "source": f"flashscore-apify-{bucket}",
                "home_xg": xgh, "away_xg": xga,
                "home_possession": poss_h, "away_possession": poss_a,
                "home_shots": shots_h, "away_shots": shots_a,
                "home_shots_on_target": sot_h, "away_shots_on_target": sot_a,
                "home_corners": corners_h, "away_corners": corners_a,
                "scorers_json": json.dumps(scorers, ensure_ascii=False),
                "assists_json": json.dumps(assists, ensure_ascii=False),
                "statistics_json": json.dumps(stats, ensure_ascii=False),
                "incidents_json": json.dumps(incidents, ensure_ascii=False),
                "historical_bucket": bucket,
            })
    return rows


def _apify_fetch_target_history(force=False):
    """Fetch and cache FlashScore historical snapshots for today's target games."""
    if not APIFY_TOKEN or not APIFY_HISTORY_ENABLED:
        return pd.DataFrame()
    try:
        if APIFY_HISTORY_CACHE.exists() and not force:
            age_h = (time.time() - APIFY_HISTORY_CACHE.stat().st_mtime) / 3600.0
            if age_h < APIFY_HISTORY_REFRESH_HOURS:
                cached = pd.read_csv(APIFY_HISTORY_CACHE)
                if not cached.empty:
                    cached["date"] = pd.to_datetime(cached["date"], utc=True, errors="coerce")
                    return cached.dropna(subset=["date", "hg", "ag"])
        run_input = {
            "dayOffsets": APIFY_DAY_OFFSETS or ["0"],
            "sport": "football",
            "mode": "with-history",
            "historyFromYear": APIFY_HISTORY_YEAR,
        }
        items = _apify_actor_call(run_input)
        if not items:
            return pd.DataFrame()
        target_keys = {norm_team(x) for x in INTERNATIONAL_TARGETS}
        # Keep snapshots whose current fixture contains one of our watched teams.
        selected = []
        for item in items:
            hk = norm_team(str(item.get("home_team") or ""))
            ak = norm_team(str(item.get("away_team") or ""))
            if hk in target_keys or ak in target_keys:
                selected.extend(_apify_snapshot_matches(item))
        if not selected:
            # As a fallback, retain all flattened snapshots; later filtering
            # by watched teams prevents unrelated rows from affecting diagnostics.
            for item in items:
                selected.extend(_apify_snapshot_matches(item))
        out = pd.DataFrame(selected)
        if out.empty:
            return out
        out["date"] = pd.to_datetime(out["date"], utc=True, errors="coerce")
        out["hg"] = pd.to_numeric(out["hg"], errors="coerce")
        out["ag"] = pd.to_numeric(out["ag"], errors="coerce")
        out["home_key"] = out["home"].map(norm_team)
        out["away_key"] = out["away"].map(norm_team)
        out = out.dropna(subset=["date", "hg", "ag"]).drop_duplicates(
            subset=["date", "home_key", "away_key"], keep="last"
        ).sort_values("date").reset_index(drop=True)
        out.to_csv(APIFY_HISTORY_CACHE, index=False)
        log.warning("FLASHSCORE/APIFY: zapisano %d history rows", len(out))
        return out
    except Exception as exc:
        log.warning("FLASHSCORE/APIFY history parse: %s", exc)
        return pd.DataFrame()


def _load_targeted_exact_history(existing):
    """Build the exact-score history for the four currently watched club teams.

    For each watched club we keep up to 25 HOME + 25 AWAY completed matches
    available in the public league archives, plus all verified H2H meetings.
    """
    target_keys = {norm_team(t) for t in INTERNATIONAL_TARGETS}
    frames = []

    static = _static_team_database_df()
    if not static.empty:
        frames.append(static)

    public_df = _load_openfootball_history()
    if not public_df.empty:
        frames.append(public_df)
        log.warning("INTERNATIONALS: loaded %d relevant rows before venue trim", len(public_df))

    # FlashScore/Apify is the preferred detailed-history source. It may include
    # xG, possession, shots, corners and match incidents. The bridge is optional:
    # it runs only when APIFY_TOKEN is configured and never fabricates missing stats.
    flashscore_df = _apify_fetch_target_history(force=False)
    if not flashscore_df.empty:
        frames.append(flashscore_df)
        log.warning("FLASHSCORE detailed history: %d rows", len(flashscore_df))

    # Existing broad league history is filtered to the four watched clubs; unrelated
    # club matches cannot pollute this exact-score study.
    if existing is not None and not existing.empty:
        old = existing.copy()
        if "home_key" not in old.columns:
            old["home_key"] = old.get("home", pd.Series(dtype=str)).map(norm_team)
        if "away_key" not in old.columns:
            old["away_key"] = old.get("away", pd.Series(dtype=str)).map(norm_team)
        old = old[
            old["home_key"].isin(target_keys) | old["away_key"].isin(target_keys)
        ].copy()
        if not old.empty:
            frames.append(_normalise_international_history(old))

    if not frames:
        return pd.DataFrame()

    combined = _normalise_international_history(pd.concat(frames, ignore_index=True, sort=False))
    if combined.empty:
        return combined

    # Exclude future rows while allowing every completed match available today.
    cutoff = pd.Timestamp.now(tz="UTC")
    combined = combined[combined["date"] < cutoff].copy()

    selected_parts = []
    for team in INTERNATIONAL_TARGETS:
        k = norm_team(team)
        home_rows = combined[combined["home_key"] == k].sort_values("date", ascending=False).head(INTERNATIONAL_HOME_TARGET)
        away_rows = combined[combined["away_key"] == k].sort_values("date", ascending=False).head(INTERNATIONAL_AWAY_TARGET)
        selected_parts.extend([home_rows, away_rows])

    selected = pd.concat(selected_parts, ignore_index=True, sort=False) if selected_parts else pd.DataFrame()

    # Explicit H2H reserve: at least 20 recent meetings per pair, when source
    # coverage contains that many. This may reach further back than the venue
    # windows, which is intentional because H2H is a separate evidence layer.
    for a_name, b_name in (("Frosinone", "Lazio"), ("Lecce", "Inter")): 
        ak, bk = norm_team(a_name), norm_team(b_name)
        h2h = combined[
            ((combined["home_key"] == ak) & (combined["away_key"] == bk)) |
            ((combined["home_key"] == bk) & (combined["away_key"] == ak))
        ].sort_values("date", ascending=False).head(INTERNATIONAL_H2H_TARGET)
        if not h2h.empty:
            selected = pd.concat([selected, h2h], ignore_index=True, sort=False)
        log.warning(
            "INTERNATIONAL H2H %s-%s => %d/%d (source available: %d)",
            a_name, b_name, len(h2h), INTERNATIONAL_H2H_TARGET, int(
                (((combined["home_key"] == ak) & (combined["away_key"] == bk)) |
                 ((combined["home_key"] == bk) & (combined["away_key"] == ak))).sum()
            )
        )

    selected = _normalise_international_history(selected)
    selected = selected.drop_duplicates(
        subset=["date", "home_key", "away_key", "hg", "ag"], keep="last"
    ).sort_values("date").reset_index(drop=True)

    for team in INTERNATIONAL_TARGETS:
        k = norm_team(team)
        h = int((selected["home_key"] == k).sum())
        a = int((selected["away_key"] == k).sum())
        log.warning(
            "TARGET HISTORY %s => HOME=%d/%d AWAY=%d/%d",
            team, h, INTERNATIONAL_HOME_TARGET, a, INTERNATIONAL_AWAY_TARGET
        )

    try:
        selected.to_csv(HISTORY_CACHE, index=False)
    except Exception:
        pass
    return selected



def load_history():
    """
    Builds a local historical database from several free CSV sources.
    We use multiple seasons so the model is not trained only on 2024.
    """
    seasons_back = max(1, HISTORY_SEASONS)
    frames = []

    for year in range(CURRENT_SEASON - seasons_back, CURRENT_SEASON + 1):
        for code in FD_LEAGUES:
            raw = download_fd(year, code)
            converted = fd_to_internal(raw, code, year)
            if not converted.empty:
                frames.append(converted)

    if not frames:
        if HISTORY_CACHE.exists():
            try:
                cached = pd.read_csv(HISTORY_CACHE)
                cached["date"] = pd.to_datetime(cached["date"], utc=True, errors="coerce")
                cached["home_key"] = cached["home"].map(norm_team)
                cached["away_key"] = cached["away"].map(norm_team)
                return _load_targeted_exact_history(cached)
            except Exception:
                pass
        return _load_targeted_exact_history(pd.DataFrame())

    df = pd.concat(frames, ignore_index=True)

    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df["home_key"] = df["home"].map(norm_team)
    df["away_key"] = df["away"].map(norm_team)

    df = (
        df.drop_duplicates(
            subset=["date", "home_key", "away_key"],
            keep="last",
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    try:
        df.to_csv(HISTORY_CACHE, index=False)
    except Exception:
        pass

    # Important v27 fix: broad league CSVs can be valid but still contain no
    # current-season rows for the manually watched teams. Merge targeted live
    # team history so the exact-score engine gets real team-specific evidence.
    return _load_targeted_exact_history(df)


# ============================================================
# UPCOMING FIXTURES
# ============================================================

def parse_fd_upcoming():
    """
    Football-Data CSVs also contain future fixtures in many current-season
    files. This is our first choice because it costs zero API-Football calls.
    """
    frames = []

    # Current season first; previous season is useful around season boundaries.
    for code in FD_LEAGUES:
        raw = download_fd(CURRENT_SEASON, code)
        if raw.empty:
            continue

        if not {"Date", "HomeTeam", "AwayTeam"}.issubset(raw.columns):
            continue

        x = pd.DataFrame()
        x["date"] = pd.to_datetime(
            raw["Date"],
            format="mixed",
            dayfirst=True,
            errors="coerce",
        )
        x["home"] = raw["HomeTeam"].astype(str).str.strip()
        x["away"] = raw["AwayTeam"].astype(str).str.strip()

        if "FTHG" in raw.columns:
            x["hg"] = pd.to_numeric(raw["FTHG"], errors="coerce")
        else:
            x["hg"] = float("nan")

        if "FTAG" in raw.columns:
            x["ag"] = pd.to_numeric(raw["FTAG"], errors="coerce")
        else:
            x["ag"] = float("nan")

        x["league"] = FD_LEAGUES.get(code, code)
        x["source"] = "football-data"
        x["status"] = x.apply(
            lambda r: "FT"
            if pd.notna(r.hg) and pd.notna(r.ag)
            else "NS",
            axis=1,
        )

        frames.append(x)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["date"])

    # Normalize all fixture dates to UTC before comparing them.
    dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df["date"] = dates
    df = df.dropna(subset=["date"])

    # Keep upcoming games only.
    start = pd.Timestamp.now(tz="UTC")
    df = df[df["date"] >= start]

    return df.sort_values("date").drop_duplicates(
        subset=["date", "home", "away"],
    )


def api_fallback_fixtures():
    """
    API-Football is used only when Football-Data did not provide enough
    upcoming fixtures. We deliberately use today's date + next 2 days.
    Maximum calls are controlled by API_DAILY_BUDGET.
    """
    if not API_KEY or not api_general_budget_available():
        return pd.DataFrame()

    frames = []
    start = now().date()
    end = start + timedelta(days=2)

    for lid, league_name in API_LEAGUES.items():
        if not api_general_budget_available():
            break

        try:
            data = api(
                "/fixtures",
                {
                    "league": lid,
                    "season": CURRENT_SEASON,
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                    "timezone": TZ,
                },
            )

            for f in data:
                teams = f.get("teams", {})
                goals = f.get("goals", {})
                fixture = f.get("fixture", {})
                status = f.get("fixture", {}).get("status", {}).get("short", "")

                frames.append({
                    "id": fixture.get("id"),
                    "date": fixture.get("date"),
                    "home": teams.get("home", {}).get("name"),
                    "away": teams.get("away", {}).get("name"),
                    "hg": goals.get("home"),
                    "ag": goals.get("away"),
                    "league": league_name,
                    "status": status,
                    "source": "api-football",
                })

        except Exception as exc:
            log.warning("API fallback league %s: %s", lid, exc)

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    return df.dropna(subset=["date"])


# ============================================================
# THESPORTSDB — LIVE UPCOMING FIXTURES
# ============================================================

def tsdb_get(path, params=None):
    url = f"{TSDB_BASE}/{TSDB_KEY}/{path}"
    r = requests.get(url, params=params or {}, timeout=20)
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, dict) and payload.get("message") and not payload.get("events"):
        log.warning("TheSportsDB %s: %s", path, payload.get("message"))
    return payload


def _tsdb_event_datetime(event):
    # Prefer the API timestamp when available. Fall back to local date + time.
    stamp = event.get("strTimestamp")
    if stamp:
        dt = pd.to_datetime(stamp, utc=True, errors="coerce")
        if pd.notna(dt):
            return dt

    date_event = str(event.get("dateEvent") or "").strip()
    str_time = str(event.get("strTime") or "").strip()
    if not date_event:
        return pd.NaT

    raw = f"{date_event} {str_time}".strip()
    dt = pd.to_datetime(raw, errors="coerce")
    if pd.isna(dt):
        return pd.NaT
    try:
        return dt.tz_localize(TZ).tz_convert("UTC")
    except Exception:
        return pd.Timestamp(dt, tz="UTC")


def parse_tsdb_upcoming():
    """
    Gets real upcoming football matches from TheSportsDB.
    The free API supports day-based schedules; seven days gives the bot
    a dependable live fixture pool even when Football-Data has no current
    season file yet.
    """
    frames = []
    today = now().date()
    days = max(1, min(TSDB_DAYS_AHEAD, 10))

    for offset in range(days):
        day = today + timedelta(days=offset)
        try:
            payload = tsdb_get("eventsday.php", {
                "d": day.isoformat(),
                "s": "Soccer",
            })
        except Exception as exc:
            log.warning("TheSportsDB %s: %s", day, exc)
            continue

        events = payload.get("events") or []
        for e in events:
            home = str(e.get("strHomeTeam") or "").strip()
            away = str(e.get("strAwayTeam") or "").strip()
            if not home or not away:
                continue

            dt = _tsdb_event_datetime(e)
            if pd.isna(dt):
                continue

            status = str(e.get("strStatus") or "").upper().strip()
            hg = safe_float(e.get("intHomeScore"))
            ag = safe_float(e.get("intAwayScore"))
            if status in {"FT", "AET", "PEN", "CANC", "CANCELLED", "POSTPONED"}:
                if status in {"FT", "AET", "PEN"}:
                    match_status = status
                else:
                    match_status = status
            else:
                match_status = "NS"

            frames.append({
                "id": e.get("idEvent"),
                "date": dt,
                "home": home,
                "away": away,
                "hg": hg,
                "ag": ag,
                "league": str(e.get("strLeague") or ""),
                "source": "thesportsdb",
                "status": match_status,
            })

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[df["date"] >= pd.Timestamp.now(tz="UTC")]
    df["home_key"] = df["home"].map(norm_team)
    df["away_key"] = df["away"].map(norm_team)
    return df.sort_values("date").drop_duplicates(
        subset=["date", "home_key", "away_key"], keep="first"
    )


def _manual_test_fixtures():
    """Fixed fixture pool for TEST_MODE: two user-selected Argentina matches for today."""
    today = now().date()
    rows = [
        {"home": "Londrina", "away": "Ponte Preta", "league": "Brazil Série B", "status": "NS", "date": "2026-09-15T22:30:00+00:00", "source": "static-verified"},
        {"home": "Nautico", "away": "Operario", "league": "Brazil Série B", "status": "NS", "date": "2026-09-15T22:30:00+00:00", "source": "static-verified"},
    ]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df["home_key"] = df["home"].map(norm_team)
    df["away_key"] = df["away"].map(norm_team)
    return df


def _today_utc():
    """Return today's UTC timestamp for manually watched fixtures."""
    return pd.Timestamp.now(tz="UTC").normalize()


def _resolve_manual_fixture_dates(fixtures):
    """Resolve real kickoff when available; unknown date is not treated as finished."""
    fixtures = fixtures.copy()
    if fixtures.empty:
        return fixtures

    feeds = []
    for name in ("fetch_fixtures", "get_fixtures", "load_fixtures", "fetch_upcoming_fixtures"):
        fn = globals().get(name)
        if callable(fn):
            try:
                data = fn()
                if isinstance(data, pd.DataFrame) and not data.empty:
                    feeds.append(data)
            except Exception:
                pass

    if not feeds:
        return fixtures

    feed = pd.concat(feeds, ignore_index=True)
    lower = {str(c).lower(): c for c in feed.columns}

    def col(*names):
        for n in names:
            if n in lower:
                return lower[n]
        return None

    hc = col("home", "home_team", "hometeam")
    ac = col("away", "away_team", "awayteam")
    dc = col("date", "datetime", "fixture_date", "kickoff", "match_date")
    if not hc or not ac or not dc:
        return fixtures

    for i, row in fixtures.iterrows():
        home = str(row["home"]).strip().casefold()
        away = str(row["away"]).strip().casefold()
        m = feed[
            feed[hc].astype(str).str.strip().str.casefold().eq(home)
            & feed[ac].astype(str).str.strip().str.casefold().eq(away)
        ]
        if not m.empty:
            dates = pd.to_datetime(m[dc], utc=True, errors="coerce").dropna()
            if not dates.empty:
                fixtures.at[i, "date"] = dates.min()

    return fixtures


def _manual_exact_watch_fixtures():
    """Two user-selected Serie A fixtures on Friday 18 December 2026 (Warsaw time)."""
    return pd.DataFrame([
        {"home": "Frosinone", "away": "Lazio", "league": "Serie A",
         "date": "2026-12-18T18:30:00+01:00", "stadium": "Stadio Benito Stirpe",
         "context": {"stadium": "Stadio Benito Stirpe", "referee": "Simone Sozza", "assistants": "Alberto Tegoni; Khaled Bahri",
                     "fourth_official": "Arena", "VAR": "Pezzuto", "AVAR": "Camplone",
                     "weather_city": "Frosinone", "weather_source": "Open-Meteo hourly forecast at kickoff"}},
        {"home": "Lecce", "away": "Inter", "league": "Serie A",
         "date": "2026-12-18T20:45:00+01:00", "stadium": "Stadio Ettore Giardiniero – Via del Mare",
         "context": {"stadium": "Stadio Ettore Giardiniero – Via del Mare", "referee": "Juan Luca Sacchi", "assistants": "Alessandro Costanzo; Luigi Rossi",
                     "fourth_official": "Marchetti", "VAR": "Ghersini", "AVAR": "Marini",
                     "weather_city": "Lecce", "weather_source": "Open-Meteo hourly forecast at kickoff"}},
    ])

def upcoming():
    """
    Zero API calls in the normal case.
    Cache is used so repeated /typy commands do not download again.
    """
    if FIXTURE_CACHE.exists():
        age = time.time() - FIXTURE_CACHE.stat().st_mtime
        if age < FIXTURE_CACHE_MINUTES * 60:
            try:
                cached = pd.read_csv(FIXTURE_CACHE)
                cached["date"] = pd.to_datetime(
                    cached["date"], utc=True, errors="coerce"
                )
                cached = cached.dropna(subset=["date"]).sort_values("date")
                cached = cached[cached["date"] >= pd.Timestamp.now(tz="UTC")]
                # Old cache files from previous versions did not contain the
                # live TheSportsDB source. Rebuild those instead of trusting
                # potentially incomplete fixture data.
                has_live_source = "source" in cached.columns and cached["source"].astype(str).str.contains("thesportsdb", case=False, na=False).any()
                if not cached.empty and has_live_source:
                    return cached
            except Exception:
                pass

    sources = []

    # 1) TheSportsDB: live fixtures.
    tsdb_df = parse_tsdb_upcoming()
    if not tsdb_df.empty:
        sources.append(tsdb_df)

    # 2) Football-Data: useful when its current CSV already contains fixtures.
    fd_df = parse_fd_upcoming()
    if not fd_df.empty:
        sources.append(fd_df)

    # 3) API-Football: last-resort fallback.
    if sum(len(x) for x in sources) < 3:
        api_df = api_fallback_fixtures()
        if not api_df.empty:
            sources.append(api_df)

    if not sources:
        return pd.DataFrame()

    df = pd.concat(sources, ignore_index=True)

    if df.empty:
        return df

    df["home_key"] = df["home"].map(norm_team)
    df["away_key"] = df["away"].map(norm_team)
    # Prefer live TheSportsDB over static/duplicated copies of the same game.
    source_rank = {"thesportsdb": 0, "api-football": 1, "football-data": 2}
    df["_source_rank"] = df.get("source", "football-data").map(source_rank).fillna(9)
    df = df.sort_values(["date", "_source_rank"])
    df = df.drop_duplicates(
        subset=["date", "home_key", "away_key"],
        keep="first",
    ).drop(columns=["_source_rank"], errors="ignore")

    try:
        df.to_csv(FIXTURE_CACHE, index=False)
    except Exception:
        pass

    return df


# ============================================================
# STATISTICAL ENGINE
# ============================================================

def poisson(k, lam):
    if lam <= 0:
        return 0.0
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def competition_tier(league_name):
    """UEFA-first competition tier: 3 UCL, 2 UEL, 1 UECL, 0 elsewhere."""
    key = re.sub(r"\s+", " ", str(league_name or "").strip().lower())
    return UEFA_COMPETITION_TIERS.get(key, NON_UEFA_TIER)


def is_uefa_competition(league_name):
    return competition_tier(league_name) > 0


def competition_priority(league_name):
    """Large score bonus for UEFA competitions without making non-UEFA invisible."""
    tier = competition_tier(league_name)
    return {
        3: 1.00,
        2: 0.94,
        1: 0.88,
        0: 0.00,
    }.get(tier, 0.0)


def _safe_mode(values):
    vals = [int(v) for v in values if pd.notna(v)]
    if not vals:
        return None, 0
    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts, key=lambda k: (counts[k], -abs(k - sum(vals)/len(vals))))
    return best, counts[best]


def historical_patterns(df, home, away, before=None):
    """
    Detect repeatable historical patterns without treating them as destiny.
    Uses recent venue-specific scoring, score-mode recurrence, result streaks
    and low-weight pair-specific H2H score recurrence.
    """
    hs = recent_team_matches(df, home, n=30, before=before)
    aw = recent_team_matches(df, away, n=30, before=before)

    def team_view(x, team, venue):
        wanted = norm_team(team)
        if venue == "home":
            x = x[x["home_key"] == wanted].copy()
            gf = pd.to_numeric(x["hg"], errors="coerce")
            ga = pd.to_numeric(x["ag"], errors="coerce")
        else:
            x = x[x["away_key"] == wanted].copy()
            gf = pd.to_numeric(x["ag"], errors="coerce")
            ga = pd.to_numeric(x["hg"], errors="coerce")
        x = x.assign(_gf=gf, _ga=ga).dropna(subset=["_gf", "_ga"])
        scores = [f"{int(gf)}:{int(ga)}" for gf, ga in zip(x["_gf"], x["_ga"])]
        wins = sum(1 for gf, ga in zip(x["_gf"], x["_ga"]) if gf > ga)
        draws = sum(1 for gf, ga in zip(x["_gf"], x["_ga"]) if gf == ga)
        losses = sum(1 for gf, ga in zip(x["_gf"], x["_ga"]) if gf < ga)
        mode_gf, mode_gf_n = _safe_mode(x["_gf"].tolist())
        mode_ga, mode_ga_n = _safe_mode(x["_ga"].tolist())
        return {
            "scores": scores,
            "wins": wins, "draws": draws, "losses": losses,
            "mode_gf": mode_gf, "mode_ga": mode_ga,
            "mode_gf_count": mode_gf_n, "mode_ga_count": mode_ga_n,
            "sample": len(x),
        }

    h = team_view(hs, home, "home")
    a = team_view(aw, away, "away")

    pair = df[
        (((df.home_key == norm_team(home)) & (df.away_key == norm_team(away))) |
         ((df.home_key == norm_team(away)) & (df.away_key == norm_team(home))))
    ].copy()
    if before is not None:
        b = pd.to_datetime(before, utc=True, errors="coerce")
        pair = pair[pd.to_datetime(pair["date"], utc=True, errors="coerce") < b]
    pair = pair.sort_values("date").tail(12)

    repeated_scores = {}
    for _, r in pair.iterrows():
        if norm_team(r.home) == norm_team(home):
            score = f"{int(r.hg)}:{int(r.ag)}"
        else:
            score = f"{int(r.ag)}:{int(r.hg)}"
        repeated_scores[score] = repeated_scores.get(score, 0) + 1

    h_share = max(h["mode_gf_count"], h["mode_ga_count"]) / max(1, h["sample"])
    a_share = max(a["mode_gf_count"], a["mode_ga_count"]) / max(1, a["sample"])
    h_result_bias = (h["wins"] + 0.5 * h["draws"]) / max(1, h["sample"])
    a_result_bias = (a["wins"] + 0.5 * a["draws"]) / max(1, a["sample"])

    return {
        "home_mode_gf": h["mode_gf"] or 0.0,
        "home_mode_ga": h["mode_ga"] or 0.0,
        "away_mode_gf": a["mode_gf"] or 0.0,
        "away_mode_ga": a["mode_ga"] or 0.0,
        "home_pattern_share": h_share,
        "away_pattern_share": a_share,
        "home_result_bias": h_result_bias,
        "away_result_bias": a_result_bias,
        "h2h_repeated_score": max(repeated_scores.values()) if repeated_scores else 0,
        "h2h_sample": len(pair),
    }


def recent_team_matches(df, team, n=12, before=None):
    x = df[
        (df.home_key == norm_team(team)) |
        (df.away_key == norm_team(team))
    ].copy()

    if before is not None:
        b = pd.to_datetime(before, utc=True, errors="coerce")
        dates = pd.to_datetime(x["date"], utc=True, errors="coerce")
        x = x[dates < b]

    return x.sort_values("date").tail(n)


def team_strength(df, team, before=None):
    """
    Returns attack, defence, form and home/away-specific averages.
    """
    x = recent_team_matches(df, team, n=15, before=before)

    if x.empty:
        return {
            "gf": 1.20,
            "ga": 1.20,
            "form": 0.50,
            "home_gf": 1.20,
            "home_ga": 1.20,
            "away_gf": 1.20,
            "away_ga": 1.20,
            "matches": 0,
        }

    rows = []
    for _, r in x.iterrows():
        if norm_team(r.home) == norm_team(team):
            gf, ga = r.hg, r.ag
            venue = "home"
        else:
            gf, ga = r.ag, r.hg
            venue = "away"

        rows.append((gf, ga, venue))

    z = pd.DataFrame(rows, columns=["gf", "ga", "venue"])

    # Recency weighting: recent matches matter more.
    weights = [0.65 ** i for i in range(len(z) - 1, -1, -1)]
    z["w"] = weights

    def wmean(col):
        return float((z[col] * z["w"]).sum() / z["w"].sum())

    gf = wmean("gf")
    ga = wmean("ga")

    points = []
    for _, r in z.iterrows():
        points.append(
            3 if r.gf > r.ga else 1 if r.gf == r.ga else 0
        )
    z["points"] = points
    form = float((z["points"] * z["w"]).sum() / (3 * z["w"].sum()))

    home_z = z[z.venue == "home"]
    away_z = z[z.venue == "away"]

    home_gf = (
        float((home_z.gf * home_z.w).sum() / home_z.w.sum())
        if not home_z.empty else gf
    )
    home_ga = (
        float((home_z.ga * home_z.w).sum() / home_z.w.sum())
        if not home_z.empty else ga
    )
    away_gf = (
        float((away_z.gf * away_z.w).sum() / away_z.w.sum())
        if not away_z.empty else gf
    )
    away_ga = (
        float((away_z.ga * away_z.w).sum() / away_z.w.sum())
        if not away_z.empty else ga
    )

    return {
        "gf": gf,
        "ga": ga,
        "form": form,
        "home_gf": home_gf,
        "home_ga": home_ga,
        "away_gf": away_gf,
        "away_ga": away_ga,
        "matches": len(z),
    }


def elo_ratings(df, before=None):
    """
    Elo calculated chronologically. If before is supplied, future matches
    are excluded to avoid data leakage.
    """
    x = df.sort_values("date").copy()
    if before is not None:
        b = pd.to_datetime(before, utc=True, errors="coerce")
        dates = pd.to_datetime(x["date"], utc=True, errors="coerce")
        x = x[dates < b]

    elo = {}

    for _, r in x.iterrows():
        h = norm_team(r.home)
        a = norm_team(r.away)

        rh = elo.get(h, 1500.0)
        ra = elo.get(a, 1500.0)

        expected_h = 1 / (1 + 10 ** ((ra - rh - 55) / 400))
        actual_h = (
            1.0 if r.hg > r.ag
            else 0.5 if r.hg == r.ag
            else 0.0
        )

        margin = max(
            1.0,
            math.log1p(abs(float(r.hg) - float(r.ag))) * 1.6,
        )

        k = 22 * margin

        elo[h] = rh + k * (actual_h - expected_h)
        elo[a] = ra + k * ((1 - actual_h) - (1 - expected_h))

    return elo


def league_goal_average(df, league, before=None):
    x = df[df.league == league].copy()

    if before is not None:
        b = pd.to_datetime(before, utc=True, errors="coerce")
        dates = pd.to_datetime(x["date"], utc=True, errors="coerce")
        x = x[dates < b]

    x = x.dropna(subset=["hg", "ag"]).tail(800)

    if x.empty:
        return 1.35, 1.10

    return float(x.hg.mean()), float(x.ag.mean())


def h2h_adjustment(df, home, away, before=None):
    """
    Small H2H adjustment only. H2H is deliberately low-weight because
    old meetings are much less informative than current team strength.
    """
    hk = norm_team(home)
    ak = norm_team(away)

    x = df[
        (
            (df.home_key == hk) & (df.away_key == ak)
        ) |
        (
            (df.home_key == ak) & (df.away_key == hk)
        )
    ].copy()

    if before is not None:
        b = pd.to_datetime(before, utc=True, errors="coerce")
        dates = pd.to_datetime(x["date"], utc=True, errors="coerce")
        x = x[dates < b]

    x = x.sort_values("date").tail(6)

    if len(x) < 2:
        return 1.0, 1.0

    home_goals = []
    away_goals = []

    for _, r in x.iterrows():
        if norm_team(r.home) == hk:
            home_goals.append(r.hg)
            away_goals.append(r.ag)
        else:
            home_goals.append(r.ag)
            away_goals.append(r.hg)

    h = sum(home_goals) / len(home_goals)
    a = sum(away_goals) / len(away_goals)

    # Very conservative influence.
    return (
        max(0.90, min(1.10, 1 + (h - 1.35) * 0.035)),
        max(0.90, min(1.10, 1 + (a - 1.05) * 0.035)),
    )


def market_probabilities(row):
    """
    Uses Football-Data odds only as a weak extra signal.
    We do NOT allow odds to dominate the statistical model.
    """
    oh = safe_float(row.get("odd_h", float("nan")))
    od = safe_float(row.get("odd_d", float("nan")))
    oa = safe_float(row.get("odd_a", float("nan")))

    if not all(math.isfinite(x) and x > 1 for x in (oh, od, oa)):
        return None

    inv = [1 / oh, 1 / od, 1 / oa]
    s = sum(inv)

    return {
        "h": inv[0] / s,
        "d": inv[1] / s,
        "a": inv[2] / s,
    }


def score_matrix(lh, la, max_goals=9):
    matrix = []

    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = poisson(h, lh) * poisson(a, la)
            matrix.append((p, h, a))

    return sorted(matrix, reverse=True)


def _empirical_goal_distribution(df, team, venue, before=None, n=20, max_goals=9):
    """Weighted goal distribution from the latest N matches at the requested venue.

    Important: filter home/away appearances BEFORE taking the tail. The old
    implementation took the last N matches overall and then filtered the venue,
    which meant a request for 100 home matches often used only about 50.
    """
    wanted = norm_team(team)
    if df is None or df.empty:
        return [1.0 / (max_goals + 1)] * (max_goals + 1), 0

    if venue == "home":
        x = df[df["home_key"] == wanted].copy()
        goal_col = "hg"
    else:
        x = df[df["away_key"] == wanted].copy()
        goal_col = "ag"

    if before is not None and not x.empty:
        b = pd.to_datetime(before, utc=True, errors="coerce")
        dates = pd.to_datetime(x["date"], utc=True, errors="coerce")
        x = x[dates < b]

    x = x.sort_values("date").tail(max(0, int(n)))
    goals = pd.to_numeric(x[goal_col], errors="coerce").dropna().tolist() if goal_col in x.columns else []
    if not goals:
        return [1.0 / (max_goals + 1)] * (max_goals + 1), 0

    # Old games still contribute, but recent appearances have larger weights.
    weights = [0.72 ** i for i in range(len(goals) - 1, -1, -1)]
    buckets = [0.75] * (max_goals + 1)
    for g, w in zip(goals, weights):
        idx = int(max(0, min(max_goals, round(float(g)))))
        buckets[idx] += w

    total = sum(buckets)
    return [b / total for b in buckets], len(goals)


def _score_agreement(blended, poisson_dist, empirical_dist):
    """How strongly the independent score models agree on the best score."""
    p_score = (poisson_dist[0][1], poisson_dist[0][2])
    e_matrix = sorted(
        [(p, h, a) for h, p_h in enumerate(empirical_dist["home"])
         for a, p_a in enumerate(empirical_dist["away"])
         for p in [p_h * p_a]],
        reverse=True,
    )
    e_score = (e_matrix[0][1], e_matrix[0][2])

    if p_score == e_score:
        return 1.0
    if abs(p_score[0] - e_score[0]) + abs(p_score[1] - e_score[1]) == 1:
        return 0.75
    if abs(p_score[0] - e_score[0]) + abs(p_score[1] - e_score[1]) == 2:
        return 0.50
    return 0.25



def _normalize_score_distribution(rows):
    """Normalize score probabilities and protect against numerical drift."""
    if not rows:
        return []
    vals = [(max(0.0, float(p)), int(h), int(a)) for p, h, a in rows]
    total = sum(p for p, _, _ in vals)
    if total <= 0:
        return [(1.0 / len(vals), h, a) for _, h, a in vals]
    return sorted([(p / total, h, a) for p, h, a in vals], reverse=True)


def _tail_mass_adjustment(score_h, score_a, base_prob, all_rows):
    """
    Hidden v26 signal: compare the candidate with the total probability mass
    of its goal band. A 5:1 is rewarded only when the model itself puts
    meaningful mass into high-scoring states.
    """
    try:
        total = sum(p for p, _, _ in all_rows)
        if total <= 0:
            return 1.0
        high = sum(
            p for p, h, a in all_rows
            if (h + a >= 4)
        ) / total
        candidate = max(1e-12, base_prob)
        # Small bounded correction; never manufactures a high score.
        if score_h + score_a >= 4:
            return max(0.88, min(1.16, 1.0 + 0.55 * (high - 0.20)))
        return max(0.92, min(1.08, 1.0 - 0.20 * max(0.0, high - 0.35)))
    except Exception:
        return 1.0


def _exact_score_matrix(lh, la, home_emp, away_emp, max_goals=9):
    """Blend Poisson and empirical venue-specific scoring distributions."""
    poisson_rows = []
    blended = []

    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            pp = poisson(h, lh) * poisson(a, la)
            ep = home_emp[h] * away_emp[a]
            # 65% structural Poisson model + 35% empirical form model.
            p = 0.65 * pp + 0.35 * ep
            poisson_rows.append((pp, h, a))
            blended.append((p, h, a))

    blended = _normalize_score_distribution(blended)
    poisson_rows = _normalize_score_distribution(poisson_rows)
    return blended, poisson_rows



def dixon_coles_tau(home_goals, away_goals, lam_home, lam_away, rho=-0.08):
    """Dixon-Coles low-score correction for correlated 0/0, 1/0, 0/1, 1/1 cells."""
    h, a = int(home_goals), int(away_goals)
    if h == 0 and a == 0:
        return max(0.50, 1 - (lam_home * lam_away * rho))
    if h == 1 and a == 0:
        return max(0.50, 1 + (lam_away * rho))
    if h == 0 and a == 1:
        return max(0.50, 1 + (lam_home * rho))
    if h == 1 and a == 1:
        return max(0.50, 1 - rho)
    return 1.0


def exact_score_context_multiplier(home, away, score_h, score_a, context=None):
    """Context multiplier for exact-score ranking; it never uses bookmaker odds."""
    if not context:
        return 1.0
    mult = 1.0
    first_h = context.get("first_leg_home_goals")
    first_a = context.get("first_leg_away_goals")
    if first_h is not None and first_a is not None:
        try:
            deficit = int(first_a) - int(first_h)
            # Current home side trails the tie: modestly increase scenarios with
            # >=2 home goals and modestly decrease passive 0/1-goal home outcomes.
            if deficit > 0:
                if score_h >= 2:
                    mult *= 1.0 + EXACT_WATCH_CONTEXT_STRENGTH
                elif score_h == 0:
                    mult *= 1.0 - EXACT_WATCH_CONTEXT_STRENGTH * 0.65
                elif score_h == 1:
                    mult *= 1.0 - EXACT_WATCH_CONTEXT_STRENGTH * 0.20
            elif deficit < 0:
                if score_a >= 2:
                    mult *= 1.0 + EXACT_WATCH_CONTEXT_STRENGTH * 0.65
                elif score_a == 0:
                    mult *= 1.0 - EXACT_WATCH_CONTEXT_STRENGTH * 0.20
        except Exception:
            pass
    return max(0.75, min(1.30, mult))


def _exact_score_calibration_factor(home, away, score):
    """Very small, conservative self-calibration from resolved historical watch samples."""
    try:
        cal = _exact_watch_calibration_load()
        samples = cal.get("samples", []) if isinstance(cal, dict) else []
        if not samples:
            return 1.0
        key_h, key_a = norm_team(home), norm_team(away)
        attempts = hits = 0
        for row in samples[-500:]:
            if norm_team(row.get("home", "")) != key_h or norm_team(row.get("away", "")) != key_a:
                continue
            preds = row.get("predicted_top3") or []
            if score in preds:
                attempts += 1
                hits += int(row.get("actual") == score)
        if attempts < 3:
            return 1.0
        # Shrink strongly toward 1.0; this prevents a tiny sample from overfitting.
        observed = (hits + 2.0) / (attempts + 4.0)
        return 0.90 + 0.20 * observed
    except Exception:
        return 1.0




def _safe_mean(values, default=0.0):
    try:
        vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        return sum(vals) / len(vals) if vals else default
    except Exception:
        return default


def _team_strength_snapshot(df, home, away):
    """Estimate relative strength only from available historical goals."""
    try:
        if df is None or df.empty or "home" not in df.columns or "away" not in df.columns:
            return None
        d = df.copy()
        hkey, akey = norm_team(home), norm_team(away)
        hr = d[d["home"].astype(str).map(norm_team) == hkey]
        ar = d[d["away"].astype(str).map(norm_team) == akey]
        if len(hr) < 3 or len(ar) < 3:
            return None
        hg = pd.to_numeric(hr["hg"], errors="coerce").dropna()
        ag = pd.to_numeric(ar["ag"], errors="coerce").dropna()
        if hg.empty or ag.empty:
            return None
        return {"home_attack": float(hg.mean()), "away_attack": float(ag.mean()),
                "n": int(min(len(hg), len(ag)))}
    except Exception:
        return None


def _lineup_signal(context):
    """Use lineup/absence information only if explicitly supplied by the caller."""
    if not isinstance(context, dict):
        return 1.0
    # Accepted numeric signal: >1 supports the candidate, <1 weakens it.
    for key in ("lineup_factor", "xi_factor", "availability_factor"):
        try:
            if key in context and context[key] is not None:
                return max(0.85, min(1.15, float(context[key])))
        except Exception:
            pass
    return 1.0


def _style_signal(context):
    """Optional tactical/style factor; no web or invented data."""
    if not isinstance(context, dict):
        return 1.0
    for key in ("style_factor", "tactical_factor", "matchup_factor"):
        try:
            if key in context and context[key] is not None:
                return max(0.88, min(1.12, float(context[key])))
        except Exception:
            pass
    return 1.0


def _late_signal(context):
    """Optional late-information factor, e.g. confirmed XI."""
    if not isinstance(context, dict):
        return 1.0
    for key in ("late_factor", "late_signal", "pre_match_factor"):
        try:
            if key in context and context[key] is not None:
                return max(0.90, min(1.10, float(context[key])))
        except Exception:
            pass
    return 1.0


def _find_col(df, names):
    """Return the first matching column name, case-insensitively."""
    if df is None or not hasattr(df, "columns"):
        return None
    cols = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in cols:
            return cols[name.lower()]
    return None


def _optional_xg_snapshot(df, home, away, before=None):
    """
    Optional xG/xGA signal. It is deliberately ignored when the data source
    does not contain xG columns, so the bot never invents xG.
    """
    try:
        if df is None or df.empty:
            return None
        d = df.copy()
        if before is not None and "date" in d.columns:
            d = d[d["date"] < before]
        xg_h = _find_col(d, ["home_xg", "xg_home", "home_xg_for", "hxg"])
        xg_a = _find_col(d, ["away_xg", "xg_away", "away_xg_for", "axg"])
        if not xg_h or not xg_a:
            return None
        rows_h = d[d["home"].astype(str).map(norm_team) == norm_team(home)].tail(12)
        rows_a = d[d["away"].astype(str).map(norm_team) == norm_team(away)].tail(12)
        if rows_h.empty or rows_a.empty:
            return None
        vals_h = pd.to_numeric(rows_h[xg_h], errors="coerce").dropna()
        vals_a = pd.to_numeric(rows_a[xg_a], errors="coerce").dropna()
        if len(vals_h) < 3 or len(vals_a) < 3:
            return None
        return {
            "home_xg": float(vals_h.mean()),
            "away_xg": float(vals_a.mean()),
            "n": int(min(len(vals_h), len(vals_a))),
        }
    except Exception:
        return None


def _bayesian_shrink(value, prior, strength):
    """Shrink sparse estimates toward a stable prior."""
    try:
        s = max(0.0, min(0.80, float(strength)))
        return (1.0 - s) * float(value) + s * float(prior)
    except Exception:
        return value


def _score_mc_probability(lh, la, h, a, sims=12000, seed_text=""):
    """
    Deterministic Monte-Carlo check of the Poisson score cell.
    A deterministic seed makes repeated 30-minute scans reproducible.
    """
    import random
    try:
        sims = max(1000, min(int(sims), 50000))
        seed = abs(hash(seed_text)) % (2**32)
        rng = random.Random(seed)
        hits = 0
        # Knuth Poisson sampler; sufficient for the modest football-goal means here.
        def draw(lam):
            L = math.exp(-lam)
            k, prod = 0, 1.0
            while prod > L and k < 30:
                k += 1
                prod *= rng.random()
            return k - 1
        for _ in range(sims):
            if draw(lh) == h and draw(la) == a:
                hits += 1
        return hits / sims
    except Exception:
        return poisson(h, lh) * poisson(a, la)




def _historical_calibration_factor(history, score, default=1.0):
    """
    Conservative empirical calibration. It compares how often a score cell
    occurred versus its model-like mass when enough resolved rows exist.
    Never creates a factor outside [0.85, 1.15].
    """
    try:
        if history is None or history.empty or "hg" not in history.columns or "ag" not in history.columns:
            return default
        h, a = map(int, score.split(":"))
        actual = ((pd.to_numeric(history["hg"], errors="coerce") == h) &
                  (pd.to_numeric(history["ag"], errors="coerce") == a)).mean()
        n = len(history)
        if n < 50:
            return default
        # Shrink aggressively toward 1.0; this is calibration, not overfitting.
        return max(0.85, min(1.15, 1.0 + EXACT_V17_CALIBRATION_WEIGHT * (actual / max(0.01, 0.08) - 1.0)))
    except Exception:
        return default



def _score_robustness(pred, h, a, context=None):
    """Stress-test a score under small model perturbations."""
    try:
        lh, la = float(pred["lh"]), float(pred["la"])
        vals = []
        for fh, fa in ((0.92,0.92),(0.96,1.04),(1.00,1.00),(1.04,0.96),(1.08,1.08)):
            p = poisson(h, max(0.05, lh*fh)) * poisson(a, max(0.05, la*fa))
            vals.append(p)
        if not vals:
            return 0.0
        mean = sum(vals)/len(vals)
        var = sum((x-mean)**2 for x in vals)/len(vals)
        cv = math.sqrt(var)/max(mean, 1e-12)
        return max(0.70, min(1.10, 1.0 - 0.45*cv))
    except Exception:
        return 1.0


def exact_score_intelligence_rank(pred, context=None):
    """
    v26 Exact Score engine: BASELINE -> AI RANKING -> AI LIFT, modeled on the observed score table format.

    BASELINE:
        Pure Poisson probability for the exact score, normalized across the
        full score matrix. This is the transparent mathematical starting point.

    AI RANKING:
        Existing blended Poisson/empirical model + Dixon-Coles + context +
        historical calibration + model agreement/stability.

    AI LIFT:
        Relative change of the AI ranking versus the pure-Poisson baseline.
        A score does not become a pick merely because its lift is high; lift is
        a secondary signal. The primary ranking remains the model's absolute
        ensemble support.

    No bookmaker odds are read or used here.
    """
    rows = []
    base = pred.get("score_components", [])
    if not base:
        for item in pred.get("top_scores", []):
            score = item.get("score", "")
            p = float(item.get("prob", 0.0))
            rows.append({
                **item,
                "intelligence": max(p, 1e-12),
                "rank_probability": max(p, 1e-12),
                "baseline_probability": max(p, 1e-12),
                "ai_lift": 1.0,
                "stability": 0.0,
                "context_multiplier": 1.0,
            })
        total = sum(x["rank_probability"] for x in rows) or 1.0
        for x in rows:
            x["rank_probability"] /= total
        return sorted(rows, key=lambda x: x["rank_probability"], reverse=True)

    agreement = float(pred.get("score_agreement", 0.0))
    margin = max(0.0, float(pred.get("score_margin", 0.0)))
    history_quality = min(
        1.0,
        (float(pred.get("venue_history_home", 0)) +
         float(pred.get("venue_history_away", 0))) /
        max(1.0, 2.0 * EXACT_SCORE_HISTORY_MIN),
    )
    pattern_quality = float(pred.get("pattern_quality", 0.0))
    home, away = pred.get("home", ""), pred.get("away", "")
    # These values are produced by predict(); do not rely on local loop variables.
    blended_dist = pred.get("blended_dist") or []
    volatility_signal = float(pred.get("volatility_signal", 0.0))

    # Full-matrix pure-Poisson baseline. This is deliberately independent of
    # empirical/context corrections and therefore gives us a clean comparator.
    poisson_total = sum(max(0.0, float(x.get("poisson", 0.0))) for x in base) or 1.0

    raw_rows = []
    for item in base:
        h, a_score = int(item["h"]), int(item["a"])
        score = f"{h}:{a_score}"
        blend = max(1e-9, float(item["blend"]))
        poisson_p = max(1e-9, float(item["poisson"]))
        empirical_p = max(1e-9, float(item["empirical"]))
        baseline_p = poisson_p / poisson_total

        dc = dixon_coles_tau(
            h, a_score, float(pred["lh"]), float(pred["la"]),
            EXACT_WATCH_DIXON_COLES_RHO
        )
        dc_p = max(1e-9, poisson_p * dc)
        ctx = exact_score_context_multiplier(home, away, h, a_score, context)
        calibration = _exact_score_calibration_factor(home, away, score)

        # Geometric ensemble: several independent views must support the score.
        geo = math.exp(
            0.34 * math.log(blend) +
            0.20 * math.log(poisson_p) +
            0.18 * math.log(empirical_p) +
            0.14 * math.log(dc_p)
        )

        # v26 Monte-Carlo cross-check. It does not replace the analytical model.
        mc = _score_mc_probability(
            float(pred["lh"]), float(pred["la"]), h, a_score,
            EXACT_V15_MONTE_CARLO_SIMS,
            seed_text=f"{home}|{away}|{h}:{a_score}"
        )
        mc = max(1e-9, mc)

        # Optional xG evidence: only active when the source really contains xG.
        xg_factor = 1.0
        xg = pred.get("xg_snapshot")
        if xg:
            expected_h = _bayesian_shrink(float(pred["lh"]), float(xg["home_xg"]), EXACT_V15_BAYES_SHRINK)
            expected_a = _bayesian_shrink(float(pred["la"]), float(xg["away_xg"]), EXACT_V15_BAYES_SHRINK)
            # Compare the candidate's implied goal area with the xG-informed area.
            # Small, capped adjustment prevents xG from dominating.
            d = abs(h - expected_h) + abs(a_score - expected_a)
            xg_factor = max(0.78, min(1.22, math.exp(-0.10 * d)))
        else:
            xg_factor = 1.0

        stability = (
            0.27 * min(geo / 0.12, 1.0) +
            0.20 * agreement +
            0.13 * min(margin / 0.04, 1.0) +
            0.12 * history_quality +
            0.10 * pattern_quality +
            0.18 * min(mc / max(poisson_p, 1e-9), 1.20) / 1.20
        )

        historical_cal = _historical_calibration_factor(
            context.get("history_df") if isinstance(context, dict) else None,
            f"{h}:{a_score}",
            1.0
        )
        lineup_factor = _lineup_signal(context)
        style_factor = _style_signal(context)
        late_factor = _late_signal(context)

        robustness = _score_robustness(pred, h, a_score, context)
        tail_adjustment = _tail_mass_adjustment(h, a_score, geo, blended_dist)

        # High-score scenarios receive a modest evidence-based boost only when
        # the recent goal environment + model distribution support them.
        long_tail_factor = 1.0
        if (h + a_score) >= EXACT_LONG_TAIL_MIN_TOTAL and volatility_signal > 0.35:
            long_tail_factor = 1.0 + (EXACT_LONG_TAIL_MAX_BOOST - 1.0) * volatility_signal

        strength_factor = 1.0
        strength = pred.get("strength_snapshot")
        if strength:
            # Relative strength is a bounded correction, not a replacement for Poisson.
            gap = abs(float(strength["home_attack"]) - float(strength["away_attack"]))
            strength_factor = max(0.94, min(1.06, 1.0 + 0.015 * min(gap, 4.0)))

        intelligence = (
            geo *
            (0.74 + 0.26 * stability) *
            ctx *
            (1.0 + EXACT_SCORE_CALIBRATION_WEIGHT * (calibration - 1.0)) *
            (1.0 + EXACT_V15_XG_WEIGHT * (xg_factor - 1.0)) *
            (1.0 + EXACT_V15_RECENCY_WEIGHT * min(stability, 1.0)) *
            (1.0 + EXACT_V17_LINEUP_WEIGHT * (lineup_factor - 1.0)) *
            (1.0 + EXACT_V17_STYLE_WEIGHT * (style_factor - 1.0)) *
            (1.0 + EXACT_V17_STRENGTH_WEIGHT * (strength_factor - 1.0)) *
            (1.0 + EXACT_V17_LATE_SIGNAL_WEIGHT * (late_factor - 1.0)) * historical_cal *
            long_tail_factor
        )

        raw_rows.append({
            "score": score,
            "prob": blend,
            "poisson_prob": poisson_p,
            "empirical_prob": empirical_p,
            "dixon_coles_prob": dc_p,
            "ensemble_probability": geo,
            "monte_carlo_probability": mc,
            "xg_factor": xg_factor,
            "long_tail_factor": long_tail_factor,
            "volatility_signal": volatility_signal,
            "stability": stability,
            "context_multiplier": ctx,
            "calibration_factor": calibration,
            "baseline_probability": baseline_p,
            "intelligence": max(1e-12, intelligence),
        })

    total = sum(x["intelligence"] for x in raw_rows) or 1.0
    for x in raw_rows:
        x["rank_probability"] = x["intelligence"] / total
        # AI lift is intentionally capped. A small baseline can otherwise make
        # a mediocre score look artificially spectacular.
        raw_lift = x["rank_probability"] / max(x["baseline_probability"], 1e-9)
        x["ai_lift"] = max(0.40, min(EXACT_V13_LIFT_CAP, raw_lift))

    raw_rows.sort(
        key=lambda x: (
            x["rank_probability"],
            x["ai_lift"],
            x["ensemble_probability"],
            x["stability"],
        ),
        reverse=True,
    )

    # v26: do not let the first three slots become permanently dominated by
    # 0:0/1:0/1:1/2:1. Keep the mathematically strongest score first, then allow
    # a genuinely supported high-scoring scenario into TOP 3. This is a
    # diversification rule, not a forced long-shot pick.
    if raw_rows:
        top = raw_rows[0]
        tail_candidates = [
            x for x in raw_rows[1:]
            if (int(x["score"].split(":")[0]) + int(x["score"].split(":")[1]) >= EXACT_LONG_TAIL_MIN_TOTAL)
            and x["rank_probability"] >= top["rank_probability"] * EXACT_LONG_TAIL_MIN_RELATIVE
            and x.get("volatility_signal", 0.0) >= 0.35
        ]
        if tail_candidates:
            tail = max(tail_candidates, key=lambda x: x["rank_probability"] * (1.0 + 0.20 * x.get("volatility_signal", 0.0)))
            remaining = [x for x in raw_rows if x is not tail and x is not top]
            raw_rows = [top, tail] + remaining
            raw_rows.sort(key=lambda x: (x["rank_probability"], x["ai_lift"]), reverse=True)
            # Reinsert the tail as the second scenario only if it is still
            # materially supported; otherwise preserve pure ranking.
            if tail in raw_rows and raw_rows[1] is not tail:
                raw_rows.remove(tail)
                raw_rows.insert(1, tail)

    return raw_rows

# Small, bounded weather adjustment. Weather is fetched at runtime from
# Open-Meteo (no API key); if the forecast is unavailable, the model stays neutral.
_WEATHER_CACHE = {}
_WEATHER_CITIES = {
    "frosinone": (41.640, 13.342, "Europe/Rome"),
    "lazio": (41.902, 12.496, "Europe/Rome"),
    "lecce": (40.351, 18.175, "Europe/Rome"),
    "internazionale": (40.351, 18.175, "Europe/Rome"),  # Lecce venue for away fixture
}

# Verified 18 Dec 2026 hourly forecast fallback. Open-Meteo is tried first;
# these values are used only if the live hourly endpoint is unavailable.
# Source: ilMeteo.it hourly forecasts, closest available hour to kickoff.
STATIC_WEATHER_FALLBACK = {
    "frosinone": {
        "date": "2026-12-18", "forecast_hour": "18:00", "temperature_c": 10.7,
        "precipitation_mm_h": 0.3, "precipitation_probability_pct": 50,
        "wind_kmh": 8.0, "wind_gust_kmh": 19.0,
        "condition": "przelotny deszcz i przejaśnienia",
        "source": "ilMeteo.it (prognoza godzinowa; awaryjny fallback)",
    },
    "lecce": {
        "date": "2026-12-18", "forecast_hour": "21:00", "temperature_c": 12.7,
        "precipitation_mm_h": 0.0, "precipitation_probability_pct": 0,
        "wind_kmh": 17.0, "wind_gust_kmh": 30.0,
        "condition": "małe zachmurzenie, bez opadów",
        "source": "ilMeteo.it (prognoza godzinowa; awaryjny fallback)",
    },
}

def _weather_fallback(home_key, date_key):
    base_key = "lecce" if home_key == "internazionale" else home_key
    item = STATIC_WEATHER_FALLBACK.get(base_key)
    if not item or item.get("date") != date_key:
        return None
    # The forecast does not cross the model's severe-weather thresholds.
    return 1.0, {**item, "available": True, "goal_multiplier": 1.0}

def _weather_goal_multiplier(home, match_date=None):
    try:
        home_key = norm_team(home)
        coords = _WEATHER_CITIES.get(home_key)
        if not coords:
            return 1.0, {"available": False, "reason": "venue coordinates unavailable"}
        lat, lon, timezone = coords
        dt = pd.to_datetime(match_date, utc=True, errors="coerce") if match_date is not None else pd.Timestamp.now(tz="UTC")
        if pd.isna(dt):
            dt = pd.Timestamp.now(tz="UTC")
        local_dt = dt.tz_convert(timezone)
        date_key = local_dt.strftime("%Y-%m-%d")
        cache_key = (home_key, date_key)
        if cache_key in _WEATHER_CACHE:
            return _WEATHER_CACHE[cache_key]
        url = "https://api.open-meteo.com/v1/forecast"
        response = requests.get(url, params={
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m,precipitation,precipitation_probability,wind_speed_10m",
            "timezone": timezone, "start_date": date_key, "end_date": date_key,
        }, timeout=2.5)
        response.raise_for_status()
        payload = response.json().get("hourly", {})
        times = payload.get("time", [])
        if not times:
            result = _weather_fallback(home_key, date_key) or (1.0, {"available": False, "reason": "forecast has no hourly rows"})
            _WEATHER_CACHE[cache_key] = result
            return result
        target_hour = local_dt.strftime("%Y-%m-%dT%H:00")
        idx = min(range(len(times)), key=lambda i: abs(
            (pd.to_datetime(times[i]) - pd.to_datetime(target_hour)).total_seconds()
        ))
        temp = float(payload.get("temperature_2m", [20])[idx])
        rain = float(payload.get("precipitation", [0])[idx])
        wind = float(payload.get("wind_speed_10m", [0])[idx])
        precipitation_probability = payload.get("precipitation_probability", [])
        rain_probability = float(precipitation_probability[idx]) if len(precipitation_probability) > idx else None
        # Only strong weather has a tiny effect; weather cannot dictate a score.
        reduction = 0.0
        if rain >= 4.0:
            reduction += 0.025
        if wind >= 45.0:
            reduction += 0.025
        if temp <= -5 or temp >= 33:
            reduction += 0.015
        multiplier = max(0.92, min(1.02, 1.0 - reduction))
        result = (multiplier, {
            "available": True, "temperature_c": temp,
            "precipitation_mm_h": rain, "precipitation_probability_pct": rain_probability,
            "wind_kmh": wind, "goal_multiplier": multiplier,
            "forecast_hour": target_hour[-5:], "condition": "prognoza godzinowa",
            "source": "Open-Meteo",
        })
        _WEATHER_CACHE[cache_key] = result
        return result
    except Exception as exc:
        fallback = _weather_fallback(home_key if "home_key" in locals() else norm_team(home), date_key if "date_key" in locals() else "")
        return fallback or (1.0, {"available": False, "reason": str(exc)[:120]})


def predict(df, home, away, league=None, match_date=None):
    """
    Strict exact-score model.

    Inputs:
      - recent recency-weighted goals
      - home/away-specific performance
      - Elo strength
      - recent form
      - H2H
      - league scoring environment
      - empirical venue-specific goal distributions
      - Poisson score distribution

    The exact-score signal is announced only when the models agree enough
    and the exact-score probability clears a conservative threshold.
    """
    # Normalized keys are also used by the transparent venue-history diagnostics.
    # Keep them local to predict() so diagnostics can never reference undefined
    # variables and turn both fixture analyses into errors.
    home_key = norm_team(home)
    away_key = norm_team(away)

    hs = team_strength(df, home, before=match_date)
    aws = team_strength(df, away, before=match_date)
    elo = elo_ratings(df, before=match_date)

    eh = elo.get(norm_team(home), 1500.0)
    ea = elo.get(norm_team(away), 1500.0)

    if league:
        lg_h, lg_a = league_goal_average(df, league, before=match_date)
    else:
        lg_h, lg_a = 1.35, 1.10

    # Base attacking/defensive blend.
    home_attack = 0.55 * hs["home_gf"] + 0.45 * hs["gf"]
    home_defence = 0.55 * hs["home_ga"] + 0.45 * hs["ga"]
    away_attack = 0.55 * aws["away_gf"] + 0.45 * aws["gf"]
    away_defence = 0.55 * aws["away_ga"] + 0.45 * aws["ga"]

    lh = 0.62 * home_attack + 0.38 * away_defence
    la = 0.62 * away_attack + 0.38 * home_defence

    # League environment stabilizes sparse team samples.
    lh = 0.78 * lh + 0.22 * lg_h
    la = 0.78 * la + 0.22 * lg_a

    # Elo + form: the home offset is intentionally modest (+20 Elo).
    # Venue-specific home/away records remain the main location signal; host status is only a light plus.
    elo_diff = (eh + 20 - ea) / 400
    form_diff = hs["form"] - aws["form"]
    lh *= math.exp(0.16 * elo_diff + 0.10 * form_diff)
    la *= math.exp(-0.12 * elo_diff - 0.075 * form_diff)

    # H2H: intentionally small.
    h2h_h, h2h_a = h2h_adjustment(df, home, away, before=match_date)
    lh *= h2h_h
    la *= h2h_a
 
    weather_multiplier, weather_info = _weather_goal_multiplier(home, match_date)
    lh *= weather_multiplier
    la *= weather_multiplier

    # Historical-repeat features: a small regularizer, never a dominant factor.
    patterns = historical_patterns(df, home, away, before=match_date)
    repeat_h = (patterns["home_pattern_share"] - 0.20) * 0.06
    repeat_a = (patterns["away_pattern_share"] - 0.20) * 0.06
    lh *= math.exp(repeat_h)
    la *= math.exp(repeat_a)

    # Referee style is included only as a tiny, bounded tempo/penalty context.
    # It cannot dominate team form or create a synthetic goal expectation.
    referee_context = _referee_context(home, away)
    referee_effect = 0.0
    if referee_context.get("fouls_per_match") is not None:
        foul_rate = float(referee_context.get("fouls_per_match", 22.0))
        penalty_rate = float(referee_context.get("penalties_per_match", 0.18))
        referee_effect = ((22.0 - foul_rate) / 10.0) * 0.006 + (penalty_rate - 0.18) * 0.025
        referee_effect = max(-0.02, min(0.02, referee_effect))
        lh *= (1.0 + referee_effect)
        la *= (1.0 + referee_effect)
    referee_context["model_goal_multiplier"] = 1.0 + referee_effect
    referee_context["model_effect_pct"] = referee_effect * 100.0

    lh = max(0.20, min(4.20, lh))
    la = max(0.15, min(3.80, la))

    # Use the requested deep venue samples. The empirical scorer weights recent
    # matches more strongly, so older records contribute less without being
    # discarded from the model history.
    home_emp, home_n = _empirical_goal_distribution(
        df, home, "home", before=match_date, n=INTERNATIONAL_HOME_TARGET
    )
    away_emp, away_n = _empirical_goal_distribution(
        df, away, "away", before=match_date, n=INTERNATIONAL_AWAY_TARGET
    )

    # High-score / long-tail evidence is taken from each side's recent matches.
    # This signal now makes a bounded adjustment to expected total goals before
    # the final matrix is built. It can lift or dampen goals; it never forces a
    # 4:3/5:2 pick without evidence.
    recent_all = pd.concat([
        recent_team_matches(df, home, n=15, before=match_date),
        recent_team_matches(df, away, n=15, before=match_date),
    ], ignore_index=True).drop_duplicates(subset=["date", "home_key", "away_key"])
    recent_totals = []
    if not recent_all.empty:
        for _, rr in recent_all.iterrows():
            try:
                recent_totals.append(float(rr.hg) + float(rr.ag))
            except Exception:
                pass
    avg_total = _safe_mean(recent_totals, default=float(lh + la))
    high_total_share = (
        sum(1 for x in recent_totals if x >= 4) / max(1, len(recent_totals))
    )
    five_plus_share = (
        sum(1 for x in recent_totals if x >= 5) / max(1, len(recent_totals))
    )
    base_total = max(0.35, float(lh + la))
    evidence_weight = min(1.0, len(recent_totals) / 20.0)
    # Separate 4+ and 5+ goal frequencies so a recent wave of high-scoring
    # matches can influence expected goals, but never dictate a score by itself.
    recent_goal_trend = (
        0.05 * (avg_total - base_total) +
        0.10 * (high_total_share - 0.28) +
        0.08 * (five_plus_share - 0.18)
    ) * evidence_weight
    goal_trend_multiplier = max(0.88, min(1.20, 1.0 + recent_goal_trend))
    lh = max(0.20, min(4.20, lh * goal_trend_multiplier))
    la = max(0.15, min(3.80, la * goal_trend_multiplier))

    blended_dist, poisson_dist = _exact_score_matrix(
        lh, la, home_emp, away_emp, max_goals=EXACT_SCORE_MAX_GOALS
    )
    model_high_mass = sum(float(p) for p, h, a in blended_dist
                          if h + a >= EXACT_LONG_TAIL_MIN_TOTAL)
    # Recent results, the observed 4+ goal share, and the model's own 4+ mass
    # all need to support a high-goal label. This signal is also passed to the
    # exact-score intelligence ranker to elevate supported long-tail scores.
    volatility_signal = max(0.0, min(1.0,
        0.40 * min(avg_total / 4.5, 1.0) +
        0.35 * min(high_total_share / 0.45, 1.0) +
        0.25 * min(model_high_mass / 0.50, 1.0)
    ))

    score_components = []
    for p, h, a in blended_dist:
        pp = poisson(h, lh) * poisson(a, la)
        ep = home_emp[h] * away_emp[a]
        score_components.append({
            "h": h, "a": a, "blend": float(p),
            "poisson": float(pp), "empirical": float(ep),
        })

    # Independent empirical score model for agreement checking.
    empirical_model = {"home": home_emp, "away": away_emp}
    agreement = _score_agreement(
        blended_dist, poisson_dist, empirical_model
    )

    raw_p, best_h, best_a = blended_dist[0]
    second_p = blended_dist[1][0] if len(blended_dist) > 1 else 0.0
    margin = max(0.0, raw_p - second_p)

    # Exact-score confidence is not a claim of true hit probability.
    history_quality = min(
        1.0,
        (home_n + away_n) / max(1, 2 * EXACT_SCORE_HISTORY_MIN),
    )
    pattern_quality = min(
        1.0,
        0.35 * patterns["home_pattern_share"]
        + 0.35 * patterns["away_pattern_share"]
        + 0.30 * min(patterns["h2h_repeated_score"] / 3.0, 1.0)
    )
    confidence = (
        0.50 * min(raw_p / 0.18, 1.0)
        + 0.22 * agreement
        + 0.10 * min(margin / 0.04, 1.0)
        + 0.10 * history_quality
        + 0.08 * pattern_quality
    )
    confidence = max(0.0, min(1.0, confidence))

    top_scores = []
    for p, h, a in blended_dist[:10]:
        scenario = "standard"
        if h + a >= EXACT_LONG_TAIL_MIN_TOTAL:
            scenario = "high-goal scenario"
        top_scores.append({
            "score": f"{h}:{a}",
            "prob": float(p),
            "scenario": scenario,
        })

    # Optional xG snapshot. We do not fabricate it when the source lacks xG.
    xg_snapshot = _optional_xg_snapshot(df, home, away, before=match_date)
    strength_snapshot = _team_strength_snapshot(df, home, away)

    # 1X2 is kept internally for diagnostics/backtesting only.
    p_home = sum(p for p, h, a in blended_dist if h > a)
    p_draw = sum(p for p, h, a in blended_dist if h == a)
    p_away = sum(p for p, h, a in blended_dist if h < a)

    high_goal_threshold = 0.52
    high_goal_signal = (
        "WYSOKA BRAMKOWOŚĆ" if volatility_signal >= high_goal_threshold else
        "PODWYŻSZONE RYZYKO WYSOKIEGO WYNIKU" if volatility_signal >= 0.38 else
        "BRAK SILNEGO SYGNAŁU WYSOKIEJ BRAMKOWOŚCI"
    )
    model_4plus = sum(float(p) for p, h, a in blended_dist if h + a >= 4)
    model_5plus = sum(float(p) for p, h, a in blended_dist if h + a >= 5)

    return {
        "home": home,
        "away": away,
        "score": f"{best_h}:{best_a}",
        "prob": float(raw_p),
        "raw_prob": float(raw_p),
        "score_confidence": float(confidence),
        "score_agreement": float(agreement),
        "score_margin": float(margin),
        "lh": lh,
        "la": la,
        "weather": weather_info,
        "referee": referee_context,
        "venue_splits": {
            home: {
                "home": _team_venue_stats(df, home, "home", n=20, before=match_date),
                "away": _team_venue_stats(df, home, "away", n=20, before=match_date),
            },
            away: {
                "home": _team_venue_stats(df, away, "home", n=20, before=match_date),
                "away": _team_venue_stats(df, away, "away", n=20, before=match_date),
            },
        },
        "elo_home": eh,
        "elo_away": ea,
        "elo_diff": eh - ea,
        "form_home": hs["form"],
        "form_away": aws["form"],
        "matches_home": hs["matches"],
        "matches_away": aws["matches"],
        "venue_history_home": home_n,
        "venue_history_away": away_n,
        "league_goal_home": lg_h,
        "league_goal_away": lg_a,
        "pattern_quality": float(pattern_quality),
        "historical_patterns": patterns,
        "p1x2": {
            "home": p_home,
            "draw": p_draw,
            "away": p_away,
        },
        "recommended_result": (
            "1" if p_home >= p_draw and p_home >= p_away
            else "X" if p_draw >= p_home and p_draw >= p_away
            else "2"
        ),
        "top_scores": top_scores,
        "score_components": score_components,
        "blended_dist": blended_dist,
        "volatility_signal": float(volatility_signal),
        "high_goal_signal": high_goal_signal,
        "recent_avg_total_goals": float(avg_total),
        "recent_high_goal_share": float(high_total_share),
        "model_4plus_probability": float(model_4plus),
        "model_5plus_probability": float(model_5plus),
        "xg_snapshot": xg_snapshot, "strength_snapshot": strength_snapshot,
        "data_quality": {
            "history_rows": int(len(df)),
            "home_recent_matches": int(hs.get("matches", 0)),
            "away_recent_matches": int(aws.get("matches", 0)),
            "home_venue_matches": int(home_n),
            "away_venue_matches": int(away_n),
            "h2h_matches": int(patterns.get("h2h_sample", 0)),
            "targeted_live_history": int((df.get("source", pd.Series(dtype=str)).astype(str).str.contains("thesportsdb|api-football|flashscore", regex=True, case=False, na=False)).sum()) if hasattr(df, "get") else 0,
        },
        "history_diagnostics": {
            "home_team": home,
            "away_team": away,
            "home_h": int((df["home_key"] == home_key).sum()),
            "home_a": int((df["away_key"] == home_key).sum()),
            "away_h": int((df["home_key"] == away_key).sum()),
            "away_a": int((df["away_key"] == away_key).sum()),
        },
    }


# ============================================================
# BETTING MARKETS / MATCH OPTIONS
# ============================================================

def poisson_cdf(k, lam):
    if k < 0:
        return 0.0
    return sum(poisson(i, lam) for i in range(k + 1))


def over_probability(lam, line):
    """Probability of Over line for standard .5 goal totals."""
    if line % 1 != 0.5:
        return None
    return 1.0 - poisson_cdf(int(line), lam)


def under_probability(lam, line):
    if line % 1 != 0.5:
        return None
    return poisson_cdf(int(line), lam)


def result_probability_from_lambdas(lh, la):
    dist = score_matrix(lh, la, 8)
    home = sum(p for p, h, a in dist if h > a)
    draw = sum(p for p, h, a in dist if h == a)
    away = sum(p for p, h, a in dist if h < a)
    return {"1": home, "X": draw, "2": away}


def market_options_from_prediction(pred):
    """
    Builds bettable options from the same Poisson goal model.
    These are MODEL probabilities, not bookmaker odds.
    """
    lh = float(pred["lh"])
    la = float(pred["la"])
    total = lh + la

    # Approximate first/second-half scoring intensity. The model deliberately
    # keeps this conservative because the historical CSV has no minute-level
    # goal timing for every source.
    first_h = total * 0.44
    second_h = total * 0.56

    totals = []
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        over = over_probability(total, line)
        under = under_probability(total, line)
        totals.append({
            "line": line,
            "over": over,
            "under": under,
            "best": f"Over {line}" if over >= under else f"Under {line}",
            "best_prob": max(over, under),
        })

    first_half_totals = []
    second_half_totals = []
    for line in (0.5, 1.5, 2.5):
        fo = over_probability(first_h, line)
        fu = under_probability(first_h, line)
        so = over_probability(second_h, line)
        su = under_probability(second_h, line)
        first_half_totals.append({
            "line": line, "over": fo, "under": fu,
            "best": f"Over {line}" if fo >= fu else f"Under {line}",
            "best_prob": max(fo, fu),
        })
        second_half_totals.append({
            "line": line, "over": so, "under": su,
            "best": f"Over {line}" if so >= su else f"Under {line}",
            "best_prob": max(so, su),
        })

    # Handicap is represented as a simple goal-line market. For the common
    # -1.5/+1.5 lines, calculate the probability that the selected team wins
    # after applying the handicap.
    handicaps = []
    for line in (-1.5, -0.5, 0.5, 1.5):
        dist = score_matrix(lh, la, 8)
        home_cover = sum(p for p, h, a in dist if (h + line) > a)
        away_cover = sum(p for p, h, a in dist if (a - line) > h)
        handicaps.append({
            "line": line,
            "home": home_cover,
            "away": away_cover,
            "best": (
                f"{pred['home']} {line:+.1f}"
                if home_cover >= away_cover
                else f"{pred['away']} {-line:+.1f}"
            ),
            "best_prob": max(home_cover, away_cover),
        })

    # BTTS is useful as an additional market and follows directly from
    # independent Poisson scoring.
    btts_yes = (1 - math.exp(-lh)) * (1 - math.exp(-la))

    # Team-goal markets.
    home_over_0_5 = 1 - math.exp(-lh)
    away_over_0_5 = 1 - math.exp(-la)
    home_over_1_5 = 1 - poisson_cdf(1, lh)
    away_over_1_5 = 1 - poisson_cdf(1, la)

    return {
        "totals": totals,
        "first_half_totals": first_half_totals,
        "second_half_totals": second_half_totals,
        "handicap": handicaps,
        "btts": {"yes": btts_yes, "no": 1 - btts_yes},
        "team_goals": {
            "home_over_0_5": home_over_0_5,
            "home_over_1_5": home_over_1_5,
            "away_over_0_5": away_over_0_5,
            "away_over_1_5": away_over_1_5,
        },
        "expected_goals": {
            "home": lh,
            "away": la,
            "total": total,
            "first_half": first_h,
            "second_half": second_h,
        },
    }


_API_TEAM_ID_CACHE = {}

def api_team_search(team_name):
    key = norm_team(team_name)
    if key in _API_TEAM_ID_CACHE:
        return _API_TEAM_ID_CACHE[key]
    if not API_KEY or not api_budget_available():
        return None
    try:
        data = api("/teams", {"search": team_name})
        if not data:
            return None
        exact = [
            x for x in data
            if norm_team(x.get("team", {}).get("name", "")) == key
        ]
        item = exact[0] if exact else data[0]
        team_id = item.get("team", {}).get("id")
        if team_id:
            _API_TEAM_ID_CACHE[key] = int(team_id)
        return team_id
    except Exception as exc:
        log.warning("Nie udało się znaleźć zespołu %s: %s", team_name, exc)
        return None


def api_fixture_for_match(match):
    """Find API-Football fixture ID and team IDs for a selected match."""
    if not API_KEY or not api_budget_available():
        return None

    league_name = str(match.get("league", ""))
    league_id = next(
        (lid for lid, name in API_LEAGUES.items()
         if norm_team(name) == norm_team(league_name)),
        None,
    )
    if league_id is None:
        return None

    dt = pd.to_datetime(match.get("date"), utc=True, errors="coerce")
    if pd.isna(dt):
        return None

    try:
        data = api(
            "/fixtures",
            {
                "league": league_id,
                "season": CURRENT_SEASON,
                "date": dt.strftime("%Y-%m-%d"),
                "timezone": TZ,
            },
        )
        for f in data:
            teams = f.get("teams", {})
            home = teams.get("home", {}).get("name", "")
            away = teams.get("away", {}).get("name", "")
            if (
                norm_team(home) == norm_team(match["home"])
                and norm_team(away) == norm_team(match["away"])
            ):
                return {
                    "fixture_id": f.get("fixture", {}).get("id"),
                    "home_id": teams.get("home", {}).get("id"),
                    "away_id": teams.get("away", {}).get("id"),
                }
    except Exception as exc:
        log.warning("Nie znaleziono fixture API dla %s - %s: %s",
                    match["home"], match["away"], exc)
    return None


def api_player_scorers(team_id):
    """
    Return the best available goal scorers for a team.
    Requires API-Football player coverage. If unavailable, return [].
    """
    if not team_id or not API_KEY or not api_budget_available():
        return []
    try:
        data = api(
            "/players",
            {"team": int(team_id), "season": CURRENT_SEASON, "page": 1},
        )
        rows = []
        for item in data:
            player = item.get("player", {})
            stats = item.get("statistics") or []
            if not stats:
                continue
            goals = (stats[0].get("goals") or {}).get("total")
            apps = (stats[0].get("games") or {}).get("appearences")
            if goals is None:
                continue
            rows.append({
                "name": player.get("name", "Nieznany"),
                "goals": int(goals or 0),
                "appearances": int(apps or 0),
            })
        rows.sort(key=lambda x: (x["goals"], x["appearances"]), reverse=True)
        return rows[:3]
    except Exception as exc:
        log.warning("Nie udało się pobrać strzelców team=%s: %s", team_id, exc)
        return []


def enrich_scorers(chosen):
    """
    Adds scorer candidates only when API-Football can identify the fixture.
    We never invent a player name from team-level statistics.
    """
    for match in chosen:
        match["scorers"] = {
            "home": [],
            "away": [],
            "note": "Brak danych o składach/strzelcach z API-Football."
        }
        fixture = api_fixture_for_match(match)
        if not fixture:
            continue

        home = api_player_scorers(fixture.get("home_id"))
        away = api_player_scorers(fixture.get("away_id"))

        if home or away:
            match["scorers"] = {
                "home": home,
                "away": away,
                "note": "Kandydaci wg dostępnych danych sezonowych API-Football."
            }


def enrich_bookmaker_odds(chosen):
    """
    Optional bookmaker odds. The model remains usable when odds are absent.
    We store raw market labels instead of assuming fixed bookmaker bet IDs.
    """
    for match in chosen:
        match["bookmaker_odds"] = []
        fixture = api_fixture_for_match(match)
        if not fixture or not fixture.get("fixture_id") or not API_KEY:
            continue
        if not api_budget_available():
            break
        try:
            data = api(
                "/odds",
                {"fixture": fixture["fixture_id"], "page": 1},
            )
            compact = []
            for bookmaker in data:
                bname = bookmaker.get("bookmaker", {}).get("name", "")
                for bet in bookmaker.get("bets", []):
                    values = bet.get("values", [])
                    if values:
                        compact.append({
                            "bookmaker": bname,
                            "market": bet.get("name", ""),
                            "values": values[:12],
                        })
            match["bookmaker_odds"] = compact[:80]
        except Exception as exc:
            log.warning("Nie udało się pobrać kursów: %s", exc)


def _decimal_odd(value):
    try:
        x = float(value)
        return x if x > 1.0 else None
    except Exception:
        return None


def _norm_label(value):
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def best_value_bets(match):
    """
    Compare model probabilities with bookmaker decimal odds when available.
    Edge = model probability * decimal odds - 1.
    Only positive-edge candidates are returned.
    """
    markets = match.get("markets", {})
    odds_rows = match.get("bookmaker_odds", [])
    candidates = []

    p1x2 = match.get("p1x2", {})
    result_map = {
        "home": float(p1x2.get("home", 0)),
        "draw": float(p1x2.get("draw", 0)),
        "away": float(p1x2.get("away", 0)),
    }

    for row in odds_rows:
        market = _norm_label(row.get("market"))
        bookmaker = row.get("bookmaker", "")
        for val in row.get("values", []):
            label = _norm_label(val.get("value"))
            odd = _decimal_odd(val.get("odd"))
            if odd is None:
                continue

            prob = None
            display = None

            # Match winner / 1X2.
            if "match winner" in market or market in ("1x2", "winner"):
                key = {
                    "home": "home", "draw": "draw", "away": "away",
                    "1": "home", "x": "draw", "2": "away",
                }.get(label)
                if key:
                    prob = result_map[key]
                    display = f"1X2 {label.upper()}"

            # Full-time totals.
            m = re.search(r"(over|under)\s*(0\.5|1\.5|2\.5|3\.5|4\.5)", label)
            if prob is None and ("over/under" in market or "total" in market) and m:
                side, line_s = m.group(1), m.group(2)
                line = float(line_s)
                for t in markets.get("totals", []):
                    if t["line"] == line:
                        prob = t[side]
                        display = f"{side.title()} {line:g} gole"
                        break

            # First-half totals.
            if prob is None and ("1st half" in market or "first half" in market or "half" in market) and m:
                side, line_s = m.group(1), m.group(2)
                line = float(line_s)
                for t in markets.get("first_half_totals", []):
                    if t["line"] == line:
                        prob = t[side]
                        display = f"1. połowa {side.title()} {line:g}"
                        break

            # BTTS.
            if prob is None and ("both teams" in market or "btts" in market):
                if label in ("yes", "no"):
                    prob = markets.get("btts", {}).get(label)
                    display = f"BTTS {label.upper()}"

            if prob is not None and prob > 0:
                edge = prob * odd - 1
                if edge > 0.02:
                    candidates.append({
                        "market": display,
                        "bookmaker": bookmaker,
                        "odd": odd,
                        "model_prob": prob,
                        "edge": edge,
                    })

    candidates.sort(key=lambda x: x["edge"], reverse=True)
    return candidates[:5]


def add_market_analysis(chosen):
    """Add model markets and optional player/market data."""
    for match in chosen:
        match["markets"] = market_options_from_prediction(match)
    # Optional API enrichment must NEVER break the core prediction.
    try:
        enrich_scorers(chosen)
    except Exception as exc:
        log.warning("Scorer enrichment skipped: %s", exc)

    try:
        enrich_bookmaker_odds(chosen)
    except Exception as exc:
        log.warning("Odds enrichment skipped: %s", exc)

    for match in chosen:
        try:
            match["value_bets"] = best_value_bets(match)
        except Exception as exc:
            log.warning("Value-bet analysis skipped: %s", exc)
            match["value_bets"] = []

    return chosen



# ============================================================
# PREDICTIONS + QUALITY CONTROL
# ============================================================

def main_signal(p1x2):
    """Select the strongest 1X2 outcome and its probability."""
    outcomes = {
        "1": float(p1x2.get("home", 0.0)),
        "X": float(p1x2.get("draw", 0.0)),
        "2": float(p1x2.get("away", 0.0)),
    }
    code = max(outcomes, key=outcomes.get)
    names = {
        "1": "Gospodarz wygra",
        "X": "Remis",
        "2": "Goście wygrają",
    }
    return code, names[code], outcomes[code]



def signal_level(confidence):
    """Three exact-score strength tiers requested by the user."""
    p = float(confidence or 0.0)
    if p >= INCREDIBLE_SIGNAL_P:
        return "🤯 NIESAMOWICIE MOCNY SYGNAŁ AI"
    if p >= VERY_STRONG_SIGNAL_P:
        return "🔥 BARDZO MOCNY SYGNAŁ AI"
    if p >= STRONG_SIGNAL_P:
        return "🟢 MOCNY SYGNAŁ AI"
    return "⚪ SŁABY — ODRZUCONY"


def label(p):
    return signal_level(p)


def coupon_score(items):
    if not items:
        return 0.0
    return min(float(x.get("score_confidence", 0.0)) for x in items)


def _pair_strength(items):
    """Internal probability of the selected double exact-score pair."""
    if not items or len(items) < 2:
        return 0.0
    probs = []
    for x in items[:2]:
        scores = x.get("scores") or []
        if not scores:
            return 0.0
        probs.append(float(scores[0].get("rank_probability", scores[0].get("prob", 0.0))))
    return math.prod(probs)


def _fixture_key(match):
    return (
        norm_team(match.get("home", "")),
        norm_team(match.get("away", "")),
        str(match.get("date", "")),
    )


def _signal_fingerprint(match):
    return "|".join(
        [
            norm_team(match.get("home", "")),
            norm_team(match.get("away", "")),
            str(match.get("score", "")),
            str(match.get("date", "")),
        ]
    )


def _load_pair_state():
    if not EXACT_PAIR_STATE.exists():
        return None
    try:
        data = json.loads(EXACT_PAIR_STATE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        pair = data.get("matches")
        if not isinstance(pair, list) or len(pair) != 2:
            return None
        return data
    except Exception:
        return None


def _save_pair_state(matches, reason="initial"):
    if not matches or len(matches) != 2:
        return None

    pair_strength = _pair_strength(matches)
    data = {
        "timestamp": now().isoformat(),
        "reason": reason,
        "signal_level": signal_level(pair_strength),
        "pair_strength": pair_strength,
        "matches": matches,
    }
    EXACT_PAIR_STATE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return data


def _state_matches_current_fixture(state_match, candidate):
    return _fixture_key(state_match) == _fixture_key(candidate)


def _exact_score_rejection_reasons(match):
    """Return precise reasons why an exact-score candidate was rejected."""
    reasons = []
    probability = float(match.get("prob", 0.0))
    agreement = float(match.get("score_agreement", 0.0))
    confidence = float(match.get("score_confidence", 0.0))
    margin = float(match.get("score_margin", 0.0))
    home_n = int(match.get("venue_history_home", 0))
    away_n = int(match.get("venue_history_away", 0))

    if probability < EXACT_SCORE_MIN_PROB:
        reasons.append(f"dokładny wynik ma tylko {probability:.1%} (minimum {EXACT_SCORE_MIN_PROB:.1%})")
    if agreement < EXACT_SCORE_MIN_AGREEMENT:
        reasons.append(f"modele są zbyt mało zgodne ({agreement:.0%}, minimum {EXACT_SCORE_MIN_AGREEMENT:.0%})")
    if confidence < STRONG_SIGNAL_P:
        reasons.append(f"siła sygnału {confidence:.1%} < {STRONG_SIGNAL_P:.0%}")
    if margin < EXACT_SCORE_MIN_MARGIN:
        reasons.append(f"zbyt mała przewaga nad 2. wynikiem ({margin:.1%})")
    if (home_n + away_n) < EXACT_SCORE_HISTORY_MIN * 2:
        reasons.append(
            f"za mało historii stadionowej ({home_n + away_n}, minimum {EXACT_SCORE_HISTORY_MIN * 2})"
        )
    return reasons


def _is_strong_exact_score(match):
    """Very strict admission gate; weak candidates never enter the active coupon."""
    return not _exact_score_rejection_reasons(match)


def _record_rejections(rejected):
    """Persist rejection diagnostics without treating rejected tips as signals."""
    if not rejected:
        return
    rows = []
    for item in rejected:
        rows.append({
            "timestamp": now().isoformat(),
            "date": item.get("date", ""),
            "home": item.get("home", ""),
            "away": item.get("away", ""),
            "league": item.get("league", ""),
            "score": item.get("score", ""),
            "probability": item.get("prob", 0.0),
            "confidence": item.get("score_confidence", 0.0),
            "agreement": item.get("score_agreement", 0.0),
            "margin": item.get("score_margin", 0.0),
            "history": int(item.get("venue_history_home", 0)) + int(item.get("venue_history_away", 0)),
            "reasons": " | ".join(item.get("rejection_reasons", [])),
        })
    try:
        df = pd.DataFrame(rows)
        if REJECTION_LOG.exists():
            old = pd.read_csv(REJECTION_LOG)
            df = pd.concat([old, df], ignore_index=True)
        # Keep the diagnostic file bounded so Render storage does not grow forever.
        df.tail(5000).to_csv(REJECTION_LOG, index=False)
    except Exception as exc:
        log.warning("Nie udało się zapisać diagnostyki odrzuceń: %s", exc)


def _candidate_matches(history, upcoming_df, with_diagnostics=False):
    """Build strong exact-score candidates and separately collect rejected ones."""
    cand = []
    rejected = []

    for _, r in upcoming_df.iterrows():
        if str(r.get("status", "")).upper() in {
            "FT", "AET", "PEN", "CANC", "CANCELLED", "POSTPONED"
        }:
            continue

        match_date = r["date"]
        home = str(r["home"])
        away = str(r["away"])
        league = str(r.get("league", ""))

        if not home or not away or home == "nan" or away == "nan":
            continue

        p = predict(history, home, away, league=league, match_date=match_date)
        p.update({
            "date": str(match_date),
            "league": league,
            "competition_tier": competition_tier(league),
            "competition_priority": competition_priority(league),
            "uefa_focus": bool(is_uefa_competition(league)),
            "signal_code": "EXACT",
            "signal": "Dokładny wynik",
            "signal_prob": float(p["prob"]),
            "label": signal_level(p["score_confidence"]),
            "source": str(r.get("source", "football-data")),
        })

        reasons = _exact_score_rejection_reasons(p)
        if reasons:
            p["rejection_reasons"] = reasons
            rejected.append(p)
            continue

        cand.append(p)

    cand.sort(
        key=lambda x: (
            -int(x.get("competition_tier", 0)) if UEFA_PRIORITY_ENABLED else 0,
            -float(x.get("score_confidence", 0.0)),
            -float(x.get("prob", 0.0)),
            -float(x.get("score_agreement", 0.0)),
            -float(x.get("score_margin", 0.0)),
            pd.to_datetime(x.get("date"), utc=True, errors="coerce"),
        )
    )
    rejected.sort(key=lambda x: float(x.get("score_confidence", 0.0)), reverse=True)
    _record_rejections(rejected)
    if with_diagnostics:
        return cand, rejected
    return cand


def _pair_is_expired(state):
    """Reset after both original fixtures are no longer upcoming."""
    if not state or not state.get("matches"):
        return True

    active_count = 0
    now_utc = pd.Timestamp.now(tz="UTC")

    for m in state["matches"]:
        dt = pd.to_datetime(m.get("date"), utc=True, errors="coerce")
        if pd.notna(dt) and dt > now_utc:
            active_count += 1

    return active_count < 2


def _pair_rank(pair):
    """Rank a 2-leg AKO: UEFA tier first, then weakest-leg exact-score quality."""
    if not pair or len(pair) != 2:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    confs = [float(x.get("score_confidence", 0.0)) for x in pair]
    probs = [float(x.get("prob", 0.0)) for x in pair]
    agreements = [float(x.get("score_agreement", 0.0)) for x in pair]
    tiers = [int(x.get("competition_tier", competition_tier(x.get("league", "")))) for x in pair]
    uefa_count = sum(1 for t in tiers if t > 0)
    # For a pair, mixed UEFA/non-UEFA is below an all-UEFA pair.
    pair_tier_score = (min(tiers) / 3.0) if UEFA_PRIORITY_ENABLED else 0.0
    all_uefa_bonus = 1.0 if uefa_count == 2 else 0.0
    return (
        pair_tier_score,
        all_uefa_bonus,
        min(confs),
        min(probs),
        sum(agreements) / 2.0,
    )


def _best_pair(candidates):
    """Choose the strongest two-fixture pair; never use two legs from one fixture."""
    if len(candidates) < 2:
        return None
    best = None
    best_rank = None
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            a, b = candidates[i], candidates[j]
            if _fixture_key(a) == _fixture_key(b):
                continue
            pair = [a, b]
            rank = _pair_rank(pair)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = pair
    return best


def _choose_initial_pair(candidates):
    return _best_pair(candidates)


def _pair_strictly_better(new_pair, old_pair):
    """Only replace the active pair with a genuinely stronger pair.
    When UEFA strict focus is active, a UEFA pair cannot be replaced by
    a domestic pair of lower competition tier.
    """
    if not new_pair or not old_pair or len(new_pair) != 2 or len(old_pair) != 2:
        return False

    old_uefa = all(competition_tier(x.get("league", "")) > 0 for x in old_pair)
    new_uefa = all(competition_tier(x.get("league", "")) > 0 for x in new_pair)
    if UEFA_STRICT_FOCUS and old_uefa and not new_uefa:
        return False

    old_min_tier = min(competition_tier(x.get("league", "")) for x in old_pair)
    new_min_tier = min(competition_tier(x.get("league", "")) for x in new_pair)
    if UEFA_REPLACEMENT_TIER_LOCK and new_min_tier < old_min_tier:
        return False

    new_rank = _pair_rank(new_pair)
    old_rank = _pair_rank(old_pair)

    # Competition priority is treated as a gate, not something quality can simply cancel out.
    if new_rank[0] < old_rank[0]:
        return False

    quality_new = new_rank[2:]
    quality_old = old_rank[2:]
    not_weaker = all(n >= o for n, o in zip(quality_new, quality_old))
    meaningful = (
        quality_new[0] >= quality_old[0] + EXACT_PAIR_REPLACEMENT_EDGE
        or quality_new[1] >= quality_old[1] + EXACT_PAIR_REPLACEMENT_EDGE
        or quality_new[2] >= quality_old[2] + EXACT_PAIR_REPLACEMENT_EDGE
    )
    return not_weaker and meaningful


def _improved_pair(current_pair, fresh_candidates):
    """Search the whole upcoming pool, but replace the active pair only with a genuinely stronger pair."""
    best = _best_pair(fresh_candidates)
    if best is None or not _pair_strictly_better(best, current_pair):
        return current_pair, False, None
    return best, True, best


def _pair_summary_message(pair, prefix):
    strength = _pair_strength(pair)
    level = signal_level(strength)
    lines = [
        prefix,
        "",
        f"📡 SIŁA AKO: {strength:.1%}",
        level,
        "",
    ]
    for i, m in enumerate(pair, 1):
        lines += [
            f"{i}️⃣ {m['home']} — {m['away']}",
            f"🎯 Dokładny wynik: {m.get('score', 'brak')}",
            f"📈 Szansa modelu: {float(m.get('prob', 0.0)):.1%}",
            f"🧠 Siła sygnału: {float(m.get('score_confidence', 0.0)):.1%}",
            f"🤝 Zgodność modeli: {float(m.get('score_agreement', 0.0)):.0%}",
            "",
        ]
    lines.append("🎟️ AKO: 2 dokładne wyniki na te same 2 mecze.")
    return "\n".join(lines)


def make_predictions():
    history = load_history()

    if history.empty or len(history) < 200:
        raise RuntimeError(
            f"Za mało historii z darmowych źródeł: {len(history)} meczów."
        )

    upcoming_df = upcoming()
    if upcoming_df.empty:
        return [], None

    candidates = _candidate_matches(history, upcoming_df)
    state = _load_pair_state()

    # First run / expired coupon: choose exactly two strong fixtures.
    if state is None or _pair_is_expired(state):
        pair = _choose_initial_pair(candidates)
        return pair or [], coupon_score(pair) if pair else None

    current_pair = state.get("matches", [])
    fresh_pair, improved = _improved_pair(current_pair, candidates)

    # Return the SAME two fixtures. The caller decides whether to announce
    # an improvement or just a no-better-signal hourly status.
    return fresh_pair, (coupon_score(fresh_pair) if fresh_pair else None)


# ============================================================
# AUTOMATION / SIGNAL STATE
# ============================================================

def _utc_local_day_key():
    return now().strftime("%Y-%m-%d")


def _load_daily_signal_state():
    today = _utc_local_day_key()
    if not DAILY_SIGNAL_STATE.exists():
        return {"date": today, "updates": 0}
    try:
        data = json.loads(DAILY_SIGNAL_STATE.read_text(encoding="utf-8"))
        if data.get("date") != today:
            return {"date": today, "updates": 0}
        return {
            "date": today,
            "updates": int(data.get("updates", 0)),
        }
    except Exception:
        return {"date": today, "updates": 0}


def _daily_signal_allowed():
    return _load_daily_signal_state()["updates"] < MAX_DAILY_SIGNAL_UPDATES


def _count_daily_signal_update(reason, pair):
    data = _load_daily_signal_state()
    data["updates"] += 1
    data["last_reason"] = reason
    data["timestamp"] = now().isoformat()
    data["pair_fingerprint"] = [
        _signal_fingerprint(x) for x in (pair or [])
    ]
    DAILY_SIGNAL_STATE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return data


def _hourly_status_message(scanned, rejected, current=None, extra=""):
    lines = [
        "⏰ KONTROLA GODZINNA — BEZ WYJĄTKÓW",
        "",
        f"🔎 Przeanalizowano meczów: {scanned}",
        f"❌ Odrzucono słabych sygnałów: {rejected}",
        f"🧠 Priorytet: Liga Mistrzów → Liga Europy → Liga Konferencji",
    ]
    daily = _load_daily_signal_state()
    lines += [
        f"📨 Nowych aktualizacji sygnału dziś: {daily['updates']}/{MAX_DAILY_SIGNAL_UPDATES}",
    ]
    if current and len(current) == 2:
        lines += [
            "",
            f"🔒 Aktywne mecze: {current[0]['home']} — {current[0]['away']} | {current[1]['home']} — {current[1]['away']}",
            f"🎯 Wyniki: {current[0].get('score')} + {current[1].get('score')}",
            f"📡 Siła AKO: {_pair_strength(current):.1%}",
        ]
    if extra:
        lines += ["", extra]
    return "\n".join(lines)



# ============================================================
# DAILY COMBINED-MARKET ENGINE
# ============================================================

PRIORITY_DOMESTIC = {
    "serie a": 1.00,
    "la liga": 1.00,
    "bundesliga": 1.00,
    "premier league": 1.00,
    "ligue 1": 0.98,
    "ekstraklasa": 0.98,
    "primeira liga": 0.96,
    "portugal": 0.96,
    "turkey": 0.94,
    "turkish super lig": 0.94,
    "croatia": 0.92,
    "croatian hnl": 0.92,
}

def _league_priority_for_daily(league):
    key = re.sub(r"\s+", " ", str(league or "").strip().lower())
    tier = competition_tier(key)
    if tier == 3:
        return 1.12
    if tier == 2:
        return 1.09
    if tier == 1:
        return 1.06
    for name, value in PRIORITY_DOMESTIC.items():
        if name in key:
            return value
    return 0.80


def _market_candidate(match, label, probability, code):
    probability = float(probability or 0.0)
    if probability < MARKET_MIN_PROB:
        return None
    # Confidence is deliberately below 100% even when the model probability is high.
    # It is a model score, not a guarantee.
    base_conf = 0.72 * probability + 0.28 * float(match.get("score_confidence", 0.0))
    priority = _league_priority_for_daily(match.get("league", ""))
    quality = base_conf * priority
    return {
        "home": match["home"],
        "away": match["away"],
        "date": match.get("date", ""),
        "league": match.get("league", ""),
        "competition_tier": competition_tier(match.get("league", "")),
        "competition_priority": priority,
        "fixture_key": _fixture_key(match),
        "market_code": code,
        "market": label,
        "probability": probability,
        "confidence": min(0.99, base_conf),
        "quality": quality,
        "source": match.get("source", ""),
        "expected_goals": match.get("markets", {}).get("expected_goals", {}),
    }


def _daily_market_candidates(history, upcoming_df):
    """Analyze today's fixtures and return strong non-exact-score market signals."""
    out = []
    rejected = 0
    if upcoming_df is None or upcoming_df.empty:
        return out, rejected

    today = now().date()
    for _, r in upcoming_df.iterrows():
        status = str(r.get("status", "")).upper()
        if status in {"FT", "AET", "PEN", "CANC", "CANCELLED", "POSTPONED"}:
            continue

        dt = pd.to_datetime(r.get("date"), utc=True, errors="coerce")
        if pd.isna(dt):
            continue
        if dt.tz_convert(TZ).date() != today:
            continue

        home, away = str(r.get("home", "")), str(r.get("away", ""))
        league = str(r.get("league", ""))
        if not home or not away or home == "nan" or away == "nan":
            continue

        try:
            pred = predict(history, home, away, league=league, match_date=dt)
            pred["markets"] = market_options_from_prediction(pred)
        except Exception as exc:
            log.warning("Daily market prediction failed %s-%s: %s", home, away, exc)
            rejected += 1
            continue

        p1x2 = pred.get("p1x2", {})
        choices = [
            ("1", f"{home} wygra", p1x2.get("home", 0.0)),
            ("X2", f"{away} lub remis (X2)", p1x2.get("away", 0.0) + p1x2.get("draw", 0.0)),
            ("1X", f"{home} lub remis (1X)", p1x2.get("home", 0.0) + p1x2.get("draw", 0.0)),
        ]

        markets = pred.get("markets", {})
        for t in markets.get("totals", []):
            line = t.get("line")
            choices.append(("U"+str(line), f"Poniżej {line:g} gola", t.get("under", 0.0)))
            choices.append(("O"+str(line), f"Powyżej {line:g} gola", t.get("over", 0.0)))

        btts = markets.get("btts", {})
        choices += [
            ("BTTS_NO", "Obie drużyny strzelą: Nie", btts.get("no", 0.0)),
            ("BTTS_YES", "Obie drużyny strzelą: Tak", btts.get("yes", 0.0)),
        ]

        tg = markets.get("team_goals", {})
        choices += [
            ("H05", f"{home} strzeli powyżej 0.5 gola", tg.get("home_over_0_5", 0.0)),
            ("A05", f"{away} strzeli powyżej 0.5 gola", tg.get("away_over_0_5", 0.0)),
            ("H15", f"{home} strzeli powyżej 1.5 gola", tg.get("home_over_1_5", 0.0)),
            ("A15", f"{away} strzeli powyżej 1.5 gola", tg.get("away_over_1_5", 0.0)),
        ]

        local = []
        seen_codes = set()
        for code, label, prob in choices:
            if code in seen_codes:
                continue
            seen_codes.add(code)
            c = _market_candidate(pred, label, prob, code)
            if c:
                local.append(c)

        # One market per fixture in the combined coupon. Prefer the strongest,
        # but don't allow a very high-probability market to hide all diversity.
        if local:
            local.sort(key=lambda x: (x["quality"], x["probability"], x["confidence"]), reverse=True)
            out.append(local[0])
        else:
            rejected += 1

    # One fixture = one leg. UEFA gets a priority bonus, then the strongest model probability.
    out.sort(key=lambda x: (x["quality"], x["probability"], x["confidence"]), reverse=True)
    return out, rejected


def _daily_market_candidates_test(history, upcoming_df):
    """TEST MODE: return the strongest model markets without the 72% admission gate."""
    out = []
    scanned = 0
    errors = 0
    if upcoming_df is None or upcoming_df.empty:
        return out, scanned, errors

    today = now().date()
    for _, r in upcoming_df.iterrows():
        status = str(r.get("status", "")).upper()
        if status in {"FT", "AET", "PEN", "CANC", "CANCELLED", "POSTPONED"}:
            continue

        dt = pd.to_datetime(r.get("date"), utc=True, errors="coerce")
        if pd.isna(dt) or dt.tz_convert(TZ).date() != today:
            continue

        home, away = str(r.get("home", "")), str(r.get("away", ""))
        league = str(r.get("league", ""))
        if not home or not away or home == "nan" or away == "nan":
            continue

        scanned += 1
        try:
            pred = predict(history, home, away, league=league, match_date=dt)
            pred["markets"] = market_options_from_prediction(pred)
        except Exception as exc:
            log.warning("TEST market prediction failed %s-%s: %s", home, away, exc)
            errors += 1
            continue

        p1x2 = pred.get("p1x2", {})
        choices = [
            ("1", f"{home} wygra", p1x2.get("home", 0.0)),
            ("X", "Remis", p1x2.get("draw", 0.0)),
            ("2", f"{away} wygra", p1x2.get("away", 0.0)),
            ("X2", f"{away} lub remis (X2)", p1x2.get("away", 0.0) + p1x2.get("draw", 0.0)),
            ("1X", f"{home} lub remis (1X)", p1x2.get("home", 0.0) + p1x2.get("draw", 0.0)),
        ]

        markets = pred.get("markets", {})
        for t in markets.get("totals", []):
            line = t.get("line")
            choices.append(("U"+str(line), f"Poniżej {line:g} gola", t.get("under", 0.0)))
            choices.append(("O"+str(line), f"Powyżej {line:g} gola", t.get("over", 0.0)))

        btts = markets.get("btts", {})
        choices += [
            ("BTTS_NO", "Obie drużyny strzelą: Nie", btts.get("no", 0.0)),
            ("BTTS_YES", "Obie drużyny strzelą: Tak", btts.get("yes", 0.0)),
        ]

        tg = markets.get("team_goals", {})
        choices += [
            ("H05", f"{home} strzeli powyżej 0.5 gola", tg.get("home_over_0_5", 0.0)),
            ("A05", f"{away} strzeli powyżej 0.5 gola", tg.get("away_over_0_5", 0.0)),
            ("H15", f"{home} strzeli powyżej 1.5 gola", tg.get("home_over_1_5", 0.0)),
            ("A15", f"{away} strzeli powyżej 1.5 gola", tg.get("away_over_1_5", 0.0)),
        ]

        # TEST MODE deliberately does not apply MARKET_MIN_PROB.
        # We still compute the same confidence/quality formula as production.
        for code, label, prob in choices:
            prob = float(prob or 0.0)
            base_conf = 0.72 * prob + 0.28 * float(pred.get("score_confidence", 0.0))
            priority = _league_priority_for_daily(league)
            quality = base_conf * priority
            out.append({
                "home": home,
                "away": away,
                "date": str(dt),
                "league": league,
                "competition_tier": competition_tier(league),
                "competition_priority": priority,
                "fixture_key": _fixture_key(pred),
                "market_code": code,
                "market": label,
                "probability": prob,
                "confidence": min(0.99, base_conf),
                "quality": quality,
                "source": str(r.get("source", "")),
                "score": pred.get("score", ""),
                "score_confidence": float(pred.get("score_confidence", 0.0)),
            })

    # For readability: first take the best market from each fixture,
    # then rank fixtures globally. This prevents one fixture flooding the report.
    best_by_fixture = {}
    for c in out:
        key = c["fixture_key"]
        if key not in best_by_fixture or (c["quality"], c["probability"]) > (
            best_by_fixture[key]["quality"], best_by_fixture[key]["probability"]
        ):
            best_by_fixture[key] = c

    ranked = list(best_by_fixture.values())
    ranked.sort(key=lambda x: (x["quality"], x["probability"], x["confidence"]), reverse=True)
    return ranked, scanned, errors


def _exact_watch_state_load():
    if not EXACT_WATCH_STATE.exists():
        return {}
    try:
        data = json.loads(EXACT_WATCH_STATE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _exact_watch_state_save(data):
    EXACT_WATCH_STATE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _exact_watch_history_mode(history):
    """Label history quality using target-team venue counts, not raw CSV row totals."""
    if history is None or history.empty:
        return "prior-only"
    if "home_key" not in history.columns:
        history = history.copy()
        history["home_key"] = history["home"].map(norm_team)
        history["away_key"] = history["away"].map(norm_team)
    counts = []
    for team in INTERNATIONAL_TARGETS:
        key = norm_team(team)
        counts.append(int(history["home_key"].eq(key).sum()))
        counts.append(int(history["away_key"].eq(key).sum()))
    if not counts or max(counts, default=0) == 0:
        return "prior-only"
    return "normal" if min(counts) >= 20 else "sparse-data"


def _exact_watch_predictions(history):
    """Analyze all valid upcoming fixed fixtures and rank them by exact-score strength."""
    history_rows = int(len(history))
    history_mode = _exact_watch_history_mode(history)
    fixtures = _manual_exact_watch_fixtures()
    # The two exact-watch fixtures have fixed kickoff times on 18 December 2026.
    # Do not run the generic fixture resolver here: it downloads broad league
    # schedules and was the other source of /typy delays on a fresh Render
    # instance.
    result = []
    errors = 0
    skipped_past = 0
    current_utc = pd.Timestamp.now(tz="UTC")
    for _, r in fixtures.iterrows():
        try:
            dt = pd.to_datetime(r["date"], utc=True, errors="coerce")
            # A manually selected match with unknown kickoff is NOT considered finished.
            if pd.isna(dt):
                dt = current_utc + pd.Timedelta(hours=1)
            elif dt <= current_utc:
                skipped_past += 1
                continue
            pred = predict(history, r["home"], r["away"], league=r["league"], match_date=dt)

            # Venue history targets are DATA targets, not hard eligibility gates.
            # We prefer up to the configured HOME target for the home team + AWAY target for the away team,
            # but if the API/data source is short, still analyze the fixture
            # instead of returning zero valid predictions.
            hd = pred.get("history_diagnostics", {}) or {}
            required_counts = {
                "home_h": int(hd.get("home_h", 0)),
                "home_a": int(hd.get("home_a", 0)),
                "away_h": int(hd.get("away_h", 0)),
                "away_a": int(hd.get("away_a", 0)),
            }
            missing = []
            if required_counts["home_h"] < INTERNATIONAL_HOME_TARGET:
                missing.append(f"home_team_home={required_counts['home_h']}/{INTERNATIONAL_HOME_TARGET}")
            if required_counts["away_a"] < INTERNATIONAL_AWAY_TARGET:
                missing.append(f"away_team_away={required_counts['away_a']}/{INTERNATIONAL_AWAY_TARGET}")
            pred["venue_sample_short"] = bool(missing)
            pred["venue_sample_missing"] = missing
            pred["venue_sample_counts"] = required_counts
            if missing:
                log.warning(
                    "VENUE DATA SHORT %s-%s: %s — analysis continues",
                    r["home"], r["away"], ", ".join(missing)
                )
            pred["history_mode"] = history_mode
            pred["history_rows"] = history_rows
            ranked = exact_score_intelligence_rank(
                pred,
                context={
                    **(r.get("context") or {}),
                    "history_mode": history_mode,
                    "history_rows": history_rows,
                    # DataFrame is passed only as transient context; it is NOT
                    # inserted into the prediction/state JSON payload.
                    "history_df": history,
                    "history_diagnostics": {
                        "history_rows": int(len(history)),
                    },
                },
            )
            # HARD FALLBACK: the base prediction already contains TOP exact scores.
            # If the intelligence ranker ever returns an empty list, do not lose a
            # valid fixture merely because the secondary ranking layer failed.
            if not ranked:
                fallback_scores = []
                for sc in (pred.get("top_scores") or []):
                    score = str(sc.get("score", "")).strip()
                    if not score:
                        continue
                    prob = float(sc.get("prob", 0.0) or 0.0)
                    fallback_scores.append({
                        "score": score,
                        "prob": max(prob, 1e-9),
                        "rank_probability": max(prob, 1e-9),
                        "baseline_probability": max(prob, 1e-9),
                        "ai_lift": 1.0,
                        "stability": 0.0,
                        "scenario": sc.get("scenario", "standard"),
                    })
                ranked = fallback_scores
            internal = ranked[:max(EXACT_WATCH_INTERNAL_SCORES, EXACT_WATCH_TOP_SCORES)]
            scores = internal[:EXACT_WATCH_TOP_SCORES]
            top = scores[0] if scores else {}
            second = scores[1] if len(scores) > 1 else {}
            # v13 fixture score: BASELINE + AI RANKING + AI LIFT.
            # The lift is secondary; it cannot rescue a weak absolute score.
            top_prob = float(top.get("rank_probability", top.get("prob", 0.0)))
            second_prob = float(second.get("rank_probability", second.get("prob", 0.0)))
            third_prob = float(scores[2].get("rank_probability", 0.0)) if len(scores) > 2 else 0.0
            stability = float(top.get("stability", 0.0))
            margin = max(0.0, top_prob - second_prob)
            top3_mass = min(1.0, top_prob + second_prob + third_prob)
            ai_lift = float(top.get("ai_lift", 1.0))
            baseline = float(top.get("baseline_probability", 0.0))
            lift_score = min(1.0, max(0.0, (ai_lift - 0.40) / max(0.01, EXACT_V13_LIFT_CAP - 0.40)))
            fixture_quality = (
                top_prob *
                (0.56 +
                 EXACT_V13_STABILITY_WEIGHT * stability +
                 0.10 * min(1.0, margin / 0.08) +
                 EXACT_V13_TOP3_MASS_WEIGHT * min(1.0, top3_mass / 0.45) +
                 EXACT_V13_AI_LIFT_WEIGHT * lift_score)
            )
            # Sparse history lowers confidence, not eligibility.
            if history_mode == "sparse-data":
                fixture_quality *= 0.72
            elif history_mode == "prior-only":
                fixture_quality *= 0.45
            result.append({
                "home": r["home"], "away": r["away"], "league": r["league"],
                "date": str(dt), "scores": scores, "internal_scores": internal,
                "best_score": scores[0]["score"] if scores else pred.get("score", ""),
                "score_confidence": float(pred.get("score_confidence", 0.0)),
                "baseline_probability": float(top.get("baseline_probability", 0.0)) if top else 0.0,
                "ai_lift": float(top.get("ai_lift", 1.0)) if top else 1.0,
                "base_prediction": pred, "context": r.get("context") or {},
                "history_mode": history_mode, "history_rows": history_rows,
                "fixture_quality": fixture_quality,
            })
        except Exception as exc:
            log.warning("Exact watch prediction failed %s-%s: %s", r["home"], r["away"], exc)
            errors += 1
    result.sort(key=lambda x: (x.get("fixture_quality", 0.0), x.get("score_confidence", 0.0)), reverse=True)
    return result, errors, skipped_past


def _exact_watch_combinations(predictions):
    """Build exactly the requested TOP-7 double exact-score combinations.

    IMPORTANT FIX v42:
    The previous implementation could return [] when an upstream score had
    rank_probability=0/missing, even though valid exact-score strings existed.
    That made /typy print "Nie udało się zbudować..." after successful analyses.
    Here score candidates are never discarded merely because a probability
    field is missing/zero. The ranking probability falls back to baseline/prob
    and finally to a tiny positive value. With 5x5 candidates this produces 7
    combinations every time; no bookmaker odds are used.
    """
    if len(predictions) != 2:
        return []

    left = list(predictions[0].get("scores") or predictions[0].get("internal_scores") or [])
    right = list(predictions[1].get("scores") or predictions[1].get("internal_scores") or [])
    if not left or not right:
        return []

    def _prob(sc):
        for key in ("rank_probability", "prob", "baseline_probability"):
            try:
                v = float(sc.get(key, 0.0))
                if math.isfinite(v) and v > 0:
                    return v
            except Exception:
                pass
        return 1e-9

    def _stab(sc):
        try:
            v = float(sc.get("stability", 0.0))
            return max(0.0, min(1.0, v)) if math.isfinite(v) else 0.0
        except Exception:
            return 0.0

    raw = []
    for ia, a in enumerate(left):
        for ib, b in enumerate(right):
            first = str(a.get("score", "")).strip()
            second = str(b.get("score", "")).strip()
            if not first or not second:
                continue
            pa = _prob(a)
            pb = _prob(b)
            combined = pa * pb
            stability = 0.5 * (_stab(a) + _stab(b))
            raw.append({
                "first": first,
                "second": second,
                "probability": combined,
                "base_probability": _prob(a) * _prob(b),
                "stability": stability,
                "score_quality": combined * (0.84 + 0.16 * stability),
                "_ia": ia,
                "_ib": ib,
            })

    if not raw:
        return []

    raw.sort(key=lambda x: (x["score_quality"], x["probability"]), reverse=True)

    # Always expose up to 7 mathematically ranked pairs. Diversification is a
    # presentation preference only and must never reduce a valid 5x5 pool.
    target = min(EXACT_WATCH_TOP_COMBINATIONS, len(raw))
    selected = []
    used = set()

    # First pass: diversify the two score columns while preserving quality.
    for candidate in raw:
        key = (candidate["first"], candidate["second"])
        if key in used:
            continue
        if not selected:
            selected.append(candidate)
            used.add(key)
            continue
        similarity = 0.0
        for chosen in selected:
            if candidate["first"] == chosen["first"]:
                similarity += 0.5
            if candidate["second"] == chosen["second"]:
                similarity += 0.5
        adjusted = candidate["score_quality"] * (1.0 - EXACT_PAIR_DIVERSITY_PENALTY * similarity)
        candidate["diversified_quality"] = adjusted
        if adjusted >= raw[0]["score_quality"] * 0.20:
            selected.append(candidate)
            used.add(key)
        if len(selected) >= target:
            break

    # Guaranteed fill: if diversification rejected too many candidates, take
    # the strongest remaining pairs. This is the key v42 fix.
    if len(selected) < target:
        for candidate in raw:
            key = (candidate["first"], candidate["second"])
            if key in used:
                continue
            selected.append(candidate)
            used.add(key)
            if len(selected) >= target:
                break

    selected.sort(key=lambda x: (x["score_quality"], x["probability"]), reverse=True)
    return selected[:target]

def _exact_watch_new_signals(previous_predictions, all_predictions, max_new=3):
    """Find genuinely new or materially strengthened exact-score signals.
    A signal is tied to fixture + exact score; it is new when it was not in the
    previous internal ranking, or materially stronger than before. Bookmaker odds
    are never considered.
    """
    old = {}
    for pred in previous_predictions or []:
        key = (norm_team(pred.get("home", "")), norm_team(pred.get("away", "")))
        for sc in pred.get("internal_scores", pred.get("scores", [])):
            score = sc.get("score")
            if score:
                old[(key, score)] = float(sc.get("rank_probability", sc.get("prob", 0.0)))

    candidates = []
    for pred in all_predictions:
        key = (norm_team(pred.get("home", "")), norm_team(pred.get("away", "")))
        for rank, sc in enumerate(pred.get("internal_scores", pred.get("scores", [])), 1):
            score = sc.get("score")
            if not score:
                continue
            current = float(sc.get("rank_probability", sc.get("prob", 0.0)))
            previous = old.get((key, score))
            is_new = previous is None
            strengthened = previous is not None and current >= previous * 1.12 and current - previous >= 0.015
            if is_new or strengthened:
                candidates.append({
                    "home": pred["home"], "away": pred["away"], "score": score,
                    "rank": rank, "probability": current,
                    "previous_probability": previous, "strengthened": strengthened
                })
    candidates.sort(key=lambda x: (x["probability"], x.get("strengthened", False)), reverse=True)
    return candidates[:max_new]


def _exact_watch_message(all_predictions, selected, combinations, update=False, errors=0, new_combinations=None, new_signals=None):
    title = "🔄 AKTUALIZACJA 30-MINUTOWA" if update else "🎯 EXACT DOUBLE INTELLIGENCE — 2 MECZE → 5 WYNIKÓW NA MECZ → 7 AKO x2"
    cal = _exact_watch_calibration_load()
    resolved = int(cal.get("resolved", 0))
    hits = int(cal.get("hits", 0))
    cal_line = f"📈 Historyczna trafność TOP3 tego modułu: {hits}/{resolved} = {hits/resolved:.1%}" if resolved else "📈 Historyczna trafność TOP3: jeszcze brak prób"
    mode = all_predictions[0].get("history_mode", "unknown") if all_predictions else "unknown"
    rows = all_predictions[0].get("history_rows", 0) if all_predictions else 0
    mode_text = {
        "normal": "🟢 Dane historyczne: tryb normalny",
        "sparse-data": "🟡 Dane historyczne: tryb ograniczony (mała próbka)",
        "prior-only": "🔴 Brak historii drużyn — używam wyłącznie stabilnych priorytetów; sygnał ma niską wiarygodność",
    }.get(mode, f"⚪ Tryb danych: {mode}")
    lines = [
        title,
        f"📅 {now().strftime('%d.%m.%Y %H:%M')} ({TZ})",
        cal_line,
        mode_text + f" | rekordów: {rows}",
        "",
        "🔎 RANKING 2 MECZÓW — EXACT DOUBLE INTELLIGENCE (BEZ KURSÓW)"
    ]
    for i, pred in enumerate(all_predictions, 1):
        best = pred["scores"][0] if pred.get("scores") else {}
        lines.append(f"{i}. {pred['home']} — {pred['away']} → najlepszy {best.get('score','?')} | siła meczu {pred.get('fixture_quality',0.0):.2%}")
    lines += ["", "🏆 2 NAJPEWNIEJSZE MECZE — TOP 5 DOKŁADNYCH WYNIKÓW KAŻDEGO"]
    for i, pred in enumerate(selected, 1):
        lines.append(f"{i}. {pred['home']} — {pred['away']}")
        for j, sc in enumerate(pred["scores"], 1):
            # Stage 2: independent cross-check. The baseline/Poisson estimate and
            # Monte Carlo estimate are displayed separately from the AI ranking;
            # they are model estimates, not a guarantee or a calibrated promise.
            exact_base = float(sc.get("baseline_probability", sc.get("prob", 0.0)))
            exact_mc = float(sc.get("monte_carlo_probability", 0.0))
            exact_check = 0.5 * max(0.0, exact_base) + 0.5 * max(0.0, exact_mc)
            lines.append(
                f"   {j}. {sc['score']} — 🧠 AI ranking {float(sc.get('rank_probability',0.0)):.2%} "
                f"| 🎯 II analiza: szac. trafienia dokładnego wyniku {exact_check:.2%} "
                f"(Poisson {exact_base:.2%} / MC {exact_mc:.2%}) "
                f"| AI LIFT ×{float(sc.get('ai_lift',1.0)):.2f}"
            )
        dq = pred.get("base_prediction", {}).get("data_quality", {})
        lines.append(
            f"   📚 Dane meczu: {dq.get('home_recent_matches', 0)} ostatnich H / "
            f"{dq.get('away_recent_matches', 0)} ostatnich A | "
            f"H2H — próbka powtarzalności {dq.get('h2h_matches', 0)}/12"
        )
        # Show all stored verified meetings and explain the deliberately limited model windows.
        pair_keys = {norm_team(pred.get("home", "")), norm_team(pred.get("away", ""))}
        h2h_total = sum(
            1 for row in STATIC_CLUB_H2H_ROWS
            if {norm_team(row[1]), norm_team(row[2])} == pair_keys
        )
        h2h_pattern_sample = int(dq.get("h2h_matches", 0) or 0)
        if h2h_total:
            lines.append(
                f"   🤝 H2H: {h2h_total} spotkań w bazie; model używa do 12 ostatnich "
                f"w analizie powtarzalności i do 6 w korekcie λ goli "
                f"(w tej analizie próbka wzorców: {h2h_pattern_sample})."
            )
        else:
            lines.append("   🤝 H2H: brak potwierdzonych wcześniejszych spotkań; korekta H2H neutralna.")
        fixture_context = pred.get("context", {}) or {}
        if fixture_context.get("stadium"):
            lines.append(f"   🏟️ Stadion: {fixture_context.get('stadium')}")
        officials = []
        if fixture_context.get("referee"):
            officials.append(f"sędzia {fixture_context.get('referee')}")
        if fixture_context.get("assistants"):
            officials.append(f"asystenci: {fixture_context.get('assistants')}")
        if fixture_context.get("fourth_official"):
            officials.append(f"techniczny: {fixture_context.get('fourth_official')}")
        if fixture_context.get("VAR"):
            officials.append(f"VAR: {fixture_context.get('VAR')}")
        if fixture_context.get("AVAR"):
            officials.append(f"AVAR: {fixture_context.get('AVAR')}")
        if officials:
            lines.append("   🧑‍⚖️ Obsada: " + " | ".join(officials))
        # Transparent diagnostic: show the real amount of venue-specific history
        # available to the model for BOTH teams, not just the matchup slice.
        hk = norm_team(pred.get("home", ""))
        ak = norm_team(pred.get("away", ""))
        try:
            hd = pred.get("base_prediction", {}).get("history_diagnostics", {})
            hh, ha = int(hd.get("home_h", 0)), int(hd.get("home_a", 0))
            ah, aa = int(hd.get("away_h", 0)), int(hd.get("away_a", 0))
            lines.append(f"   🔬 Historia drużyn: {pred.get('home','?')} H/A {hh}/{ha} | {pred.get('away','?')} H/A {ah}/{aa}")
            if hh < INTERNATIONAL_HOME_TARGET or aa < INTERNATIONAL_AWAY_TARGET:
                lines.append(
                    f"   ⚠️ Niepełna próbka celu: wymagane do {INTERNATIONAL_HOME_TARGET} HOME gospodarza + "
                    f"{INTERNATIONAL_AWAY_TARGET} AWAY gościa. Brakujące mecze NIE są sztucznie tworzone."
                )
            else:
                lines.append(
                    f"   ✅ Pełna próbka celu: {INTERNATIONAL_HOME_TARGET}+ HOME gospodarza + "
                    f"{INTERNATIONAL_AWAY_TARGET}+ AWAY gościa."
                )
            hg = pred.get("base_prediction", {})
            referee = hg.get("referee", {}) or {}
            if referee.get("name") and referee.get("cards_per_match") is not None:
                penalty_text = (
                    f"{float(referee.get('penalties_per_match', 0)):.2f}/mecz"
                    if referee.get("penalties_verified", False) else "brak danych"
                )
                lines.append(
                    f"   🧑‍⚖️ SĘDZIA: {referee.get('name')} | styl: {referee.get('style','brak opisu')} | "
                    f"kartki {float(referee.get('cards_per_match',0)):.2f}/mecz | "
                    f"faule {float(referee.get('fouls_per_match',0)):.1f}/mecz | "
                    f"karne {penalty_text} "
                    f"(próba: {int(referee.get('matches_sample',0))} meczów; {referee.get('source','')})"
                )
            elif referee.get("name"):
                lines.append(f"   🧑‍⚖️ SĘDZIA: {referee.get('name')} — brak zweryfikowanych statystyk stylu.")
            venue_splits = hg.get("venue_splits", {}) or {}
            for team_name in (pred.get("home", ""), pred.get("away", "")):
                team_split = venue_splits.get(team_name, {}) or {}
                def _fmt_venue(v):
                    v = v or {}
                    n = int(v.get("matches", 0))
                    wdl = f"{int(v.get('wins',0))}-{int(v.get('draws',0))}-{int(v.get('losses',0))}"
                    return (f"{n} meczów W-D-L {wdl}, gole {int(v.get('gf',0))}:{int(v.get('ga',0))}, "
                            f"śr. {float(v.get('avg_gf',0)):.2f}:{float(v.get('avg_ga',0)):.2f}, "
                            f"BTTS {float(v.get('btts_pct',0)):.0%}, O2.5 {float(v.get('over25_pct',0)):.0%}")
                lines.append(
                    f"   📊 {team_name}: DOM { _fmt_venue(team_split.get('home')) } | "
                    f"WYJ { _fmt_venue(team_split.get('away')) }"
                )
            for team_name in (pred.get("home", ""), pred.get("away", "")):
                shots = STATIC_TEAM_SHOT_SUMMARIES.get(norm_team(team_name))
                if shots:
                    all_s = shots["all"]
                    home_s = shots["home"]
                    away_s = shots["away"]
                    lines.append(
                        f"   🎯 STRZAŁY 2026/27 ({team_name}, 15 meczów): "
                        f"{all_s[0]} strzałów / {all_s[1]} celnych; "
                        f"dom {home_s[0]}/{home_s[1]}, wyjazd {away_s[0]}/{away_s[1]}"
                    )
            lines.append(
                f"   🧭 Wpływ stylu sędziego na λ goli: "
                f"×{float(referee.get('model_goal_multiplier',1.0)):.3f} "
                f"({float(referee.get('model_effect_pct',0.0)):+.2f}%; ograniczona korekta)"
            )
            lines.append(
                f"   🔥 BRAMKI: {hg.get('high_goal_signal','brak danych')} | "
                f"śr. gole z ostatnich meczów: {float(hg.get('recent_avg_total_goals',0.0)):.2f} | "
                f"4+ gole model: {float(hg.get('model_4plus_probability',0.0)):.1%} | "
                f"5+ gole model: {float(hg.get('model_5plus_probability',0.0)):.1%}"
            )
            weather = hg.get("weather", {})
            if weather.get("available"):
                probability = weather.get("precipitation_probability_pct")
                probability_text = f", prawd. opadów {float(probability):.0f}%" if probability is not None else ""
                gust = weather.get("wind_gust_kmh")
                gust_text = f", porywy do {float(gust):.0f} km/h" if gust is not None else ""
                lines.append(
                    f"   🌦️ Pogoda ({weather.get('source','źródło pogodowe')}, {weather.get('forecast_hour','')}) : "
                    f"{weather.get('condition','')}, {float(weather.get('temperature_c', 0)):.1f}°C, "
                    f"opady {float(weather.get('precipitation_mm_h', 0)):.1f} mm/h{probability_text}, "
                    f"wiatr {float(weather.get('wind_kmh', 0)):.0f} km/h{gust_text}; "
                    f"korekta goli ×{float(weather.get('goal_multiplier', 1.0)):.3f}"
                )
            else:
                lines.append("   🌦️ Pogoda: brak wiarygodnej prognozy — model bez korekty pogodowej.")
        except Exception:
            pass
    if not selected:
        lines += [
            "",
            "🛑 BRAK BARDZO MOCNEGO SYGNAŁU",
            "Nie tworzę sztucznego AKO — do rankingu trafiają tylko dostępne, zweryfikowane dane.",
            "Brakujące mecze nie są uzupełniane priorytetami ani losowymi rekordami.",
        ]
    lines += ["", "🎫 TOP 7 POŁĄCZONYCH AKO x2 — DOKŁADNE WYNIKI"]
    new_keys = {(c.get("first"), c.get("second")) for c in (new_combinations or [])}
    for i, c in enumerate(combinations, 1):
        marker = "🆕 " if (c.get("first"), c.get("second")) in new_keys else ""
        lines.append(f"{i}. {marker}{c['first']} + {c['second']} → modelowo {c['probability']:.4%}")
    if errors:
        lines += ["", f"⚠️ Błędy analizy: {errors}"]
    lines += [
        "",
        "🔥 HIGH-GOAL v2: forma + średnia + osobny udział 4+ i 5+ goli + masa Poissona/ensemble; korekta jest ograniczona, nie wymusza wysokich wyników.",
        "🧠 V62: analiza główna → II niezależna kontrola wyniku (Poisson + Monte Carlo) → TOP 5 → TOP 7 AKO.",
        "🚫 KURS BUKMACHERA: 0% WPŁYWU NA WYBÓR DOKŁADNEGO WYNIKU.",
    ]
    if update and new_signals:
        lines += ["", "🚨 NOWE / WZMOCNIONE SYGNAŁY EXACT SCORE"]
        for i, sig in enumerate(new_signals, 1):
            if sig.get("previous_probability") is None:
                lines.append(f"{i}. 🆕 {sig['home']} — {sig['away']} → {sig['score']} | AI {sig['probability']:.2%}")
            else:
                lines.append(f"{i}. 🔥 WZMOCNIONY {sig['home']} — {sig['away']} → {sig['score']} | AI {sig['probability']:.2%} (wcześniej {sig['previous_probability']:.2%})")
    elif update:
        lines += ["", "ℹ️ Brak nowego lub wyraźnie wzmocnionego sygnału exact-score w tym skanie."]
    if update:
        lines += ["", "🧠 Bot ponownie przeliczył oba wskazane mecze i porównał wynik z poprzednim skanem.", "⏱️ Kolejna kontrola za około 30 minut."]
    else:
        lines += ["🛡️ To są prognozy modelu, nie gwarancje trafienia.", "⏱️ Bot będzie automatycznie kontrolował oba wskazane mecze co 30 minut."]
    return "\n".join(lines)


def _exact_watch_calibration_load():
    if not EXACT_WATCH_CALIBRATION_FILE.exists():
        return {"resolved": 0, "hits": 0, "samples": []}
    try:
        d = json.loads(EXACT_WATCH_CALIBRATION_FILE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {"resolved": 0, "hits": 0, "samples": []}
    except Exception:
        return {"resolved": 0, "hits": 0, "samples": []}


def _exact_watch_calibration_save(data):
    try:
        EXACT_WATCH_CALIBRATION_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("Nie udało się zapisać kalibracji exact watch: %s", exc)


def _resolve_exact_watch_history(history):
    """After matches finish, compare the last 3-ranked predictions with actual score."""
    state = _exact_watch_state_load()
    if not state or state.get("resolved"):
        return state
    samples = []
    resolved_count = 0
    hits = 0
    for item in state.get("predictions", []):
        home, away = item.get("home"), item.get("away")
        dt = pd.to_datetime(item.get("date"), utc=True, errors="coerce")
        if pd.isna(dt):
            continue
        x = history[(history.home_key == norm_team(home)) & (history.away_key == norm_team(away))].copy()
        if x.empty:
            continue
        x["date2"] = pd.to_datetime(x["date"], utc=True, errors="coerce")
        x = x[x.date2 >= dt - pd.Timedelta(days=1)]
        x = x[x.date2 <= dt + pd.Timedelta(days=3)]
        if x.empty:
            continue
        r = x.sort_values("date2").iloc[-1]
        actual = f"{int(r.hg)}:{int(r.ag)}"
        predicted = [sc.get("score") for sc in item.get("scores", [])]
        hit = actual in predicted
        resolved_count += 1
        hits += int(hit)
        samples.append({"home": home, "away": away, "actual": actual, "predicted_top3": predicted, "hit_top3": hit})
    if resolved_count:
        state["resolved"] = True
        state["resolved_count"] = resolved_count
        state["hit_top3"] = hits
        state["samples"] = samples
        _exact_watch_state_save(state)
        cal = _exact_watch_calibration_load()
        cal["resolved"] = int(cal.get("resolved", 0)) + resolved_count
        cal["hits"] = int(cal.get("hits", 0)) + hits
        cal.setdefault("samples", []).extend(samples)
        cal["samples"] = cal["samples"][-1000:]
        _exact_watch_calibration_save(cal)
    return state


def _load_club_exact_history():
    """Load club results from Premier League, Serie A and other league CSVs.

    The league rows are retained for league scoring environments and chronological Elo.
    For the four target teams, the loader can use up to 25 home + 25 away matches
    from the available season CSVs; embedded 2026/27 results and verified H2H
    records remain available as an offline fallback.
    """
    frames = []
    seasons_back = max(12, HISTORY_SEASONS)
    for year in range(CURRENT_SEASON - seasons_back, CURRENT_SEASON + 1):
        for code in ("E0", "D1", "D2", "F1", "B1", "PL", "I1", "I2"):
            try:
                raw = download_fd(year, code)
                converted = fd_to_internal(raw, code, year)
                if converted.empty:
                    continue
                converted["date"] = pd.to_datetime(converted["date"], utc=True, errors="coerce")
                converted["hg"] = pd.to_numeric(converted["hg"], errors="coerce")
                converted["ag"] = pd.to_numeric(converted["ag"], errors="coerce")
                converted = converted.dropna(subset=["date", "hg", "ag", "home", "away"])
                converted["home_key"] = converted["home"].map(norm_team)
                converted["away_key"] = converted["away"].map(norm_team)
                converted["source"] = "football-data-historical-csv"
                frames.append(converted)
            except Exception as exc:
                log.warning("CLUB HISTORY %s %s failed: %s", year, code, exc)

    # Always merge the last local cache, not only when every download fails.
    # This preserves league rows during a partial outage and helps a Render
    # instance that already has a warm history cache.
    if HISTORY_CACHE.exists():
        try:
            cached = pd.read_csv(HISTORY_CACHE)
            if not cached.empty and {"date", "home", "away", "hg", "ag"}.issubset(cached.columns):
                cached["date"] = pd.to_datetime(cached["date"], utc=True, errors="coerce")
                cached["hg"] = pd.to_numeric(cached["hg"], errors="coerce")
                cached["ag"] = pd.to_numeric(cached["ag"], errors="coerce")
                cached["home_key"] = cached["home"].map(norm_team)
                cached["away_key"] = cached["away"].map(norm_team)
                if "source" not in cached.columns:
                    cached["source"] = "local-history-cache"
                frames.append(cached.dropna(subset=["date", "hg", "ag", "home", "away"]))
                log.warning("CLUB HISTORY: used local cache (%d rows)", len(cached))
        except Exception as exc:
            log.warning("CLUB HISTORY cache read failed: %s", exc)

    static = _static_club_h2h_df()
    if not static.empty:
        frames.append(static)
    if STATIC_VERIFIED_MATCH_STATS:
        verified_stats = pd.DataFrame(STATIC_VERIFIED_MATCH_STATS)
        verified_stats["date"] = pd.to_datetime(verified_stats["date"], utc=True, errors="coerce")
        verified_stats["home_key"] = verified_stats["home"].map(norm_team)
        verified_stats["away_key"] = verified_stats["away"].map(norm_team)
        frames.append(verified_stats)
    static_team_rows = _static_team_database_df()
    if not static_team_rows.empty:
        frames.append(static_team_rows)
        log.warning("MANUAL TEAM HISTORY: merged %d embedded score-only rows", len(static_team_rows))

    # When APIFY_TOKEN is configured, merge the optional Flashscore history actor
    # directly into this exact-watch loader as well. Verified detailed rows take
    # precedence during de-duplication; missing values are never filled by guesses.
    try:
        flashscore_live = _apify_fetch_target_history(force=False)
        if flashscore_live is not None and not flashscore_live.empty:
            if "home_key" not in flashscore_live.columns:
                flashscore_live["home_key"] = flashscore_live["home"].map(norm_team)
            if "away_key" not in flashscore_live.columns:
                flashscore_live["away_key"] = flashscore_live["away"].map(norm_team)
            target_keys = {norm_team(t) for t in INTERNATIONAL_TARGETS}
            flashscore_live = flashscore_live[
                flashscore_live["home_key"].isin(target_keys) |
                flashscore_live["away_key"].isin(target_keys)
            ].copy()
            if not flashscore_live.empty:
                frames.append(flashscore_live)
                log.warning("FLASHSCORE/APIFY exact-watch history: merged %d rows", len(flashscore_live))
    except Exception as exc:
        log.warning("FLASHSCORE/APIFY exact-watch merge skipped: %s", exc)

    if not frames:
        return pd.DataFrame(columns=[
            "date", "home", "away", "hg", "ag", "league", "source", "home_key", "away_key"
        ])

    all_df = pd.concat(frames, ignore_index=True, sort=False)
    all_df["date"] = pd.to_datetime(all_df["date"], utc=True, errors="coerce")
    all_df["hg"] = pd.to_numeric(all_df["hg"], errors="coerce")
    all_df["ag"] = pd.to_numeric(all_df["ag"], errors="coerce")
    all_df = all_df.dropna(subset=["date", "hg", "ag", "home", "away"])
    all_df = all_df[(all_df["hg"] >= 0) & (all_df["ag"] >= 0)]
    all_df = all_df[all_df["date"] < pd.Timestamp.now(tz="UTC")].copy()
    all_df["hg"] = all_df["hg"].astype(int)
    all_df["ag"] = all_df["ag"].astype(int)
    all_df["home_key"] = all_df["home"].map(norm_team)
    all_df["away_key"] = all_df["away"].map(norm_team)
    all_df = all_df[all_df["home_key"].ne("") & all_df["away_key"].ne("")]
    # Prefer a richer verified match row over a duplicate score-only fallback.
    detail_cols = [c for c in (
        "home_xg", "away_xg", "home_possession", "away_possession",
        "home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target",
        "home_corners", "away_corners", "home_fouls", "away_fouls",
        "home_big_chances", "away_big_chances", "home_touches_box", "away_touches_box",
        "home_yellow_cards", "away_yellow_cards",
        "home_red_cards", "away_red_cards", "scorers_json", "assists_json",
        "statistics_json", "incidents_json"
    ) if c in all_df.columns]
    if detail_cols:
        all_df["_detail_score"] = all_df[detail_cols].notna().sum(axis=1)
        all_df = all_df.sort_values(["_detail_score", "date"], ascending=[True, True])
    all_df = all_df.drop_duplicates(
        subset=["date", "home_key", "away_key", "hg", "ag"], keep="last"
    )
    all_df = all_df.drop(columns=["_detail_score"], errors="ignore").sort_values("date").reset_index(drop=True)

    try:
        all_df.to_csv(HISTORY_CACHE, index=False)
    except Exception as exc:
        log.warning("CLUB HISTORY cache write failed: %s", exc)

    for team in INTERNATIONAL_TARGETS:
        k = norm_team(team)
        h = int(all_df["home_key"].eq(k).sum())
        a = int(all_df["away_key"].eq(k).sum())
        log.warning("CLUB TARGET HISTORY %s HOME=%d/%d AWAY=%d/%d", team, h, INTERNATIONAL_HOME_TARGET, a, INTERNATIONAL_AWAY_TARGET)

    for a_name, b_name in (("Frosinone", "Lazio"), ("Lecce", "Inter")): 
        ak, bk = norm_team(a_name), norm_team(b_name)
        h2h_n = int((all_df["home_key"].eq(ak) & all_df["away_key"].eq(bk) |
                     all_df["home_key"].eq(bk) & all_df["away_key"].eq(ak)).sum())
        log.warning("CLUB H2H %s-%s => %d loaded rows", a_name, b_name, h2h_n)
    return all_df


def _load_exact_watch_history_fast():
    """Fast targeted loader for the four selected club teams.

    Uses the four relevant domestic divisions plus verified H2H/cache fallback.
    It never substitutes national-team results for club results.
    """
    try:
        history = _load_club_exact_history()
        if history is not None and not history.empty:
            return history
    except Exception as exc:
        log.warning("Club exact history load failed: %s", exc)

    if HISTORY_CACHE.exists():
        try:
            cached = pd.read_csv(HISTORY_CACHE)
            if not cached.empty and {"date", "home", "away", "hg", "ag"}.issubset(cached.columns):
                cached["date"] = pd.to_datetime(cached["date"], utc=True, errors="coerce")
                cached["home_key"] = cached["home"].map(norm_team)
                cached["away_key"] = cached["away"].map(norm_team)
                return _normalise_international_history(cached)
        except Exception:
            log.exception("Nie udało się odczytać lokalnej historii klubowej")

    # Last resort: only verified club H2H rows, with the mode later labeled sparse.
    return _static_club_h2h_df()


def process_exact_watch(chat_id=None, update=False):
    """
    Analyze both fixed Serie A fixtures and rank the best available exact-double pair.
    The venue target is up to 25 HOME matches for the home club and 25 AWAY matches
    for the visiting club; it is a data target, not a hard eligibility gate. Verified
    H2H histories are loaded separately (8 Frosinone-Lazio; 44 Lecce-Inter).
    Exact-score candidates are ranked relatively. Bookmaker odds are never used.
    """
    history = _load_exact_watch_history_fast()

    # Coverage-aware history mode: this checks actual home/away appearances
    # for all four target clubs, rather than incorrectly trusting total CSV rows.
    history_mode = _exact_watch_history_mode(history)
    history_rows = int(len(history))

    if history.empty:
        history = pd.DataFrame(columns=[
            "date", "home", "away", "hg", "ag", "league",
            "home_key", "away_key"
        ])

    old_state = _exact_watch_state_load()
    _FAST_STATE["last_scan_time"] = now()
    previous_predictions = old_state.get("all_predictions", []) if update else []

    if old_state.get("enabled") and old_state.get("date") != str(now().date()):
        try:
            _resolve_exact_watch_history(history)
        except Exception:
            log.exception("Nie udało się rozliczyć poprzedniego exact watch")

    all_predictions, errors, skipped_past = _exact_watch_predictions(history)
    if len(all_predictions) < 2:
        fixture_names = ", ".join(
            f"{r.get('home','?')}–{r.get('away','?')}" for r in _manual_exact_watch_fixtures().to_dict("records")
        )
        if skipped_past and errors == 0:
            send(
                "⏭️ Nie tworzę nowych typów, ponieważ mniej niż 2 wskazane mecze są jeszcze przed rozpoczęciem.\n"
                f"⚽ Lista kontrolna: {fixture_names}\n"
                f"⏭️ Pominięto mecze już rozpoczęte/zakończone: {skipped_past}\n"
                "🛡️ Bot nie będzie przewidywał wyniku meczu, który już się rozpoczął.",
                chat_id
            )
            return False
        diag_lines = []
        for p in all_predictions:
            if p.get("venue_sample_short"):
                c = p.get("venue_sample_counts", {})
                diag_lines.append(
                    f"🔎 {p.get('home','?')}–{p.get('away','?')}: "
                    f"H/A gospodarza {c.get('home_h',0)}/{c.get('home_a',0)} | "
                    f"H/A gościa {c.get('away_h',0)}/{c.get('away_a',0)}"
                )
        send(
            "❌ Nie udało się przygotować co najmniej dwóch prognoz dokładnego wyniku.\n"
            f"📊 Historia wejściowa: {history_rows} rekordów | tryb: {history_mode}\n"
            f"⚽ Sprawdzane mecze: {fixture_names}\n"
            f"⚠️ Błędy pojedynczych analiz: {errors}/{len(_manual_exact_watch_fixtures())}\n"
            f"⏭️ Pominięto faktycznie zakończone/rozpoczęte mecze: {skipped_past}\n"
            + ("\n".join(diag_lines) + "\n" if diag_lines else "") +
            "📚 Historia celu: do 15 zakończonych meczów ligowych na drużynę (w tym 57 unikalnych spotkań po usunięciu duplikatów). H2H w bazie: 8 wpisów Frosinone–Lazio (w tym 2 towarzyskie) i 6 najnowszych wpisów Lecce–Inter. Szczegółowe statystyki Flashscore są dopisane tylko tam, gdzie raport został potwierdzony; pozostałe wpisy mają status kontroli.\n"
            "➡️ Bot nie tworzy sztucznego AKO.",
            chat_id
        )
        return False

    # Select the two fixtures by RELATIVE exact-score quality, not by bookmaker odds
    # and not by an absolute threshold.
    def fixture_rank(p):
        scores = p.get("scores") or []
        if not scores:
            return -1.0
        top = scores[0]
        prob = float(top.get("rank_probability", top.get("prob", 0.0)))
        conf = float(p.get("score_confidence", 0.0))
        stability = float(top.get("stability", 0.0))
        agreement = float(p.get("base_prediction", {}).get("score_agreement", 0.0))
        # Geometric blend prevents one metric from dominating the whole decision.
        vals = [max(1e-6, prob), max(1e-6, conf), max(1e-6, stability), max(1e-6, agreement)]
        return math.exp(sum(math.log(v) for v in vals) / len(vals))

    ranked = sorted([p for p in all_predictions if p.get("scores")], key=fixture_rank, reverse=True)

    # Emergency normalization: if a valid analysis has TOP scores in its base
    # prediction but the outer "scores" field is empty, restore those candidates.
    for p in all_predictions:
        if p.get("scores"):
            continue
        base_pred = p.get("base_prediction") or {}
        restored = []
        for sc in (base_pred.get("top_scores") or []):
            score = str(sc.get("score", "")).strip()
            if score:
                prob = float(sc.get("prob", 0.0) or 0.0)
                restored.append({
                    "score": score,
                    "prob": max(prob, 1e-9),
                    "rank_probability": max(prob, 1e-9),
                    "baseline_probability": max(prob, 1e-9),
                    "ai_lift": 1.0,
                    "stability": 0.0,
                })
        if restored:
            p["scores"] = restored[:EXACT_WATCH_TOP_SCORES]
            p["internal_scores"] = restored[:max(EXACT_WATCH_INTERNAL_SCORES, EXACT_WATCH_TOP_SCORES)]
            p["best_score"] = restored[0]["score"]
            ranked.append(p)

    ranked.sort(key=fixture_rank, reverse=True)
    selected = ranked[:2]

    # Rank all available score-pairs for the selected two fixtures. This is the
    # actual decision criterion. There is deliberately NO "minimum AKO strength".
    combinations = _exact_watch_combinations(selected)

    if not combinations:
        debug = []
        for p in selected:
            debug.append(f"{p.get('home','?')}–{p.get('away','?')}: SCORE={len(p.get('scores') or [])}, INTERNAL={len(p.get('internal_scores') or [])}, VENUE_SAMPLE_SHORT={p.get('venue_sample_short', False)}")
        send(
            "❌ Nie udało się zbudować kombinacji dokładnych wyników.\n"
            "🔎 DIAGNOSTYKA: " + (" | ".join(debug) if debug else "brak 2 kwalifikujących analiz") + "\n"
            "⚠️ Ta wersja NIE będzie ukrywać przyczyny jako ogólnego błędu SCORE.",
            chat_id
        )
        return False

    best = combinations[0]
    pair_probability = float(best.get("probability", 0.0))

    # Human-readable relative confidence. This is NOT a claim that the real-world
    # chance equals this percentage; it only describes the model's internal ranking.
    alternatives = [float(c.get("score_quality", 0.0)) for c in combinations]
    best_q = max(alternatives) if alternatives else 0.0
    second_q = alternatives[1] if len(alternatives) > 1 else 0.0
    dominance = (best_q / second_q) if second_q > 0 else 999.0

    state = _exact_watch_state_load()
    previous = state.get("combinations", []) if update else []
    previous_keys = {(c.get("first"), c.get("second")) for c in previous}
    new_combinations = [
        c for c in combinations
        if (c.get("first"), c.get("second")) not in previous_keys
    ]
    new_signals = (
        _exact_watch_new_signals(previous_predictions, all_predictions, max_new=3)
        if update else []
    )

    # Never say "no signal" merely because an absolute threshold was missed.
    # If the model has candidates, report the strongest relative choice.
    message = _exact_watch_message(
        all_predictions,
        selected,
        combinations,
        update=update,
        errors=errors,
        new_combinations=new_combinations,
        new_signals=new_signals,
    )

    # Append a transparent decision block.
    decision = (
        "\n\n🧠 DECYZJA RELATYWNA MODELU\n"
        f"🎯 Najmocniejsza para: {best.get('first','?')} + {best.get('second','?')}\n"
        f"📊 Iloczyn wewnętrznych prawdopodobieństw: {pair_probability:.2%}\n"
        f"🧮 V17: baseline vs AI + ensemble/MC/xG jest pokazywane przy każdym wyniku.\n"
        f"📈 Przewaga #1 nad #2 w rankingu: "
        f"{dominance:.2f}×\n"
        "ℹ️ To ranking modelu, NIE gwarancja trafienia i NIE kurs bukmacherski."
    )
    send(message + decision, chat_id)

    state.update({
        "enabled": True,
        "resolved": False,
        "date": str(now().date()),
        "last_update": now().isoformat(),
        "combinations": combinations,
        "predictions": selected,
        "all_predictions": all_predictions,
    })
    _exact_watch_state_save(state)
    return True

def exact_watch_worker():
    """Background watcher: re-analyze the two exact-score fixtures every 30 minutes."""
    log.info("EXACT WATCH: co %s minut", EXACT_WATCH_INTERVAL_MINUTES)
    while True:
        try:
            state = _exact_watch_state_load()
            if not state.get("enabled") or state.get("date") != str(now().date()):
                time.sleep(30)
                continue
            current = now()
            last = state.get("last_update")
            due = True
            if last:
                try:
                    last_dt = datetime.fromisoformat(last)
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=ZoneInfo(TZ))
                    due = (current - last_dt).total_seconds() >= EXACT_WATCH_INTERVAL_MINUTES * 60
                except Exception:
                    due = True
            if due:
                process_exact_watch(chat_id=TG_CHAT, update=True)
            time.sleep(30)
        except Exception as exc:
            log.exception("Błąd exact-score watch: %s", exc)
            time.sleep(30)


def _daily_test_message(markets, scanned, errors, akos=None):
    lines = [
        f"🧪 TEST MASTER OF AI — {now().strftime('%d.%m.%Y')}",
        "",
        f"🔎 Przeanalizowano dzisiejszych meczów: {scanned}",
        f"⚠️ Błędy analizy: {errors}",
        "",
        "🏆 NAJLEPSZE SYGNAŁY MODELU:",
        "⚠️ To są sygnały testowe — nie są sztucznie podbijane do progu AKO.",
        "",
    ]

    if not markets:
        lines.append("❌ Nie znaleziono żadnego meczu do testu.")
    else:
        for i, m in enumerate(markets[:TEST_TOP_MARKETS], 1):
            if m["probability"] >= MARKET_STRONG_PROB:
                tier = "🟢 MOCNY"
            elif m["probability"] >= MARKET_MIN_PROB:
                tier = "🟡 GRANICZNY"
            else:
                tier = "🔴 PONIŻEJ PROGU"
            lines.append(
                f"{i}. {tier} {m['home']} — {m['away']}\n"
                f"   🎯 {m['market']}\n"
                f"   📊 Prawdopodobieństwo modelu: {m['probability']:.1%}\n"
                f"   🧠 Pewność modelu: {m['confidence']:.1%}\n"
                f"   ⚽ Najlepszy dokładny wynik: {m['score']}"
            )

    if akos:
        lines += ["", "🎫 AKO PRODUKCYJNE ZNALEZIONE W TYM SKANIE:"]
        for ako in akos:
            lines.append(
                f"• AKO x{ako['size']} — modelowo {ako['combined_probability']:.2%}"
            )
    else:
        lines += [
            "",
            "🛡️ Brak AKO przy obecnych progach produkcyjnych.",
            "To NIE oznacza braku sygnałów — powyżej widzisz, co model wybrałby w trybie testowym.",
        ]

    return "\n".join(lines)


def _build_daily_akos(candidates):
    """Build several AKOs from distinct fixtures: x2, x3, x5 and optionally x7."""
    if not candidates:
        return []
    unique = []
    seen = set()
    for c in candidates:
        if c["fixture_key"] in seen:
            continue
        seen.add(c["fixture_key"])
        unique.append(c)

    strong = [x for x in unique if x["probability"] >= MARKET_STRONG_PROB]
    pool = strong if len(strong) >= 2 else [x for x in unique if x["probability"] >= MARKET_MIN_PROB]
    if len(pool) < 2:
        return []

    result = []
    for n in (2, 3, 5, MARKET_MAX_LEGS):
        if n < 2 or n > len(pool) or n > MARKET_MAX_LEGS:
            continue
        legs = pool[:n]
        combined = math.prod(float(x["probability"]) for x in legs)
        result.append({
            "size": n,
            "legs": legs,
            "combined_probability": combined,
        })
    return result


def _daily_ako_message(akos, scanned, rejected, hour):
    date_text = now().strftime("%d.%m.%Y")
    lines = [
        f"🎫 TYPY KOMBINOWANE — {date_text}",
        f"⏰ Automatyczna kontrola: {hour:02d}:00",
        "",
        f"🔎 Przeanalizowano dzisiejszych meczów: {scanned}",
        f"❌ Odrzucono słabe sygnały: {rejected}",
        "🏆 Priorytet: LM → LE → LKE → Serie A / La Liga / Bundesliga / Premier League / Ligue 1 / Ekstraklasa / Portugalia / Turcja / Chorwacja",
        "",
    ]
    for ako in akos:
        lines += [
            f"🎫 AKO x{ako['size']}",
            "➖➖➖➖",
        ]
        for leg in ako["legs"]:
            lines.append(
                f"⚽ {leg['home']} - {leg['away']} → {leg['market']} "
                f"(pewność modelu: {leg['probability']:.1%})"
            )
        lines += [
            f"🧠 NAJSŁABSZA NOGA: {min(x['probability'] for x in ako['legs']):.1%}",
            f"📊 Modelowe prawdopodobieństwo wszystkich nóg: {ako['combined_probability']:.2%}",
            "",
        ]
    lines += [
        "⚠️ Prawdopodobieństwa są wyliczeniami modelu, nie gwarancją trafienia.",
        "🚫 Kursów bukmacherskich nie używam do sztucznego podbijania pewności.",
    ]
    return "\n".join(lines)


def process_daily_combined_signal(chat_id=None):
    """Daily scan. In TEST_MODE, always exposes the strongest markets for validation."""
    history = load_history()
    if history.empty or len(history) < 200:
        send("🎫 TYPY KOMBINOWANE\n\n❌ Brak wystarczającej historii do analizy.", chat_id)
        return False

    upcoming_df = _manual_test_fixtures() if TEST_MODE else upcoming()
    candidates, rejected = _daily_market_candidates(history, upcoming_df)
    akos = _build_daily_akos(candidates)

    if TEST_MODE:
        test_markets, scanned, errors = _daily_market_candidates_test(history, upcoming_df)
        send(_daily_test_message(test_markets, scanned, errors, akos), chat_id)
        return bool(test_markets or akos)

    if not akos:
        send(
            f"🎫 TYPY KOMBINOWANE — {now().strftime('%d.%m.%Y')}\n\n"
            f"🔎 Przeanalizowano: {len(upcoming_df) if upcoming_df is not None else 0}\n"
            f"❌ Odrzucono: {rejected}\n\n"
            "🛡️ Nie znaleziono wystarczająco mocnych rynków do AKO. "
            "Bot nie dobiera słabych typów na siłę.",
            chat_id,
        )
        return False

    send(
        _daily_ako_message(akos, len(upcoming_df), rejected, now().hour),
        chat_id,
    )
    return True

def _load_auto_slot_state():
    if not AUTO_SLOT_STATE.exists():
        return {}
    try:
        data = json.loads(AUTO_SLOT_STATE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_auto_slot_state(slot):
    AUTO_SLOT_STATE.write_text(
        json.dumps({"last_slot": slot, "timestamp": now().isoformat()},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _next_auto_run():
    current = now()
    for hour in AUTO_SEND_HOURS:
        candidate = current.replace(hour=hour, minute=0, second=0, microsecond=0)
        if candidate > current:
            return candidate
    tomorrow = current + timedelta(days=1)
    return tomorrow.replace(
        hour=min(AUTO_SEND_HOURS), minute=0, second=0, microsecond=0
    )


def scheduled_worker():
    """Run automatically at exactly 09:00..20:00 Europe/Warsaw."""
    log.info("AUTO AKO: godziny %s, strefa %s", AUTO_SEND_HOURS, TZ)
    while True:
        try:
            if not AUTO_SCAN:
                time.sleep(30)
                continue

            current = now()
            slot = current.strftime("%Y-%m-%d-%H")
            if current.minute == 0 and current.hour in AUTO_SEND_HOURS:
                state = _load_auto_slot_state()
                if state.get("last_slot") != slot:
                    process_daily_combined_signal()
                    _save_auto_slot_state(slot)
                time.sleep(61)
                continue

            nxt = _next_auto_run()
            time.sleep(max(5, min(60, (nxt - now()).total_seconds())))
        except Exception as exc:
            log.exception("Błąd automatycznego AKO: %s", exc)
            time.sleep(30)


def process_hourly_signal(chat_id=None, force_first=False):
    """Hard hourly controller: always reports status, while keeping one active 2-match AKO."""
    history = load_history()

    if history.empty or len(history) < 200:
        send(
            _hourly_status_message(
                0, 0, extra="❌ Brak wystarczającej historii. Nie tworzę sztucznego sygnału."
            ),
            chat_id,
        )
        return False

    upcoming_df = upcoming()
    candidates, rejected = (
        _candidate_matches(history, upcoming_df, with_diagnostics=True)
        if not upcoming_df.empty else ([], [])
    )
    state = _load_pair_state()

    if state is None or _pair_is_expired(state):
        pair = _choose_initial_pair(candidates)
        if pair and len(pair) == 2:
            # First activation is one signal update for the day.
            if _daily_signal_allowed():
                _save_pair_state(pair, reason="first_uefa_priority_pair")
                save_last(pair, coupon_score(pair))
                save_predictions(pair, coupon_score(pair))
                _count_daily_signal_update("initial_pair", pair)
                send(prediction_message(pair, coupon_score(pair)), chat_id)
                send(
                    _hourly_status_message(
                        len(candidates) + len(rejected),
                        len(rejected),
                        current=pair,
                        extra="🟢 Utworzono aktywny duet 2 MECZE × 1 DOKŁADNY WYNIK. Maksymalnie 5 zmian sygnału dziennie."
                    ),
                    chat_id,
                )
                return True

            send(
                _hourly_status_message(
                    len(candidates) + len(rejected),
                    len(rejected),
                    extra="🛑 Dzisiejszy limit 5 nowych sygnałów został wykorzystany. Aktywny duet nie jest losowo zmieniany."
                ),
                chat_id,
            )
            return False

        send(
            _hourly_status_message(
                len(candidates) + len(rejected),
                len(rejected),
                extra="🔒 Nie znaleziono 2 wyników spełniających rygorystyczne warunki."
            ),
            chat_id,
        )
        return False

    current = state["matches"]
    fresh, improved, replacement = _improved_pair(current, candidates)

    if improved and _daily_signal_allowed():
        _save_pair_state(fresh, reason="stronger_uefa_pair")
        save_last(fresh, coupon_score(fresh))
        save_predictions(fresh, coupon_score(fresh))
        _count_daily_signal_update("stronger_pair", fresh)

        send(
            _pair_summary_message(
                fresh,
                "🚨 NOWY MOCNIEJSZY SYGNAŁ — AKTYWNY DUET ZAKTUALIZOWANY"
            ),
            chat_id,
        )
        send(
            _hourly_status_message(
                len(candidates) + len(rejected),
                len(rejected),
                current=fresh,
                extra="🟢 Zmiana zaakceptowana dopiero po spełnieniu rygoru jakości i priorytetu UEFA."
            ),
            chat_id,
        )
        return True

    if improved and not _daily_signal_allowed():
        reason = "🛑 Limit 5 nowych sygnałów na dziś został wykorzystany. Nie zmieniam aktywnego duetu."
    else:
        reason = (
            "🔒 NIE ZNALEZIONO LEPSZEGO TYPU. Aktywny duet pozostaje bez zmian."
        )

    send(
        _hourly_status_message(
            len(candidates) + len(rejected),
            len(rejected),
            current=current,
            extra=reason,
        ),
        chat_id,
    )
    return False


def diagnostics_message():
    """Explain why recent candidates were rejected without presenting them as tips."""
    if not REJECTION_LOG.exists():
        return "🔎 Brak zapisanej diagnostyki odrzuconych sygnałów."
    try:
        df = pd.read_csv(REJECTION_LOG).tail(200)
        if df.empty:
            return "🔎 Brak odrzuconych sygnałów w diagnostyce."
        reasons = {}
        for raw in df.get("reasons", pd.Series(dtype=str)).fillna(""):
            for reason in str(raw).split(" | "):
                if reason:
                    key = reason.split(" (")[0]
                    reasons[key] = reasons.get(key, 0) + 1
        top = sorted(reasons.items(), key=lambda x: x[1], reverse=True)[:DIAGNOSTIC_LIMIT]
        lines = [
            "🔎 DIAGNOSTYKA ODRZUCANYCH SYGNAŁÓW",
            "",
            f"Ostatnio odrzuconych analiz: {len(df)}",
            "",
        ]
        for reason, count in top:
            lines.append(f"❌ {count}× {reason}")
        lines += [
            "",
            "🧪 NAJBLIŻSZE ODRZUCONE MECZE (TYLKO DIAGNOSTYKA):",
        ]
        recent = df.sort_values("confidence", ascending=False).drop_duplicates(
            subset=["home", "away"]
        ).head(3)
        for _, row in recent.iterrows():
            reason_text = str(row.get("reasons", "")).split(" | ")[0]
            lines.append(
                f"• {row.get('home', '')} — {row.get('away', '')}: {reason_text}"
            )
        lines += [
            "",
            "⚠️ Odrzucone mecze NIE są typami i nie trafiają do AKO.",
            "🎯 Celem jest jakość, nie liczba wysyłanych sygnałów.",
        ]
        return "\n".join(lines)
    except Exception as exc:
        return f"🔎 Diagnostyka niedostępna: {exc}"


# ============================================================
# TELEGRAM
# ============================================================

def tg(method, data=None):
    """Call Telegram API and report its description without leaking the bot token."""
    if not TG_TOKEN:
        raise RuntimeError("Brak TELEGRAM_BOT_TOKEN")

    url = f"https://api.telegram.org/bot{TG_TOKEN}/{method}"
    try:
        r = requests.post(url, data=data or {}, timeout=25)
    except requests.RequestException as exc:
        raise RuntimeError(f"Telegram API {method}: problem z połączeniem ({type(exc).__name__})") from None

    try:
        payload = r.json()
    except ValueError:
        payload = {}

    if not r.ok or not payload.get("ok"):
        description = payload.get("description") or f"HTTP {r.status_code}; nieczytelna odpowiedź Telegrama"
        raise RuntimeError(f"Telegram API {method}: {description}")

    return payload


def _telegram_chunks(message, limit=3900):
    """Split long plain-text messages safely below Telegram's 4096-char limit."""
    text = str(message or "")
    if not text:
        return [" "]

    chunks = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) > limit:
            if current:
                chunks.append(current)
            current = line
        else:
            current += line

    if current:
        chunks.append(current)
    return chunks or [" "]


def send(msg, chat_id=None):
    chat_id = chat_id or TG_CHAT

    if not TG_TOKEN or not chat_id:
        print(msg, flush=True)
        return

    # No parse_mode is used, so plain text is safe to split at line boundaries.
    for part in _telegram_chunks(msg):
        tg("sendMessage", {
            "chat_id": chat_id,
            "text": part,
            "disable_web_page_preview": "true",
        })



def prediction_message(chosen, score):
    if not chosen or len(chosen) != 2:
        return (
            "🟡 BRAK WYSTARCZAJĄCO MOCNEGO AKO\n\n"
            "AI odrzuciło słabe sygnały.\n"
            "Nie wysyłam losowych dokładnych wyników."
        )

    pair_strength = _pair_strength(chosen)
    lines = [
        "🤖 MASTER OF AI v10 — EXACT DOUBLE INTELLIGENCE",
        "",
        "🎟️ AKTYWNY AKO: 2 MECZE × 1 DOKŁADNY WYNIK",
        f"📡 SIŁA CAŁEGO AKO: {pair_strength:.1%}",
        signal_level(pair_strength),
        "🏆 Priorytet: LM → LE → LKE",
        "",
    ]

    for i, x in enumerate(chosen, 1):
        patterns = x.get("historical_patterns", {})
        lines += [
            f"⚽ MECZ {i}: {x['home']} — {x['away']}",
            f"🏆 Rozgrywki: {x.get('league', '')}",
            f"🎯 DOKŁADNY WYNIK: {x.get('score', 'brak')}",
            f"📈 Prawdopodobieństwo modelu: {float(x.get('prob', 0.0)):.1%}",
            f"🧠 Siła sygnału: {float(x.get('score_confidence', 0.0)):.1%}",
            f"🤝 Zgodność modeli: {float(x.get('score_agreement', 0.0)):.0%}",
            f"📊 Forma: {float(x.get('form_home', 0)):.0%} vs {float(x.get('form_away', 0)):.0%}",
            f"📚 Historia: {x.get('matches_home', 0)} vs {x.get('matches_away', 0)} meczów",
            f"🔁 Powtarzalność wzorców: {float(x.get('pattern_quality', 0)):.0%}",
            f"🧩 Powtórzenie wyniku H2H: {patterns.get('h2h_repeated_score', 0)}× / {patterns.get('h2h_sample', 0)}",
            f"♟️ Elo: {x.get('elo_home', 1500):.0f} vs {x.get('elo_away', 1500):.0f}",
            f"⚽ Oczekiwane gole: {x.get('lh', 0):.2f} vs {x.get('la', 0):.2f}",
            "",
        ]

    lines += [
        "🔒 AI skupia się wyłącznie na tych 2 meczach.",
        "⏰ Co godzinę wykonuje pełną kontrolę.",
        f"📨 Maksymalnie {MAX_DAILY_SIGNAL_UPDATES} nowych aktualizacji sygnału dziennie.",
        "⚠️ Dokładny wynik pozostaje prognozą, a nie gwarancją.",
    ]
    return "\n".join(lines)


def compare_and_announce_signal(chosen, chat_id=None):
    """
    Backward-compatible wrapper. The strict controller now handles the
    complete 2-leg coupon and the hourly status.
    """
    if chosen and len(chosen) == 2:
        old = _load_pair_state()
        if old is None:
            _save_pair_state(chosen, reason="compatibility")
            send(prediction_message(chosen, coupon_score(chosen)), chat_id)


def save_predictions(chosen, score):
    rows = []

    for x in chosen:
        rows.append({
            "timestamp": now().isoformat(),
            "date": x["date"],
            "home": x["home"],
            "away": x["away"],
            "league": x["league"],
            "score_prediction": x["score"],
            "probability": x["prob"],
            "raw_probability": x["raw_prob"],
            "signal_code": x["signal_code"],
            "signal": x["signal"],
            "signal_probability": x["signal_prob"],
            "p_home": x["p1x2"]["home"],
            "p_draw": x["p1x2"]["draw"],
            "p_away": x["p1x2"]["away"],
            "source": x["source"],
            "expected_goals_home": x.get("markets", {}).get("expected_goals", {}).get("home"),
            "expected_goals_away": x.get("markets", {}).get("expected_goals", {}).get("away"),
            "btts_yes": x.get("markets", {}).get("btts", {}).get("yes"),
        })

    if not rows:
        return

    nd = pd.DataFrame(rows)

    if PREDICTIONS_LOG.exists():
        try:
            old = pd.read_csv(PREDICTIONS_LOG)
            nd = pd.concat([old, nd], ignore_index=True)
        except Exception:
            pass

    nd.to_csv(PREDICTIONS_LOG, index=False)


def load_last():
    if not LAST_COUPON.exists():
        return None

    try:
        return json.loads(
            LAST_COUPON.read_text(encoding="utf-8")
        )
    except Exception:
        return None


def save_last(chosen, score):
    LAST_COUPON.write_text(
        json.dumps({
            "timestamp": now().isoformat(),
            "score": score,
            "items": chosen,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_last_signal():
    if not LAST_SIGNAL.exists():
        return None
    try:
        return json.loads(LAST_SIGNAL.read_text(encoding="utf-8"))
    except Exception:
        return None


def strongest_signal(chosen):
    if not chosen:
        return None

    # Strongest signal = highest main 1X2 probability.
    return max(
        chosen,
        key=lambda x: (
            float(x.get("signal_prob", 0.0)),
            -pd.to_datetime(
                x.get("date"),
                utc=True,
                errors="coerce"
            ).timestamp()
            if pd.notna(pd.to_datetime(x.get("date"), utc=True, errors="coerce"))
            else 0,
        ),
    )


def save_last_signal(chosen):
    if not chosen:
        return None

    best = max(
        chosen,
        key=lambda x: (
            float(x.get("score_confidence", 0.0)),
            float(x.get("prob", 0.0)),
        ),
    )

    old_seen = _load_seen_exact_signals()
    for item in chosen:
        old_seen.add(_signal_fingerprint(item))

    data = {
        "timestamp": now().isoformat(),
        "home": best["home"],
        "away": best["away"],
        "date": best["date"],
        "league": best["league"],
        "signal": "Dokładny wynik",
        "signal_code": "EXACT",
        "score": best["score"],
        "score_prob": best.get("prob", 0.0),
        "score_confidence": best.get("score_confidence", 0.0),
        "score_agreement": best.get("score_agreement", 0.0),
        "seen": sorted(old_seen),
    }
    LAST_SIGNAL.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return data


# ============================================================
# RESULT CHECKING
# ============================================================

def evaluate_predictions():
    """
    Basic backtest against matches already present in the local history.
    This evaluates the model without pretending it can know future data.

    It is intentionally conservative: it reports exact-score hits and
    1X2 hits, but does not claim profitability.
    """
    if not PREDICTIONS_LOG.exists():
        return "Brak zapisanych predykcji."

    pred = pd.read_csv(PREDICTIONS_LOG)
    hist = load_history()

    if pred.empty or hist.empty:
        return "Brak danych do rozliczenia."

    pred["date"] = pd.to_datetime(pred["date"], utc=True, errors="coerce")
    hist["date"] = pd.to_datetime(hist["date"], utc=True, errors="coerce")

    exact = 0
    result_1x2 = 0
    total = 0

    for _, p in pred.iterrows():
        x = hist[
            (hist.date >= p.date - pd.Timedelta(days=2)) &
            (hist.date <= p.date + pd.Timedelta(days=2)) &
            (hist.home_key == norm_team(p.home)) &
            (hist.away_key == norm_team(p.away))
        ]

        if x.empty:
            continue

        r = x.sort_values("date").iloc[-1]
        total += 1

        actual = f"{int(r.hg)}:{int(r.ag)}"
        if actual == str(p.score_prediction):
            exact += 1

        ph = float(p.p_home)
        pdra = float(p.p_draw)
        pa = float(p.p_away)

        pred_res = "H" if ph >= pdra and ph >= pa else (
            "D" if pdra >= ph and pdra >= pa else "A"
        )

        real_res = "H" if r.hg > r.ag else (
            "D" if r.hg == r.ag else "A"
        )

        if pred_res == real_res:
            result_1x2 += 1

    if total == 0:
        return "Nie udało się jeszcze rozliczyć żadnego zakończonego meczu."

    return (
        "📊 ROZLICZENIE MASTER OF AI\n\n"
        f"Rozliczone mecze: {total}\n"
        f"Dokładny wynik: {exact}/{total} = {exact/total:.1%}\n"
        f"1X2: {result_1x2}/{total} = {result_1x2/total:.1%}\n\n"
        "To statystyka modelu, nie gwarancja przyszłej skuteczności."
    )


# ============================================================
# TELEGRAM COMMANDS
# ============================================================

def status_message():
    usage = _load_api_usage()

    return (
        "🤖 MASTER OF AI działa.\n\n"
        f"📚 Historia: Football-Data + lokalny cache\n"
        f"🌍 Lig: {len(FD_LEAGUES)}\n"
        f"🎯 Tryb: EXACT DOUBLE INTELLIGENCE | silnik {EXACT_ENGINE_VERSION}\n"
        f"🎟️ Aktywny duet: 2 mecze × 1 dokładny wynik + 5 niezależnych wariantów\n"
        f"📊 Min. exact-score: {EXACT_SCORE_MIN_PROB:.0%}\n"
        f"🟢 Mocny exact-score od: {STRONG_SIGNAL_P:.0%}\n"
        f"🔥 Bardzo mocny exact-score od: {VERY_STRONG_SIGNAL_P:.0%}\n"
        f"🤯 Niesamowicie mocny exact-score od: {INCREDIBLE_SIGNAL_P:.0%}\n"
        f"⏰ Kontrola: co 30 minut — bez wyjątków\n"
        f"🏆 UEFA: LM → LE → LKE | ścisły priorytet\n"
        f"🛡️ API-Football dzienny budżet: "
        f"{usage['used']}/{API_DAILY_BUDGET}\n"
        f"⏱️ API odstęp: {API_MIN_INTERVAL:.1f}s\n"
        f"📅 Sezon: {CURRENT_SEASON}/{CURRENT_SEASON+1}\n"
        f"📡 Mecze live: TheSportsDB + Football-Data + API fallback\n"
        f"🌍 Strefa: {TZ}"
    )


def handle_update(u):
    msg = u.get("message") or {}
    text = (msg.get("text") or "").strip()
    chat_id = str((msg.get("chat") or {}).get("id", ""))

    if not text or not chat_id:
        return

    cmd = text.split()[0].split("@")[0].lower()

    try:
        if cmd == "/start":
            send(
                "🤖 Witaj w Master Of AI!\n\n"
                "/typy — dzisiejsze typy kombinowane AKO\n"
                "/wyniki — dzisiejsze mecze\n"
                "/statystyki — skuteczność zapisanych typów\n"
                "/status — status systemu\n"
                "/kontrola — natychmiastowa kontrola lepszego sygnału\n"
                "/diagnostyka — dlaczego sygnały są odrzucane\n"
                "/status — stan trybu UEFA i limitu dziennego\n"
                "/help — pomoc",
                chat_id,
            )

        elif cmd in ("/help", "/pomoc"):
            send(
                "📌 KOMENDY\n\n"
                "/typy — skanuje dzisiejsze mecze i buduje AKO\n"
                "/wyniki — pokazuje dostępne wyniki\n"
                "/statystyki — rozlicza zapisane typy\n"
                "/status — status źródeł i API\n"
                "/kontrola — sprawdza od razu, czy jest lepszy typ\n"
                "/diagnostyka — pokazuje najczęstsze powody odrzucenia",
                chat_id,
            )

        elif cmd == "/status":
            send(status_message(), chat_id)

        elif cmd == "/statystyki":
            send(evaluate_predictions(), chat_id)

        elif cmd == "/diagnostyka":
            send(diagnostics_message(), chat_id)

        elif cmd == "/rynki":
            send(
                "📌 RYNKI ANALIZOWANE PRZEZ MASTER OF AI\\n\\n"
                "1️⃣ 1X2 — gospodarz/remis/goście\\n"
                "🛡️ Handicap — m.in. -1.5, -0.5, +0.5, +1.5\\n"
                "⚽ Gole — Over/Under 0.5–4.5\\n"
                "🤝 BTTS — obie drużyny strzelą\\n"
                "1️⃣ 1. połowa — Over/Under\\n"
                "2️⃣ 2. połowa — Over/Under\\n"
                "🎯 Gole drużyny — Over 0.5/1.5\\n"
                "👤 Strzelcy — kandydaci, jeśli API dostarczy dane\\n\\n"
                "Prawdopodobieństwa rynków pochodzą z modelu. "
                "Kurs bukmachera nie jest prawdopodobieństwem AI.",
                chat_id,
            )

        elif cmd == "/wyniki":
            h = load_history()
            if h.empty:
                send("Brak danych w lokalnej bazie.", chat_id)
            else:
                today = now().date()
                x = h[
                    pd.to_datetime(h.date, utc=True).dt.date == today
                ].sort_values("date")

                if x.empty:
                    send("Brak zapisanych wyników na dziś.", chat_id)
                else:
                    lines = [
                        f"📅 WYNIKI — {today.strftime('%d.%m.%Y')}",
                        "",
                    ]
                    for _, r in x.iterrows():
                        lines.append(
                            f"{r.home} - {r.away} "
                            f"⚽ {int(r.hg)}:{int(r.ag)}"
                        )
                    send("\n".join(lines[:101]), chat_id)

        elif cmd == "/typy":
            send(
                "🎯 Master Of AI analizuje 2 wskazane mecze — EXACT DOUBLE INTELLIGENCE...",
                chat_id,
            )
            process_exact_watch(chat_id=chat_id, update=False)

        elif cmd == "/kontrola":
            process_hourly_signal(chat_id=chat_id, force_first=True)

        elif cmd == "/check":
            handle_check_command(send, chat_id)

        else:
            send("Nie znam tej komendy. Wpisz /help.", chat_id)

    except Exception as exc:
        log.exception("Błąd komendy")
        send(
            f"❌ Błąd: {exc}",
            chat_id,
        )


# ============================================================
# STARTUP VALIDATION
# ============================================================

def validate_config():
    """Validate configuration without making network calls."""
    if not TZ:
        raise RuntimeError("TIMEZONE nie może być puste.")
    if MAXM < 1:
        raise RuntimeError("MAX_MATCHES musi być >= 1.")
    if MINP < 0 or MINP > 1:
        raise RuntimeError("MIN_SCORE_PROB musi być w zakresie 0..1.")
    if not (0 < STRONG_SIGNAL_P < VERY_STRONG_SIGNAL_P < INCREDIBLE_SIGNAL_P <= 1):
        raise RuntimeError(
            "Progi exact-score muszą spełniać: mocny < bardzo mocny < niesamowicie mocny."
        )
    if API_DAILY_BUDGET < 0:
        raise RuntimeError("API_DAILY_BUDGET nie może być ujemny.")
    if API_MIN_INTERVAL < 0:
        raise RuntimeError("API_MIN_INTERVAL nie może być ujemny.")
    if APIFY_HISTORY_REFRESH_HOURS < 0:
        raise RuntimeError("APIFY_HISTORY_REFRESH_HOURS nie może być ujemne.")
    if APIFY_HISTORY_YEAR < 1900:
        raise RuntimeError("APIFY_HISTORY_YEAR jest nieprawidłowy.")
    if not 0 <= EXACT_SCORE_MIN_PROB <= 1:
        raise RuntimeError("EXACT_SCORE_MIN_PROB musi być w zakresie 0..1.")
    if not 0 <= EXACT_SCORE_MIN_AGREEMENT <= 1:
        raise RuntimeError("EXACT_SCORE_MIN_AGREEMENT musi być w zakresie 0..1.")
    if EXACT_SCORE_MIN_EDGE < 0:
        raise RuntimeError("EXACT_SCORE_MIN_EDGE nie może być ujemny.")
    if EXACT_SCORE_HISTORY_MIN < 0:
        raise RuntimeError("EXACT_SCORE_HISTORY_MIN nie może być ujemny.")
    if HISTORY_SEASONS < 1:
        raise RuntimeError("HISTORY_SEASONS musi być >= 1.")
    if MAX_DAILY_SIGNAL_UPDATES < 1:
        raise RuntimeError("MAX_DAILY_SIGNAL_UPDATES musi być >= 1.")
    if not AUTO_SEND_HOURS or any(h < 0 or h > 23 for h in AUTO_SEND_HOURS):
        raise RuntimeError("AUTO_SEND_HOURS musi zawierać godziny 0..23.")
    if MARKET_MIN_PROB <= 0 or MARKET_MIN_PROB > 1:
        raise RuntimeError("MARKET_MIN_PROB musi być w zakresie (0,1].")
    if MARKET_STRONG_PROB < MARKET_MIN_PROB or MARKET_STRONG_PROB > 1:
        raise RuntimeError("MARKET_STRONG_PROB musi być >= MARKET_MIN_PROB i <= 1.")


# ============================================================
# TELEGRAM / RENDER
# ============================================================

app = Flask(__name__)


@app.post("/telegram/webhook")
def telegram_webhook():
    update = request.get_json(silent=True) or {}
    threading.Thread(
        target=handle_update,
        args=(update,),
        daemon=True,
    ).start()
    return jsonify({"ok": True})


@app.get("/")
def health():
    return jsonify({
        "status": "ok",
        "service": "Master Of AI v7 UEFA FOCUS",
    })


@app.get("/health")
def health_check():
    return jsonify({
        "status": "healthy",
    })


def configure_telegram_webhook():
    public_url = os.getenv(
        "RENDER_EXTERNAL_URL",
        "",
    ).strip().rstrip("/")

    if not TG_TOKEN or not public_url:
        return False

    try:
        result = tg("setWebhook", {
            "url": public_url + "/telegram/webhook",
            "allowed_updates": json.dumps(["message"]),
            "drop_pending_updates": "false",
        })

        return bool(result.get("ok"))

    except Exception:
        log.exception("Nie udało się ustawić webhooka.")
        return False



def worker():
    watcher = threading.Thread(target=exact_watch_worker, name="exact-watch", daemon=True)
    watcher.start()
    scheduled_worker()


def make_exact_score_ako(matches):
    """Jeden kupon: dokładnie 2 mecze i dokładnie 1 wynik na każdy mecz."""
    candidates = []
    for match in matches:
        score = match.get("score")
        prob = match.get("score_prob", 0.0)

        if not score:
            for item in (match.get("top_scores") or []):
                if isinstance(item, dict):
                    score = item.get("score") or item.get("result")
                    prob = item.get("prob", item.get("probability", 0.0))
                    if score:
                        break

        if score:
            try:
                prob = float(prob or 0.0)
            except (TypeError, ValueError):
                prob = 0.0
            candidates.append((prob, match, score))

    candidates.sort(key=lambda x: x[0], reverse=True)
    if len(candidates) < 2:
        return None

    selected = candidates[:2]
    return {
        "matches": [x[1] for x in selected],
        "scores": [x[2] for x in selected],
        "probabilities": [x[0] for x in selected],
        "combined_probability": selected[0][0] * selected[1][0],
    }


def handle_check_command(send, chat_id):
    """Fast /check handler for projects using a custom dispatcher."""
    _fast_reply(send, chat_id, "⏱️ /check — sprawdzam ostatni stan…")
    try:
        payload = {
            "tracked_fixtures": _manual_exact_watch_fixtures().to_dict("records")
                if "_manual_exact_watch_fixtures" in globals() else [],
            "last_scan": _FAST_STATE.get("last_scan_time"),
        }
        changed, _ = _check_changes(payload)
        _fast_reply(
            send, chat_id,
            "🔄 ZMIANA WYKRYTA — stan danych/sygnałów różni się od poprzedniego sprawdzenia."
            if changed else
            "🟢 BRAK ZMIAN — nic nowego od poprzedniego /check."
        )
    except Exception as e:
        _fast_reply(send, chat_id, f"⚠️ /check: nie udało się odczytać stanu ({type(e).__name__}).")


def main():
    validate_config()

    if not TG_TOKEN:
        log.warning("Brak TELEGRAM_BOT_TOKEN.")

    if not API_KEY:
        log.warning(
            "Brak API_FOOTBALL_KEY — działa tryb bez awaryjnego API."
        )

    configure_telegram_webhook()

    threading.Thread(
        target=worker,
        daemon=True,
    ).start()

    port = int(os.getenv("PORT", "10000"))

    log.info(
        "Master Of AI v15 uruchomiony na porcie %s.",
        port,
    )

    app.run(
        host="0.0.0.0",
        port=port,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
