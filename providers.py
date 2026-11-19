"""Interchangeable odds providers. Normalised fixture:
{id, league, home, away, kickoff(datetime UTC), quotes:[{book,book_title,market,selection,line,price,updated}]}"""
import os, time, random, logging, hashlib
from abc import ABC, abstractmethod
from datetime import datetime, timezone, timedelta
import httpx

log = logging.getLogger("matchiq.odds")
LEAGUES = {  # key: (The Odds API sport key, football-data code, label)
    "epl": ("soccer_epl", "E0", "English Premier League"),
    "laliga": ("soccer_spain_la_liga", "SP1", "Spanish La Liga"),
    "seriea": ("soccer_italy_serie_a", "I1", "Italian Serie A"),
    "bundesliga": ("soccer_germany_bundesliga", "D1", "German Bundesliga"),
    "ligue1": ("soccer_france_ligue_one", "F1", "French Ligue 1"),
}

class ProviderError(Exception): pass

def _ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00"))

class OddsProvider(ABC):
    name, demo = "base", False
    @abstractmethod
    def fixtures(self, league: str, force: bool = False) -> list[dict]: ...

class TheOddsApi(OddsProvider):
    name = "the-odds-api"
    def __init__(self, key):
        self.key = key; self.regions = os.getenv("ODDS_REGIONS", "eu,uk")
        self.ttl = float(os.getenv("ODDS_CACHE_MINUTES", 30)) * 60
        self.max_age = float(os.getenv("MAX_ODDS_AGE_HOURS", 6)) * 3600
        self.cache, self.remaining = {}, None

    def fixtures(self, league, force=False):
        hit = self.cache.get(league)
        if hit and not force and time.time() - hit[0] < self.ttl: return hit[1]
        sport = LEAGUES[league][0]
        r = httpx.get(f"https://api.the-odds-api.com/v4/sports/{sport}/odds", timeout=30, params={
            "apiKey": self.key, "regions": self.regions, "markets": "h2h,totals", "oddsFormat": "decimal"})
        self.remaining = r.headers.get("x-requests-remaining")
        if r.status_code == 401: raise ProviderError("Odds API key rejected")
        if r.status_code == 429: raise ProviderError("Odds API rate/quota limit reached")
        if r.status_code >= 400: raise ProviderError(f"Odds API error {r.status_code}")
        log.info("odds %s fetched, credits remaining %s", league, self.remaining)
        out, now = [], datetime.now(timezone.utc)
        for ev in r.json():
            ko = _ts(ev["commence_time"])
            if ko <= now: continue            # never treat started/completed games as upcoming
            quotes = []
            for b in ev.get("bookmakers", []):
                for m in b.get("markets", []):
                    upd = _ts(m.get("last_update") or b["last_update"])
                    if (now - upd).total_seconds() > self.max_age: continue   # outdated price
                    for o in m["outcomes"]:
                        if not o.get("price") or o["price"] <= 1.0: continue   # suspended/invalid
                        if m["key"] == "h2h":
                            sel = "draw" if o["name"] == "Draw" else "home" if o["name"] == ev["home_team"] else "away"
                            line = None
                        elif m["key"] == "totals":
                            sel, line = o["name"].lower(), o.get("point")
                        else: continue
                        quotes.append(dict(book=b["key"], book_title=b["title"], market=m["key"], selection=sel,
                                           line=line, price=float(o["price"]), updated=upd.isoformat()))
            out.append(dict(id=ev["id"], league=league, home=ev["home_team"], away=ev["away_team"], kickoff=ko, quotes=quotes))
        self.cache[league] = (time.time(), out)
        return out

class DemoProvider(OddsProvider):
    """CLEARLY LABELLED synthetic fixtures/odds for UI testing only. Never real data."""
    name, demo = "DEMO (synthetic)", True
    def __init__(self, models): self.models = models
    def fixtures(self, league, force=False):
        m = self.models.get(league)
        if not m.teams: return []
        base = datetime.now(timezone.utc).replace(hour=15, minute=0, second=0, microsecond=0)
        t, out = m.teams, []
        for i in range(0, len(t) - 1, 2):
            ko = base + timedelta(days=1 + (i // 2) // 3)
            rnd = random.Random(hashlib.md5(f"{league}{t[i]}{t[i+1]}".encode()).hexdigest())
            q = []
            def add(mk, sel, line, p):
                q.append(dict(book="demo", book_title="Demo Book", market=mk, selection=sel, line=line,
                              price=round(max(1.02, 1 / (p * 1.06) * rnd.uniform(.97, 1.04)), 2),
                              updated=datetime.now(timezone.utc).isoformat()))
            for s in ("home", "draw", "away"): add("h2h", s, None, m.prob(t[i], t[i+1], "h2h", s) or .33)
            for s in ("over", "under"): add("totals", s, 2.5, m.prob(t[i], t[i+1], "totals", s, 2.5) or .5)
            out.append(dict(id=f"demo-{league}-{i}", league=league, home=t[i], away=t[i+1], kickoff=ko, quotes=q))
        return out

def make_provider(models):
    key = os.getenv("ODDS_API_KEY", "").strip()
    return TheOddsApi(key) if key else DemoProvider(models)
