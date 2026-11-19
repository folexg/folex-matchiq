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
        self.extra = [m for m in os.getenv("ODDS_EXTRA_MARKETS", "btts,double_chance,draw_no_bet").split(",") if m]
        self.extra_regions = os.getenv("ODDS_EXTRA_REGIONS", "uk")
        self.extra_days = int(os.getenv("ODDS_EXTRA_DAYS", 3))
        self.extra_ttl = float(os.getenv("ODDS_EXTRA_CACHE_MINUTES", 360)) * 60
        self.cache, self.xcache, self.remaining = {}, {}, None

    def _get(self, url, params):
        r = httpx.get(url, timeout=30, params={"apiKey": self.key, "oddsFormat": "decimal", **params})
        self.remaining = r.headers.get("x-requests-remaining", self.remaining)
        if r.status_code == 401: raise ProviderError("Odds API key rejected")
        if r.status_code == 429: raise ProviderError("Odds API rate/quota limit reached")
        return r

    def _quotes(self, ev, now):
        quotes, H, A = [], ev["home_team"], ev["away_team"]
        for b in ev.get("bookmakers", []):
            for m in b.get("markets", []):
                upd = _ts(m.get("last_update") or b["last_update"])
                if (now - upd).total_seconds() > self.max_age: continue   # outdated price
                mk = m["key"]
                for o in m["outcomes"]:
                    if not o.get("price") or o["price"] <= 1.0: continue   # suspended/invalid
                    n, sel, line = o["name"], None, None
                    if mk == "h2h": sel = "draw" if n == "Draw" else "home" if n == H else "away"
                    elif mk == "totals": sel, line = n.lower(), o.get("point")
                    elif mk == "btts": sel = n.lower() if n.lower() in ("yes", "no") else None
                    elif mk == "draw_no_bet": sel = "home" if n == H else "away" if n == A else None
                    elif mk == "double_chance":
                        d, h, a = "draw" in n.lower(), H in n, A in n
                        sel = "1x" if d and h else "x2" if d and a else "12" if h and a else None
                    if sel is None or (mk == "totals" and line is None): continue   # unparseable: skip, never guess
                    quotes.append(dict(book=b["key"], book_title=b["title"], market=mk, selection=sel, line=line,
                                       price=float(o["price"]), updated=upd.isoformat()))
        return quotes

    def _extras(self, sport, fx, now, force):
        if not self.extra or (fx["kickoff"] - now).days >= self.extra_days: return []
        hit = self.xcache.get(fx["id"])
        if hit and not force and time.time() - hit[0] < self.extra_ttl: return hit[1]
        r = self._get(f"https://api.the-odds-api.com/v4/sports/{sport}/events/{fx['id']}/odds",
                      {"regions": self.extra_regions, "markets": ",".join(self.extra)})
        if r.status_code >= 400: log.warning("extra markets %s: HTTP %s", fx["id"], r.status_code); return []
        ev = r.json(); ev.setdefault("home_team", fx["home"]); ev.setdefault("away_team", fx["away"])
        q = self._quotes(ev, now); self.xcache[fx["id"]] = (time.time(), q); return q

    def fixtures(self, league, force=False):
        hit = self.cache.get(league)
        if hit and not force and time.time() - hit[0] < self.ttl: return hit[1]
        sport = LEAGUES[league][0]
        r = self._get(f"https://api.the-odds-api.com/v4/sports/{sport}/odds", {"regions": self.regions, "markets": "h2h,totals"})
        if r.status_code >= 400: raise ProviderError(f"Odds API error {r.status_code}")
        log.info("odds %s fetched, credits remaining %s", league, self.remaining)
        out, now = [], datetime.now(timezone.utc)
        for ev in r.json():
            ko = _ts(ev["commence_time"])
            if ko <= now: continue            # never treat started/completed games as upcoming
            fx = dict(id=ev["id"], league=league, home=ev["home_team"], away=ev["away_team"], kickoff=ko, quotes=self._quotes(ev, now))
            fx["quotes"] += self._extras(sport, fx, now, force)
            out.append(fx)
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
