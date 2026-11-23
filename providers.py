"""Interchangeable odds providers. Normalised fixture:
{id, league, home, away, kickoff(datetime UTC), quotes:[{book,book_title,market,selection,line,price,updated}]}"""
import os, time, random, logging, hashlib, hmac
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
    "ucl": ("soccer_uefa_champs_league", "ELO", "UEFA Champions League"),
}

class ProviderError(Exception): pass

def _ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00"))

class OddsProvider(ABC):
    name, demo, meta = "base", False, {}
    def status(self): return dict(leagues={}, credits_remaining=None)
    def cached_fixtures(self, league): return self.fixtures(league)      # never spends credits on the real provider
    @abstractmethod
    def fixtures(self, league: str, force: bool = False) -> list[dict]: ...

class TheOddsApi(OddsProvider):
    name = "the-odds-api"
    def __init__(self, key, store):
        self.key, self.store = key, store; self.regions = os.getenv("ODDS_REGIONS", "eu,uk")
        self.snap_ttl = float(os.getenv("ODDS_SNAPSHOT_HOURS", 72)) * 3600
        self.autodetect = os.getenv("ODDS_AUTO_DETECT", "1") == "1"
        self.min_refresh = float(os.getenv("ODDS_AUTO_REFRESH_MIN_HOURS", 12)) * 3600
        self.detect_every = float(os.getenv("ODDS_DETECT_MINUTES", 60)) * 60
        self.last_check, self.meta, self.fail_until = {}, {}, {}
        self.max_age = float(os.getenv("MAX_ODDS_AGE_HOURS", 6)) * 3600
        self.extra = [m for m in os.getenv("ODDS_EXTRA_MARKETS", "btts,double_chance,draw_no_bet,alternate_totals,alternate_spreads,alternate_totals_corners,halftime_fulltime").split(",") if m]
        self.extra_regions = os.getenv("ODDS_EXTRA_REGIONS", "uk")
        self.extra_days = int(os.getenv("ODDS_EXTRA_DAYS", 3))
        self.extra_ttl = float(os.getenv("ODDS_EXTRA_CACHE_MINUTES", 360)) * 60
        self.xcache, self.remaining = {}, None

    def _get(self, url, params):
        r = httpx.get(url, timeout=30, params={"apiKey": self.key, "oddsFormat": "decimal", **params})
        self.remaining = r.headers.get("x-requests-remaining", self.remaining)
        if r.status_code == 401:
            try: code = r.json().get("error_code", "")
            except Exception: code = ""
            raise ProviderError("Odds API credits used up (resets next billing period)" if code == "OUT_OF_USAGE_CREDITS" else "Odds API key rejected: check ODDS_API_KEY, or your credits may be used up")
        if r.status_code == 429: raise ProviderError("Odds API rate/quota limit reached")
        return r

    def _quotes(self, ev, now):
        quotes, H, A = [], ev["home_team"], ev["away_team"]
        for b in ev.get("bookmakers", []):
            for m in b.get("markets", []):
                upd = _ts(m.get("last_update") or b["last_update"])
                if (now - upd).total_seconds() > self.max_age: continue   # outdated price
                mk = {"alternate_totals": "totals", "alternate_spreads": "spreads", "spreads": "spreads",
                      "alternate_totals_corners": "corners"}.get(m["key"], m["key"])
                for o in m["outcomes"]:
                    if not o.get("price") or o["price"] <= 1.0: continue   # suspended/invalid
                    n, sel, line = o["name"], None, None
                    if mk == "h2h": sel = "draw" if n == "Draw" else "home" if n == H else "away"
                    elif mk in ("totals", "corners"): sel, line = n.lower(), o.get("point")
                    elif mk == "spreads" and o.get("point") is not None:
                        sel = "home" if n == H else "away" if n == A else None
                        line = o["point"] if sel == "home" else -o["point"]
                        x = round(abs(line) * 2)
                        if x % 2 == 0 or abs(abs(line) * 2 - x) > 1e-9: sel = None      # half lines only
                    elif mk == "halftime_fulltime":
                        pts = [s.strip() for s in n.replace(" / ", "/").split("/")]
                        mp = lambda s: "home" if s == H or s == "1" else "away" if s == A or s == "2" else "draw" if s.lower() in ("draw", "tie", "x") else None
                        sel = "/".join(mp(s) for s in pts) if len(pts) == 2 and all(mp(s) for s in pts) else None
                    elif mk == "btts": sel = n.lower() if n.lower() in ("yes", "no") else None
                    elif mk == "draw_no_bet": sel = "home" if n == H else "away" if n == A else None
                    elif mk == "double_chance":
                        d, h, a = "draw" in n.lower(), H in n, A in n
                        sel = "1x" if d and h else "x2" if d and a else "12" if h and a else None
                    if sel is None or (mk in ("totals", "corners") and line is None): continue   # unparseable: skip, never guess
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

    def _upcoming(self, fx, now): return [f for f in fx if f["kickoff"] > now]

    def _has_new_events(self, league, fx, fetched, now):
        """Free events endpoint: spot matches added since the snapshot. Disabled itself if it ever costs credits."""
        if not self.autodetect or (now - fetched).total_seconds() < self.min_refresh: return False
        if time.time() - self.last_check.get(league, 0) < self.detect_every: return False
        self.last_check[league] = time.time()
        try: r = self._get(f"https://api.the-odds-api.com/v4/sports/{LEAGUES[league][0]}/events", {})
        except ProviderError: return False
        if r.status_code >= 400: return False
        used = r.headers.get("x-requests-last")
        if used not in (None, "0"):
            self.autodetect = False; log.warning("events endpoint cost credits (%s): auto-detect disabled", used); return False
        known, horizon = {f["id"] for f in fx}, now + timedelta(seconds=self.snap_ttl)
        new = [e for e in r.json() if e["id"] not in known and now < _ts(e["commence_time"]) < horizon]
        if new: log.info("%s: %d new events, refreshing", league, len(new))
        return bool(new)

    def _fetch(self, league, force, now):
        sport = LEAGUES[league][0]
        r = self._get(f"https://api.the-odds-api.com/v4/sports/{sport}/odds", {"regions": self.regions, "markets": "h2h,totals"})
        if r.status_code >= 400: raise ProviderError(f"Odds API error {r.status_code}")
        log.info("odds %s fetched, credits remaining %s", league, self.remaining)
        out, events = [], r.json()
        near = sum(1 for ev in events if now < _ts(ev["commence_time"]) and (_ts(ev["commence_time"]) - now).days < self.extra_days)
        cost = near * len(self.extra) * max(1, len(self.extra_regions.split(",")))
        try_extras = bool(self.extra)
        try:
            if try_extras and self.remaining is not None and int(self.remaining) < cost + 5:
                try_extras = False; log.warning("%s: %s credits left, extras need about %d: skipping extra markets", league, self.remaining, cost)
        except ValueError: pass
        for ev in events:
            ko = _ts(ev["commence_time"])
            if ko <= now: continue            # never treat started/completed games as upcoming
            fx = dict(id=ev["id"], league=league, home=ev["home_team"], away=ev["away_team"], kickoff=ko, quotes=self._quotes(ev, now))
            ex = []
            if try_extras:
                try: ex = self._extras(sport, fx, now, force)
                except ProviderError as e: try_extras = False; log.warning("%s: extras stopped (%s); keeping main odds", league, e)
            seen, uq = set(), []
            for q in fx["quotes"] + ex:      # drop duplicates (main + alternate lines)
                k = (q["book"], q["market"], q["selection"], q["line"])
                if k not in seen: seen.add(k); uq.append(q)
            fx["quotes"] = uq
            out.append(fx)
        return out

    def fixtures(self, league, force=False):
        now = datetime.now(timezone.utc); snap = self.store.get_snapshot(league)
        if snap and not force:
            fetched, fx = snap
            if (now - fetched).total_seconds() < self.snap_ttl and not self._has_new_events(league, fx, fetched, now):
                self.meta[league] = dict(fetched_at=fetched.isoformat(), stale=False)
                return self._upcoming(fx, now)
        if not snap and time.time() < self.fail_until.get(league, 0):
            raise ProviderError("Odds for this league could not be fetched a moment ago; retrying shortly")
        try: out = self._fetch(league, force, now)
        except ProviderError as e:
            if not snap: self.fail_until[league] = time.time() + 600      # stop retrying (and spending credits) for 10 minutes
            if snap and not force:       # credits gone or API down: reuse saved odds, clearly flagged
                log.warning("%s: %s; using saved odds", league, e)
                self.meta[league] = dict(fetched_at=snap[0].isoformat(), stale=True)
                return self._upcoming(snap[1], now)
            raise
        self.store.put_snapshot(league, out); self.meta[league] = dict(fetched_at=now.isoformat(), stale=False)
        return out

    def cached_fixtures(self, league):
        snap = self.store.get_snapshot(league); now = datetime.now(timezone.utc)
        return self._upcoming(snap[1], now) if snap else []

    def refresh_all(self):
        errs = {}
        for l in LEAGUES:
            try: self.fixtures(l, force=True)
            except ProviderError as e: errs[l] = str(e)
        return errs

    def status(self):
        out = {}
        for l in LEAGUES:
            s = self.store.get_snapshot(l); out[l] = dict(fetched_at=s[0].isoformat(), events=len(s[1]), markets={mk: sum(1 for f in s[1] for q in f["quotes"] if q["market"] == mk) for mk in sorted({q["market"] for f in s[1] for q in f["quotes"]})}) if s else None
        return dict(leagues=out, credits_remaining=self.remaining)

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

def make_provider(models, store):
    key = os.getenv("ODDS_API_KEY", "").strip()
    return TheOddsApi(key, store) if key else DemoProvider(models)
