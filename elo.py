"""Champions League model: cross-league club ratings from ClubElo (api.clubelo.com), turned into goal expectations."""
import csv, io, math, os, time, logging, unicodedata, difflib
from datetime import date
import numpy as np, httpx
from scipy.stats import poisson
from model import LeagueModel

log = logging.getLogger("matchiq.elo")
HFA = float(os.getenv("ELO_HOME_ADV", 70))              # home advantage in Elo points
TOTAL = float(os.getenv("UCL_TOTAL_GOALS", 2.85))       # typical goals per Champions League match
REFRESH = 12 * 3600
DROP = ("fc", "cf", "ac", "sc", "fk", "sv", "afc", "vfb", "as", "club", "de", "the", "1")
ALIAS = {"paris saint germain": "parissg", "inter milan": "inter", "atletico madrid": "atletico", "sporting cp": "sporting",
         "psv eindhoven": "psv", "olympiakos piraeus": "olympiacos", "slavia praha": "slaviaprague", "bayern munich": "bayern",
         "borussia dortmund": "dortmund", "bayer leverkusen": "leverkusen", "manchester city": "mancity", "manchester united": "manunited",
         "newcastle united": "newcastle", "tottenham hotspur": "tottenham", "union saint gilloise": "unionsg", "fc copenhagen": "kobenhavn"}

def _key(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = "".join(c if c.isalnum() or c == " " else " " for c in s)
    return "".join(w for w in s.split() if w not in DROP)

class _Games(dict):
    def __missing__(self, k): return 20      # fixed data-quality score: cross-league ratings cap confidence at Medium

class EloModel(LeagueModel):
    engine = "ClubElo rating"
    def __init__(self):
        super().__init__("ELO"); self.ratings, self.names, self.unmatched, self.cache = {}, {}, set(), {}
        self.games = _Games(); self.quality = None; self.last_try = 0

    def ensure(self):
        with self.lock:
            if time.time() - self.fitted_at < REFRESH: return
            if not self.ratings and time.time() - self.last_try < 600: return      # back off for 10 minutes after a failure
            self.last_try = time.time(); err = None
            try:
                r = None
                for scheme in ("https", "http"):       # follow redirects; fall back if one scheme is refused
                    try:
                        r = httpx.get(f"{scheme}://api.clubelo.com/{date.today().isoformat()}", timeout=10, follow_redirects=True,
                                      headers={"User-Agent": "Mozilla/5.0 (FOLEX MATCHIQ)"}); r.raise_for_status(); break
                    except Exception as ex: err = (err + " | " if err else "") + f"{scheme}: {str(ex)[:90]}"; r = None
                if r is None: raise RuntimeError(err)
                err = None
                rat, names = {}, {}
                for row in csv.DictReader(io.StringIO(r.text)):
                    try: rat[_key(row["Club"])] = float(row["Elo"]); names[_key(row["Club"])] = row["Club"]
                    except (KeyError, ValueError): continue
                if len(rat) > 100: self.ratings, self.names, self.cache, self.fitted_at = rat, names, {}, time.time()
                log.info("ClubElo ratings loaded: %d clubs", len(rat))
            except Exception as ex: err = str(ex); log.warning("ClubElo fetch failed: %s", ex)
            self.teams = sorted(self.names.values())
            if len(self.ratings) <= 100 and err is None: err = "ClubElo returned too few clubs"
            self.quality = dict(source="ClubElo", clubs=len(self.ratings), unmatched_names=sorted(self.unmatched), backtested=False, last_error=err)

    def resolve(self, name):
        k = _key(name); R = self.ratings
        if not R: return None
        if k in R: return k
        a = ALIAS.get(" ".join(name.lower().split()))
        if a and a in R: return a
        m = difflib.get_close_matches(k, R, n=1, cutoff=0.85)
        if m: return m[0]
        cont = [c for c in R if len(min(c, k, key=len)) >= 5 and (c in k or k in c)]
        if cont: return min(cont, key=lambda c: abs(len(c) - len(k)))
        self.unmatched.add(name); return None

    def usable(self, h, a): return h in self.ratings and a in self.ratings

    def lambdas(self, h, a, when=None):
        if (h, a) in self.cache: return self.cache[(h, a)]
        d = self.ratings[h] - self.ratings[a] + HFA; target = 1 / (10 ** (-d / 400) + 1)
        def split(k): e = math.exp(k); return TOTAL * e / (e + 1 / e), TOTAL / e / (e + 1 / e)
        def score(k):
            lh, la = split(k); g = np.outer(poisson.pmf(range(11), lh), poisson.pmf(range(11), la))
            return np.tril(g, -1).sum() + .5 * np.trace(g)
        lo, hi = -3.0, 3.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if score(mid) < target: lo = mid
            else: hi = mid
        self.cache[(h, a)] = split((lo + hi) / 2); return self.cache[(h, a)]

    def grid(self, h, a, when=None, size=11):
        lh, la = self.lambdas(h, a); rho = -0.05
        g = np.outer(poisson.pmf(range(size), lh), poisson.pmf(range(size), la))
        g[0, 0] *= 1 - lh * la * rho; g[0, 1] *= 1 + lh * rho; g[1, 0] *= 1 + la * rho; g[1, 1] *= 1 - rho
        return g / g.sum()

    def notes(self, h, a, when): return ["Elo-based cross-league rating; not backtested here"]
