"""Dixon-Coles goal model fitted on football-data.co.uk results (no API key needed)."""
import csv, io, math, threading, time, logging, unicodedata, difflib
from datetime import datetime, date
import numpy as np, httpx
from scipy.optimize import minimize
from scipy.stats import poisson, nbinom

log = logging.getLogger("matchiq.model")
FD_URL = "https://www.football-data.co.uk/mmz4281/{s}/{c}.csv"
XI = 0.0019          # time-decay per day
MIN_GAMES = 8
REFIT_SECONDS = 12 * 3600
ALIASES = {
 "manchester united": "Man United", "manchester city": "Man City", "nottingham forest": "Nott'm Forest",
 "newcastle united": "Newcastle", "tottenham hotspur": "Tottenham", "wolverhampton wanderers": "Wolves",
 "brighton and hove albion": "Brighton", "west ham united": "West Ham", "leeds united": "Leeds",
 "leicester city": "Leicester", "atletico madrid": "Ath Madrid", "athletic bilbao": "Ath Bilbao",
 "real betis": "Betis", "real sociedad": "Sociedad", "rayo vallecano": "Vallecano", "espanyol": "Espanol",
 "celta vigo": "Celta", "inter milan": "Inter", "ac milan": "Milan", "borussia monchengladbach": "M'gladbach",
 "eintracht frankfurt": "Ein Frankfurt", "bayer leverkusen": "Leverkusen", "borussia dortmund": "Dortmund",
 "paris saint germain": "Paris SG", "saint etienne": "St Etienne", "olympique marseille": "Marseille",
 "olympique lyonnais": "Lyon", "as monaco": "Monaco", "fc st pauli": "St Pauli", "1 fc koln": "FC Koln",
 "fc koln": "FC Koln", "1 fc union berlin": "Union Berlin", "fsv mainz 05": "Mainz", "1 fc heidenheim": "Heidenheim",
 "tsg hoffenheim": "Hoffenheim", "vfl wolfsburg": "Wolfsburg", "vfb stuttgart": "Stuttgart", "sc freiburg": "Freiburg",
}

def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join("".join(ch if ch.isalnum() or ch == " " else " " for ch in s).split())

def _date(s):
    for f in ("%d/%m/%Y", "%d/%m/%y"):
        try: return datetime.strptime(s, f).date()
        except ValueError: pass
    raise ValueError(s)

def _load(code, today):
    s0 = today.year if today.month >= 7 else today.year - 1
    rows = []
    for s in (s0 - 1, s0):
        tag = f"{s % 100:02d}{(s + 1) % 100:02d}"
        try:
            r = httpx.get(FD_URL.format(s=tag, c=code), timeout=30, follow_redirects=True); r.raise_for_status()
        except Exception as e:
            log.warning("results fetch failed %s %s: %s", code, tag, e); continue
        for row in csv.DictReader(io.StringIO(r.content.decode("utf-8-sig", errors="ignore"))):
            try:
                try: hc, ac = int(row["HC"]), int(row["AC"])
                except (KeyError, ValueError): hc = ac = None
                rows.append((_date(row["Date"]), row["HomeTeam"], row["AwayTeam"], int(row["FTHG"]), int(row["FTAG"]), hc, ac))
            except (KeyError, ValueError): continue
    return rows

def _nll(x, hi, ai, hg, ag, w, n):
    att, de = x[:n], x[n:2 * n]; mu, hfa, rho = x[2 * n:]
    lh = np.exp(mu + hfa + att[hi] - de[ai]); la = np.exp(mu + att[ai] - de[hi])
    tau = np.ones_like(lh)
    m = (hg == 0) & (ag == 0); tau[m] = 1 - lh[m] * la[m] * rho
    m = (hg == 0) & (ag == 1); tau[m] = 1 + lh[m] * rho
    m = (hg == 1) & (ag == 0); tau[m] = 1 + la[m] * rho
    m = (hg == 1) & (ag == 1); tau[m] = 1 - rho
    ll = w * (np.log(np.clip(tau, 1e-6, None)) + poisson.logpmf(hg, lh) + poisson.logpmf(ag, la))
    return -ll.sum() + 0.05 * (att @ att + de @ de)

class LeagueModel:
    def __init__(self, code):
        self.code, self.fitted_at, self.teams, self.games, self.cs = code, 0, [], {}, None
        self.lock = threading.Lock()

    def ensure(self):
        with self.lock:
            if time.time() - self.fitted_at > REFIT_SECONDS: self._fit()

    def _fit(self, rows=None):
        today = date.today()
        rows = rows if rows is not None else _load(self.code, today)
        if len(rows) < 100: log.warning("%s: only %d results, model disabled", self.code, len(rows)); return
        teams = sorted({r[1] for r in rows} | {r[2] for r in rows}); idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
        hi = np.array([idx[r[1]] for r in rows]); ai = np.array([idx[r[2]] for r in rows])
        hg = np.array([r[3] for r in rows]); ag = np.array([r[4] for r in rows])
        w = np.exp(-XI * np.array([(today - r[0]).days for r in rows]).clip(0))
        x0 = np.concatenate([np.zeros(2 * n), [0.2, 0.25, -0.05]])
        bounds = [(None, None)] * (2 * n) + [(None, None), (None, None), (-0.3, 0.3)]
        res = minimize(_nll, x0, args=(hi, ai, hg, ag, w, n), method="L-BFGS-B", bounds=bounds)
        self.x, self.n, self.idx, self.teams = res.x, n, idx, teams
        self.games = {t: int(((hi == i) | (ai == i)).sum()) for t, i in idx.items()}
        try: self._fit_corners(rows, today)
        except Exception as e: self.cs = None; log.warning("corner model failed: %s", e)
        self.fitted_at = time.time(); log.info("fitted %s: %d matches, %d teams", self.code, len(rows), n)

    def _fit_corners(self, rows, today):
        """Team corner rates (shrunk to league mean) + negative-binomial total corners."""
        rr = [r for r in rows if len(r) > 6 and r[5] is not None]; self.cs = None
        if len(rr) < 100: return
        w = np.array([math.exp(-XI * max((today - r[0]).days, 0)) for r in rr])
        hc = np.array([r[5] for r in rr], float); ac = np.array([r[6] for r in rr], float)
        mh, ma = (w * hc).sum() / w.sum(), (w * ac).sum() / w.sum(); avg = (mh + ma) / 2
        tot = hc + ac; mu = (w * tot).sum() / w.sum(); var = (w * (tot - mu) ** 2).sum() / w.sum()
        r = mu * mu / (var - mu) if var > mu * 1.01 else 500.0
        st, K = {}, 6.0
        for t in {x[1] for x in rr} | {x[2] for x in rr}:
            f = a = n = 0.0
            for wi, x in zip(w, rr):
                if x[1] == t: f += wi * x[5]; a += wi * x[6]; n += wi
                elif x[2] == t: f += wi * x[6]; a += wi * x[5]; n += wi
            st[t] = ((f + K * avg) / (n + K) / avg, (a + K * avg) / (n + K) / avg, n)
        self.cs = dict(mh=mh, ma=ma, r=min(max(r, 2.0), 500.0), st=st)

    def corners_prob(self, h, a, sel, line):
        cs = self.cs
        if not cs or h not in cs["st"] or a not in cs["st"]: return None
        sh, sa = cs["st"][h], cs["st"][a]
        if min(sh[2], sa[2]) < MIN_GAMES: return None
        mu = cs["mh"] * sh[0] * sa[1] + cs["ma"] * sa[0] * sh[1]; r = cs["r"]
        over = 1 - nbinom.cdf(math.floor(line), r, r / (r + mu))
        return float(over if sel == "over" else 1 - over)

    def htft_prob(self, h, a, sel, share=0.45):
        """Halves treated as independent; 45% of goals assumed in the first half (a rough assumption)."""
        lh, la = self.lambdas(h, a)
        def diff(l1, l2):
            g = np.outer(poisson.pmf(range(11), l1), poisson.pmf(range(11), l2)); d = {}
            for i in range(11):
                for j in range(11): d[i - j] = d.get(i - j, 0) + g[i, j]
            return d
        d1, d2 = diff(lh * share, la * share), diff(lh * (1 - share), la * (1 - share))
        res = lambda k: "home" if k > 0 else "away" if k < 0 else "draw"
        x, y = sel.split("/")
        return float(sum(p1 * p2 for k, p1 in d1.items() if res(k) == x for q, p2 in d2.items() if res(k + q) == y))

    def resolve(self, name):
        if not self.teams: return None
        k = norm(name); cand = ALIASES.get(k)
        if cand in self.idx: return cand
        by = {norm(t): t for t in self.teams}
        if k in by: return by[k]
        m = difflib.get_close_matches(k, by, n=1, cutoff=0.62)
        return by[m[0]] if m else None

    def lambdas(self, h, a):
        i, j = self.idx[h], self.idx[a]; x, n = self.x, self.n
        mu, hfa = x[2 * n], x[2 * n + 1]
        return math.exp(mu + hfa + x[i] - x[n + j]), math.exp(mu + x[j] - x[n + i])

    def grid(self, h, a, size=11):
        lh, la = self.lambdas(h, a); rho = self.x[-1]
        g = np.outer(poisson.pmf(range(size), lh), poisson.pmf(range(size), la))
        g[0, 0] *= 1 - lh * la * rho; g[0, 1] *= 1 + lh * rho; g[1, 0] *= 1 + la * rho; g[1, 1] *= 1 - rho
        return g / g.sum()

    def usable(self, h, a):
        return h in self.idx and a in self.idx and min(self.games[h], self.games[a]) >= MIN_GAMES

    def prob(self, h, a, market, sel, line=None):
        """Model probability or None if the market/teams are unsupported."""
        if not self.usable(h, a): return None
        g = self.grid(h, a); n = g.shape[0]
        if market == "h2h":
            return float({"home": np.tril(g, -1).sum(), "draw": np.trace(g), "away": np.triu(g, 1).sum()}[sel])
        if market == "totals" and line is not None:
            over = g[np.add.outer(range(n), range(n)) > line].sum()
            return float(over if sel == "over" else 1 - over)
        if market == "corners" and line is not None: return self.corners_prob(h, a, sel, line)
        if market == "halftime_fulltime": return self.htft_prob(h, a, sel)
        if market == "spreads" and line is not None:      # line is from the home side, half lines only
            d = np.subtract.outer(range(n), range(n)); return float(g[d + line > 0].sum() if sel == "home" else g[d + line < 0].sum())
        ph, pd, pa = np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()
        if market == "btts":
            y = float(g[1:, 1:].sum()); return y if sel == "yes" else 1 - y
        if market == "double_chance":
            return float({"1x": ph + pd, "x2": pd + pa, "12": ph + pa}[sel])
        if market == "draw_no_bet":
            return float(ph / (ph + pa) if sel == "home" else pa / (ph + pa))
        return None

class Models:
    def __init__(self, codes): self.m = {k: LeagueModel(c) for k, c in codes.items()}
    def get(self, league):
        m = self.m[league]; m.ensure(); return m
