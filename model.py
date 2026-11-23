"""Dixon-Coles goal model fitted on football-data.co.uk results (no API key needed)."""
import csv, io, math, os, threading, time, logging, unicodedata, difflib
from datetime import datetime, date, timedelta
import numpy as np, httpx
from scipy.optimize import minimize
from scipy.stats import poisson, nbinom

log = logging.getLogger("matchiq.model")
FD_URL = "https://www.football-data.co.uk/mmz4281/{s}/{c}.csv"
XI = 0.0019          # time-decay per day
MIN_GAMES = 8
ADJUST = os.getenv("MODEL_ADJUST", "auto")      # auto = use the nudges only if the backtest says they help; 1 = force on; 0 = off
BACKTEST = os.getenv("MODEL_BACKTEST", "1") == "1"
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
                mp = None                         # de-margined closing odds, used to calibrate the model/market blend
                for cols in (("PSCH", "PSCD", "PSCA"), ("B365H", "B365D", "B365A"), ("AvgH", "AvgD", "AvgA")):
                    try:
                        o = [float(row[c]) for c in cols]
                        if min(o) > 1: inv = [1 / x for x in o]; s = sum(inv); mp = tuple(v / s for v in inv); break
                    except (KeyError, ValueError): continue
                rows.append((_date(row["Date"]), row["HomeTeam"], row["AwayTeam"], int(row["FTHG"]), int(row["FTAG"]), hc, ac, mp))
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
    engine = "Dixon-Coles"
    def __init__(self, code):
        self.code, self.fitted_at, self.teams, self.games, self.cs, self.hist, self.quality, self.use_adj = code, 0, [], {}, None, {}, None, False
        self.market_weight = None
        self.lock = threading.Lock()

    def ensure(self):
        with self.lock:
            if time.time() - self.fitted_at > REFIT_SECONDS: self._fit()

    def _fit(self, rows=None, today=None, full=True):
        today = today or date.today()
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
        self._build_hist(rows)
        if full:
            try: self._fit_corners(rows, today)
            except Exception as e: self.cs = None; log.warning("corner model failed: %s", e)
            if BACKTEST:
                try: self.quality = self._backtest(rows)
                except Exception as e: self.quality = None; log.warning("backtest failed: %s", e)
            q = self.quality
            helps = bool(q) and q["adjusted"]["brier_1x2"] < q["base"]["brier_1x2"] - 0.001 and q["adjusted"]["brier_over25"] <= q["base"]["brier_over25"] + 0.001
            self.use_adj = bool(ADJUST == "1" or (ADJUST == "auto" and helps))
            if self.quality is not None:
                self.quality["nudges_in_use"] = self.use_adj
                if self.quality.get("blend"): self.market_weight = self.quality["blend"]["market_weight"]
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

    def htft_prob(self, h, a, sel, when=None, share=0.45):
        """Halves treated as independent; 45% of goals assumed in the first half (a rough assumption)."""
        lh, la = self.lambdas(h, a, when)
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

    def _lam_ij(self, i, j):
        x, n = self.x, self.n; mu, hfa = x[2 * n], x[2 * n + 1]
        return math.exp(mu + hfa + x[i] - x[n + j]), math.exp(mu + x[j] - x[n + i])

    def _append_hist(self, r):
        d, h, a, hg, ag = r[:5]
        if h not in self.idx or a not in self.idx: return
        lh, la = self._lam_ij(self.idx[h], self.idx[a])
        self.hist.setdefault(h, []).append((d, a, hg, ag, lh, la)); self.hist.setdefault(a, []).append((d, h, ag, hg, la, lh))

    def _build_hist(self, rows):
        self.hist = {}
        for r in sorted(rows, key=lambda r: r[0]): self._append_hist(r)

    def _adjust(self, h, a, when, lh, la):
        """Small capped nudges: recent form (last 6), head-to-head (last 4), short rest. Only league games are known."""
        l0 = (lh, la); notes = []
        def fac(pairs, K, lo, hi):
            A = sum(p[0] for p in pairs); E = sum(p[1] for p in pairs)
            return min(max(((A + K) / (E + K)) ** 0.5, lo), hi)
        for team, side in ((h, 0), (a, 1)):
            rec = [m for m in self.hist.get(team, ()) if m[0] < when][-6:]
            if len(rec) >= 3:
                fa = fac([(m[2], m[4]) for m in rec], 4, .88, 1.12); fd = fac([(m[3], m[5]) for m in rec], 4, .88, 1.12)
                if side == 0: lh *= fa; la *= fd
                else: la *= fa; lh *= fd
        h2 = [m for m in self.hist.get(h, ()) if m[0] < when and m[1] == a][-4:]
        if len(h2) >= 2:
            lh *= fac([(m[2], m[4]) for m in h2], 8, .95, 1.05); la *= fac([(m[3], m[5]) for m in h2], 8, .95, 1.05)
        for team, side in ((h, 0), (a, 1)):
            rec = [m for m in self.hist.get(team, ()) if m[0] < when]
            if rec and (when - rec[-1][0]).days <= 3:
                if side == 0: lh *= .97
                else: la *= .97
                notes.append(f"{team} short rest")
        lh = min(max(lh, l0[0] * .85), l0[0] * 1.15); la = min(max(la, l0[1] * .85), l0[1] * 1.15)      # overall cap
        dl, da = lh / l0[0] - 1, la / l0[1] - 1
        if abs(dl) >= .02 or abs(da) >= .02: notes.insert(0, f"form/head-to-head/rest nudge: home xG {dl:+.0%}, away xG {da:+.0%}")
        return lh, la, notes

    def lambdas(self, h, a, when=None):
        lh, la = self._lam_ij(self.idx[h], self.idx[a])
        if when is not None and self.use_adj: lh, la, _ = self._adjust(h, a, when, lh, la)
        return lh, la

    def notes(self, h, a, when):
        if when is None or not self.use_adj: return []
        return self._adjust(h, a, when, *self._lam_ij(self.idx[h], self.idx[a]))[2]

    def _backtest(self, rows, days=70):
        """Out-of-sample check on the last `days`: model fitted before the cut-off, rolling history, with vs without nudges."""
        cut = date.today() - timedelta(days=days)
        train = [r for r in rows if r[0] < cut]; test = sorted((r for r in rows if r[0] >= cut), key=lambda r: r[0])
        if len(train) < 150 or len(test) < 20: return None
        m = LeagueModel(self.code); m._fit(train, today=cut, full=False); m.use_adj = True
        S = {k: dict(b=0.0, l=0.0, o=0.0) for k in ("base", "adjusted")}; n = 0; MP = []
        for r in test:
            d, h, a, hg, ag = r[:5]
            if h in m.idx and a in m.idx and min(m.games[h], m.games[a]) >= MIN_GAMES:
                out = 0 if hg > ag else 1 if hg == ag else 2; ov = 1.0 if hg + ag > 2.5 else 0.0
                for k, when in (("base", None), ("adjusted", d)):
                    g = m.grid(h, a, when); p = [np.tril(g, -1).sum(), np.trace(g), np.triu(g, 1).sum()]
                    po = g[np.add.outer(range(11), range(11)) > 2.5].sum()
                    S[k]["b"] += sum((p[i] - (i == out)) ** 2 for i in range(3)); S[k]["l"] -= math.log(max(p[out], 1e-9)); S[k]["o"] += (po - ov) ** 2
                    if k == "base" and len(r) > 7 and r[7]: MP.append((p, r[7], out))
                n += 1
            m._append_hist(r)
        if n < 20: return None
        blend = None
        if len(MP) >= 30:   # choose how much weight the market gets by out-of-sample log loss
            ll = lambda w: -sum(math.log(max((1 - w) * p[o] + w * q[o], 1e-9)) for p, q, o in MP) / len(MP)
            bw = min((x / 10 for x in range(11)), key=ll)
            blend = dict(market_weight=bw, matches=len(MP), logloss_model=round(ll(0), 4), logloss_market=round(ll(1), 4), logloss_blend=round(ll(bw), 4))
        return dict(blend=blend, matches=n, **{k: dict(brier_1x2=round(v["b"] / n, 4), logloss_1x2=round(v["l"] / n, 4), brier_over25=round(v["o"] / n, 4)) for k, v in S.items()})

    def grid(self, h, a, when=None, size=11):
        lh, la = self.lambdas(h, a, when); rho = self.x[-1]
        g = np.outer(poisson.pmf(range(size), lh), poisson.pmf(range(size), la))
        g[0, 0] *= 1 - lh * la * rho; g[0, 1] *= 1 + lh * rho; g[1, 0] *= 1 + la * rho; g[1, 1] *= 1 - rho
        return g / g.sum()

    def usable(self, h, a):
        return h in self.idx and a in self.idx and min(self.games[h], self.games[a]) >= MIN_GAMES

    def prob(self, h, a, market, sel, line=None, when=None):
        """Model probability or None if the market/teams are unsupported."""
        if not self.usable(h, a): return None
        g = self.grid(h, a, when); n = g.shape[0]
        if market == "h2h":
            return float({"home": np.tril(g, -1).sum(), "draw": np.trace(g), "away": np.triu(g, 1).sum()}[sel])
        if market == "totals" and line is not None:
            over = g[np.add.outer(range(n), range(n)) > line].sum()
            return float(over if sel == "over" else 1 - over)
        if market == "corners" and line is not None: return self.corners_prob(h, a, sel, line)
        if market == "halftime_fulltime": return self.htft_prob(h, a, sel, when)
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
    def __init__(self, codes):
        from elo import EloModel
        self.m = {k: EloModel() if c == "ELO" else LeagueModel(c) for k, c in codes.items()}
    def get(self, league):
        m = self.m[league]; m.ensure(); return m
