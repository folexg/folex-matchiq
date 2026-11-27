import math, os
from collections import defaultdict
from datetime import datetime, timezone, timedelta, date
from providers import LEAGUES, ProviderError

CUP_LEAGUES = {x for x in os.getenv("CUP_LEAGUES", "").split(",") if x}      # league keys treated as domestic-cup style (no 1X2 / Unders)
MIN_ODDS = float(os.getenv("MIN_ODDS", 1.14))        # no leg below this price (override per request via min_odds)
AGREE = os.getenv("REQUIRE_MODEL_AGREE", "1") == "1"       # model AND market must each reach the minimum probability
MAX_GAP = float(os.getenv("MAX_MODEL_GAP", 0.20))     # skip a pick when model and market differ by more than this: the model is unreliable there
MAX_LEGS = int(os.getenv("MAX_LEGS", 100))      # no user-facing leg limit; the odds target bounds the slip
MARKET_ONLY = os.getenv("MARKET_ONLY_FALLBACK", "1") == "1"      # leagues/teams without a rating model use market-implied probability only
DEFAULT_W = float(os.getenv("MARKET_BLEND_DEFAULT", 1.0))          # backtests so far favour the market, so no-backtest leagues lean on it
BLEND_ENV = os.getenv("MARKET_BLEND")      # set to force a fixed market weight; otherwise each league uses its backtested weight
MKT_LABEL = {"h2h": "Match Result", "totals": "Total Goals", "btts": "Both Teams To Score", "double_chance": "Double Chance", "draw_no_bet": "Draw No Bet", "spreads": "Handicap", "corners": "Corners", "halftime_fulltime": "Half-time / Full-time"}

def _label(c):
    if c["market"] == "h2h": return {"home": f"{c['home']} to win", "away": f"{c['away']} to win", "draw": "Draw"}[c["selection"]]
    if c["market"] == "btts": return "BTTS " + c["selection"].capitalize()
    if c["market"] == "double_chance": return {"1x": f"{c['home']} or Draw", "x2": f"Draw or {c['away']}", "12": f"{c['home']} or {c['away']}"}[c["selection"]]
    if c["market"] == "draw_no_bet": return f"{c['home'] if c['selection']=='home' else c['away']} (Draw No Bet)"
    if c["market"] == "spreads": return f"{c['home']} {c['line']:+g}" if c["selection"] == "home" else f"{c['away']} {-c['line']:+g}"
    if c["market"] == "halftime_fulltime":
        nm = {"home": c["home"], "away": c["away"], "draw": "Draw"}; x, y = c["selection"].split("/"); return f"{nm[x]} / {nm[y]}"
    unit = "corners" if c["market"] == "corners" else "goals"
    return f"{'Over' if c['selection']=='over' else 'Under'} {c['line']} {unit}"

def candidates(fx, model, cfg):
    """Turn one fixture's real quotes + model probabilities into scored candidate legs."""
    h, a = model.resolve(fx["home"]), model.resolve(fx["away"])
    rated = bool(h and a and model.usable(h, a))
    if not rated and not MARKET_ONLY: return []
    groups = defaultdict(list)                       # (book, market, line) -> quotes
    for q in fx["quotes"]: groups[(q["book"], q["market"], q["line"])].append(q)
    nv = defaultdict(list)                           # margin-removed probs per outcome across books
    for (_, mk, ln), qs in groups.items():
        if len(qs) != {"h2h": 3, "double_chance": 3, "halftime_fulltime": 9}.get(mk, 2): continue
        ov = sum(1 / q["price"] for q in qs)
        for q in qs: nv[(mk, q["selection"], ln)].append(1 / q["price"] / ov)
    best = {}
    for q in fx["quotes"]:
        if cfg.bookmaker and q["book"] != cfg.bookmaker: continue
        k = (q["market"], q["selection"], q["line"])
        if k not in best or q["price"] > best[k]["price"]: best[k] = q
    out = []; lo, hi = getattr(cfg, "min_odds", MIN_ODDS), getattr(cfg, "max_odds", 1e9); cup = fx["league"] in CUP_LEAGUES
    when = fx["kickoff"].date(); lh, la, adj = 0.0, 0.0, []
    if rated: lh, la = model.lambdas(h, a, when); adj = model.notes(h, a, when)
    for (mk, sel, ln), q in best.items():
        if cfg.markets and mk not in cfg.markets: continue
        if not (lo <= q["price"] <= hi): continue                  # odds corridor per leg
        if cup and (mk == "h2h" or (mk == "totals" and sel == "under")): continue
        if mk in ("totals", "corners") and (ln is None or abs(ln % 1 - .5) > 1e-9): continue
        pm = model.prob(h, a, mk, sel, ln, when) if rated else None; pk = nv.get((mk, sel, ln))
        if not pk or (pm is None and rated): continue
        pk = sum(pk) / len(pk)
        if pm is None: pm = pk                                     # no rating model: market-implied only
        if rated and abs(pm - pk) > MAX_GAP: continue              # model and market far apart: treat the model as unreliable here
        w = 1.0 if not rated else float(BLEND_ENV) if BLEND_ENV else (model.market_weight if model.market_weight is not None else DEFAULT_W)
        p = (1 - w) * pm + w * pk       # market-anchored calibration
        ev, edge = p * q["price"] - 1, p - pk
        games = min(model.games[h], model.games[a]) if rated else 20
        if p < cfg.min_prob or ev < cfg.min_ev: continue
        if AGREE and min(pm, pk) < cfg.min_prob: continue          # the model chance shown on the card must also meet your minimum
        c = dict(fixture_id=fx["id"], league=fx["league"], league_label=LEAGUES[fx["league"]][2], home=fx["home"], away=fx["away"],
                 kickoff=fx["kickoff"].isoformat(), market=mk, market_label=MKT_LABEL[mk], selection=sel, line=ln,
                 odds=q["price"], book=q["book"], book_title=q["book_title"], updated=q["updated"],
                 p_model=round(pm, 4), p_market=round(pk, 4), p=round(p, 4), edge=round(edge, 4), ev=round(ev, 4),
                 games=games, confidence="High" if games >= 25 and p >= .65 else "Medium" if games >= 15 else "Low",
                 explanation=f"{getattr(model, 'engine', 'Model')} xG {lh:.2f}-{la:.2f}; model {pm:.0%}, de-margined market {pk:.0%}, blended {p:.0%}.")
        if not rated: c["explanation"] = "Market-implied probability only (no rating model for these teams), so there is no model edge."
        if rated and mk == "corners":
            c["explanation"] = f"Team corner rates with negative-binomial totals; model {pm:.0%}, de-margined market {pk:.0%}, blended {p:.0%}."
            if c["confidence"] == "High": c["confidence"] = "Medium"
        if rated and mk == "halftime_fulltime":
            c["explanation"] = f"Assumes 45% of goals come in the first half (rough); model {pm:.0%}, market {pk:.0%}, blended {p:.0%}."; c["confidence"] = "Low"
        if adj and mk != "corners": c["explanation"] += " " + "; ".join(adj) + "."
        c["competition"] = "CUP" if cup else "LEAGUE"; c["label"] = _label(c); out.append(c)
    return out

def solve(pool, target, tol, max_sel):
    """DP over fixtures (<=1 leg each): maximise sum(log p)+2*edge subject to product of odds ~ target."""
    by = defaultdict(list)
    for c in pool: by[c["fixture_id"]].append(c)
    hi = target * (1 + tol) * 1.0001
    states = {(0, 0): (0.0, 1.0, ())}
    for opts in by.values():
        new = dict(states)
        for (n, _), (sc, pr, legs) in states.items():
            if n >= max_sel: continue
            for c in opts:
                p2 = pr * c["odds"]
                if p2 > hi: continue
                k = (n + 1, round(math.log(p2) * 400)); s2 = sc + math.log(c["p"]) + 2 * c["edge"]
                if k not in new or new[k][0] < s2: new[k] = (s2, p2, legs + (c,))
        states = new
    sols = [(s, p, l) for (n, _), (s, p, l) in states.items() if n]
    if not sols: return None, False
    ok = [x for x in sols if abs(x[1] / target - 1) <= tol]
    if ok: return max(ok, key=lambda x: x[0]), True
    return min(sols, key=lambda x: (abs(math.log(x[1] / target)), -x[0])), False

def _pack(sol, hit, cfg, start, day, provider, verified_at):
    _, prod, legs = sol
    legs = sorted(legs, key=lambda c: c["kickoff"])
    joint = math.prod(c["p"] for c in legs) * (1 - 0.01 * (len(legs) - 1))   # haircut for unmodelled correlation
    for c in legs:
        d = datetime.fromisoformat(c["kickoff"]).date()
        c["date"], c["future_day"] = d.isoformat(), (d - start).days
    teams = [t for c in legs for t in (c["home"], c["away"])]
    w = ["Accumulators can have a low combined probability even when every leg looks likely."]
    if len(set(teams)) < len(teams): w.append("A team appears in more than one leg: results may be correlated.")
    if any(c["games"] < 15 for c in legs): w.append("Some legs rest on limited match data.")
    if not hit: w.append(f"Target {cfg.target_odds} could not be reached within quality limits and {cfg.max_days} days; this is the closest qualifying alternative.")
    if provider.demo: w.append("DEMO MODE: synthetic fixtures and odds. Not real prices.")
    meta = getattr(provider, "meta", {}); used = [meta[l] for l in {c["league"] for c in legs} if l in meta]
    saved = min((m["fetched_at"] for m in used), default=None); stale = any(m["stale"] for m in used)
    if getattr(provider, "failed", None): w.append("Leagues skipped (no odds available): " + ", ".join(LEAGUES[l][2] for l in provider.failed))
    if stale: w.append("Odds credits unavailable: using older saved odds. Prices may have moved; check your bookmaker.")
    ds = getattr(provider, "div_skipped", 0)
    if ds: w.append(f"{ds} fixture(s) left out: already on {getattr(cfg, 'max_fixture_uses', 2)} of your saved slips.")
    if len(legs) > 12 and getattr(cfg, "min_odds", 0) >= 1.1: w.append("Many low-odds legs: bookmaker margin compounds with every leg, so long slips win less often than the odds alone suggest.")
    pi = getattr(provider, "pool_info", None)
    if not hit and pi: w.append(f"Only {pi['fixtures']} matches had a qualifying pick, and together they reach about {pi['max_total']} at most. Lower the minimum probability or search more days.")
    risk = "Very high" if joint < .10 else "High" if joint < .25 else "Moderate" if joint < .45 else "Lower"
    return dict(target_reached=hit, requested_odds=cfg.target_odds, combined_odds=round(prod, 2), selections=len(legs),
                joint_probability=round(joint, 4), expected_value=round(joint * prod - 1, 4), risk=risk, days_searched=day + 1,
                dates=sorted({c["date"] for c in legs}), bookmakers=sorted({c["book_title"] for c in legs}),
                odds_verified_at=verified_at, odds_saved_at=saved, odds_stale=stale, provider=provider.name, demo=provider.demo, warnings=w, legs=legs)

def build(cfg, provider, models):
    now = datetime.now(timezone.utc); start = cfg.start_date or now.date()
    fixtures, failed = {}, {}
    for l in cfg.leagues:
        if l not in LEAGUES: continue
        try: fixtures[l] = provider.fixtures(l)
        except ProviderError as e: failed[l] = str(e)      # skip a league that can't be fetched, keep the rest
    if failed and not fixtures: raise ProviderError(next(iter(failed.values())))
    provider.failed = failed
    usage = (getattr(cfg, "usage", None) or {}) if getattr(cfg, "diversify", False) else {}
    cap = getattr(cfg, "max_fixture_uses", 2); skipped = set()
    def pool(day, fixtures):
        lim = start + timedelta(days=day); out = []
        for l, fl in fixtures.items():
            m = models.get(l)
            for fx in fl:
                d = fx["kickoff"].date()
                if fx["kickoff"] > now and start <= d <= lim and fx["id"] not in cfg.exclude:
                    used = usage.get(fx["id"], [])
                    if len(used) >= cap: skipped.add(fx["id"]); continue        # already on enough saved slips
                    out += [c for c in candidates(fx, m, cfg) if c["market"] not in used]   # repeat use must take a different market
        provider.div_skipped = len(skipped)
        best = {}
        for c in out: best[c["fixture_id"]] = max(best.get(c["fixture_id"], 1.0), c["odds"])
        provider.pool_info = dict(fixtures=len(best), max_total=round(math.prod(sorted(best.values(), reverse=True)[:MAX_LEGS]), 1))
        return out
    closest = None
    for day in range(cfg.max_days + 1):           # one calendar day at a time
        sol, hit = solve(pool(day, fixtures), cfg.target_odds, cfg.tolerance, MAX_LEGS)
        if sol and hit:
            verified = None
            if cfg.verify and not provider.demo:   # refresh odds for leagues used, then re-solve
                for l in {c["league"] for c in sol[2]}: fixtures[l] = provider.fixtures(l, force=True)
                verified = datetime.now(timezone.utc).isoformat()
                sol2, hit2 = solve(pool(day, fixtures), cfg.target_odds, cfg.tolerance, MAX_LEGS)
                if sol2 and hit2: sol = sol2
                else: return _pack(sol2, False, cfg, start, day, provider, verified) if sol2 else dict(error="Prices moved during verification; no qualifying accumulator remains.")
            return _pack(sol, True, cfg, start, day, provider, verified)
        if sol: closest = (sol, day)
    if closest: return _pack(closest[0], False, cfg, start, closest[1], provider, None)
    return dict(error="No qualifying selections found in the search window.")
