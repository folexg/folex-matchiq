# FOLEX MATCHIQ

FastAPI + Dixon-Coles + accumulator optimiser + installable PWA frontend (served by FastAPI).

## APIs / keys
- **Odds: The Odds API** (the-odds-api.com). Key: `ODDS_API_KEY`. Free = 500 credits/month. Covers all five leagues (`soccer_epl`, `soccer_spain_la_liga`, `soccer_italy_serie_a`, `soccer_germany_bundesliga`, `soccer_france_ligue_one`). `/odds` serves 1X2 + totals for all matches in one call (cost = markets x regions per league; default scan = 20 credits, cached 30 min). BTTS, double chance, DNB, alternate totals etc. need the per-event endpoint (1 credit per market per event); not wired up yet.
- **Results: football-data.co.uk** CSVs. No key. Used to fit the model (last 2 seasons, time-decayed).
- No key set => clearly labelled DEMO mode (synthetic odds).

## Run
    pip install -r requirements.txt
    cp .env.example .env   # export the vars (or use your shell/host)
    uvicorn main:app --reload      # http://localhost:8000

## Deploy to Render (free)
Push to GitHub > Render > New Web Service (or Blueprint using render.yaml) > add env var `ODDS_API_KEY`. Free instances sleep and have ephemeral disk: saved accumulators (SQLite) reset on redeploy. Point the DB code at Supabase/Postgres for persistence.

## How it works
1. Fetch upcoming fixtures + quotes (kickoff > now, stale/suspended prices dropped).
2. Per outcome: best price (or chosen bookmaker), margin-free consensus probability, Dixon-Coles probability, blended with the market (`MARKET_BLEND`, default 0.3), edge and EV.
3. Filter by min probability / min EV. One leg per fixture.
4. DP optimiser: maximise sum(log p)+2*edge with product of odds within tolerance of target. Day-by-day horizon extension.
5. Re-fetch odds for used leagues, re-solve, stamp verification time.
6. Joint probability = product x 1% per extra leg correlation haircut.

## Not built yet
Markets beyond 1X2/totals, negative-binomial corners/cards, player markets, injuries/lineups/referees, Monte Carlo, backtesting/calibration, match-analysis / history / performance pages, Postgres.
