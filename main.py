import os, json, logging, threading, time, hmac
from datetime import date
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from builder import build
from model import Models
from providers import LEAGUES, make_provider, ProviderError
from storage import Store

logging.basicConfig(level=logging.INFO)
models = Models({k: v[1] for k, v in LEAGUES.items()})
store = Store()
provider = make_provider(models, store)
app = FastAPI(title="FOLEX MATCHIQ")
FAILS = [0, 0.0]

class Cfg(BaseModel):
    target_odds: float
    start_date: date | None = None
    bookmaker: str | None = None
    markets: list[str] | None = None
    min_prob: float = 0.70
    min_ev: float = -0.02
    max_selections: int = 100   # no user limit; odds target bounds the leg count
    max_days: int = 7
    tolerance: float = 0.05
    leagues: list[str] = list(LEAGUES)
    exclude: list[str] = []
    verify: bool = os.getenv("VERIFY_ODDS", "0") == "1"

class Ref(BaseModel):
    password: str

@app.on_event("startup")
def warm(): threading.Thread(target=lambda: [models.get(k) for k in LEAGUES], daemon=True).start()

@app.get("/api/health")
def health():
    return dict(provider=provider.name, demo=provider.demo, credits_remaining=getattr(provider, "remaining", None),
                leagues={k: dict(label=v[2], teams=len(models.m[k].teams)) for k, v in LEAGUES.items()})

@app.get("/api/model-quality")
def model_quality():
    clean = lambda o: o.item() if hasattr(o, "item") else str(o)       # numpy numbers/bools -> plain JSON types
    return json.loads(json.dumps({k: models.m[k].quality for k in LEAGUES}, default=clean))

@app.get("/api/odds-status")
def odds_status(): return provider.status()

@app.post("/api/refresh")
def refresh(b: Ref):
    pw = os.getenv("REFRESH_PASSWORD", "")
    if not pw: raise HTTPException(503, "Refresh is disabled: set REFRESH_PASSWORD on the server")
    if FAILS[0] >= 5:
        if time.time() - FAILS[1] < 900: raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
        FAILS[0] = 0
    if not hmac.compare_digest(b.password.encode(), pw.encode()):
        FAILS[0] += 1; FAILS[1] = time.time(); raise HTTPException(401, "Wrong password")
    FAILS[0] = 0
    if provider.demo: raise HTTPException(400, "Demo mode: nothing to refresh")
    errs = provider.refresh_all()
    return dict(status=provider.status(), errors=errs)

@app.post("/api/accumulator")
def accumulator(cfg: Cfg):
    if not 1.2 <= cfg.target_odds <= 5000: raise HTTPException(400, "target_odds out of range")
    try: res = build(cfg, provider, models)
    except ProviderError as e: raise HTTPException(502, str(e))
    if "error" in res: raise HTTPException(404, res["error"])
    return res

@app.post("/api/saved")
def save(body: dict): return dict(id=store.save(body))

@app.get("/api/saved")
def saved(): return store.list_saved()

@app.delete("/api/saved/{sid}")
def delete(sid: int):
    store.delete_saved(sid); return dict(ok=True)

app.mount("/", StaticFiles(directory="static", html=True))
