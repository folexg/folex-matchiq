import os, json, sqlite3, logging, threading
from datetime import date
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from builder import build
from model import Models
from providers import LEAGUES, make_provider, ProviderError

logging.basicConfig(level=logging.INFO)
models = Models({k: v[1] for k, v in LEAGUES.items()})
provider = make_provider(models)
DB = os.getenv("DB_PATH", "matchiq.db")
with sqlite3.connect(DB) as c:
    c.execute("create table if not exists saved(id integer primary key, created text default current_timestamp, data text)")
app = FastAPI(title="FOLEX MATCHIQ")

class Cfg(BaseModel):
    target_odds: float
    start_date: date | None = None
    bookmaker: str | None = None
    markets: list[str] | None = None
    min_prob: float = 0.67
    min_ev: float = -0.02
    max_selections: int = 25
    max_days: int = 7
    tolerance: float = 0.05
    leagues: list[str] = list(LEAGUES)
    exclude: list[str] = []
    verify: bool = os.getenv("VERIFY_ODDS", "1") == "1"

@app.on_event("startup")
def warm(): threading.Thread(target=lambda: [models.get(k) for k in LEAGUES], daemon=True).start()

@app.get("/api/health")
def health():
    return dict(provider=provider.name, demo=provider.demo, credits_remaining=getattr(provider, "remaining", None),
                leagues={k: dict(label=v[2], teams=len(models.m[k].teams)) for k, v in LEAGUES.items()})

@app.post("/api/accumulator")
def accumulator(cfg: Cfg):
    if not 1.2 <= cfg.target_odds <= 5000: raise HTTPException(400, "target_odds out of range")
    try: res = build(cfg, provider, models)
    except ProviderError as e: raise HTTPException(502, str(e))
    if "error" in res: raise HTTPException(404, res["error"])
    return res

@app.post("/api/saved")
def save(body: dict):
    with sqlite3.connect(DB) as c: cur = c.execute("insert into saved(data) values(?)", (json.dumps(body),))
    return dict(id=cur.lastrowid)

@app.get("/api/saved")
def saved():
    with sqlite3.connect(DB) as c: rows = c.execute("select id,created,data from saved order by id desc limit 50").fetchall()
    return [dict(id=i, created=t, **json.loads(d)) for i, t, d in rows]

@app.delete("/api/saved/{sid}")
def delete(sid: int):
    with sqlite3.connect(DB) as c: c.execute("delete from saved where id=?", (sid,))
    return dict(ok=True)

app.mount("/", StaticFiles(directory="static", html=True))
