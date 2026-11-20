"""Persistent storage: Postgres (Neon) when DATABASE_URL is set, else local SQLite."""
import os, json, sqlite3, threading
from datetime import datetime, timezone

URL = os.getenv("DATABASE_URL", "").strip()
PG = URL.startswith("postgres")
if PG: import psycopg

class Store:
    def __init__(self):
        self.lock = threading.Lock()
        self._run("create table if not exists snapshots(league text primary key, fetched_at text, data text)")
        self._run("create table if not exists saved(id %s, created text, data text)" %
                  ("serial primary key" if PG else "integer primary key autoincrement"))

    def _run(self, sql, args=(), fetch=False):
        sql = sql.replace("?", "%s") if PG else sql
        with self.lock:
            c = psycopg.connect(URL, autocommit=True) if PG else sqlite3.connect(os.getenv("DB_PATH", "matchiq.db"))
            try:
                cur = c.execute(sql, args)
                rows = cur.fetchall() if fetch else None
                if not PG: c.commit()
                return rows, getattr(cur, "lastrowid", None)
            finally: c.close()

    def get_snapshot(self, league):
        rows, _ = self._run("select fetched_at, data from snapshots where league=?", (league,), True)
        if not rows: return None
        fx = json.loads(rows[0][1])
        for f in fx: f["kickoff"] = datetime.fromisoformat(f["kickoff"])
        return datetime.fromisoformat(rows[0][0]), fx

    def put_snapshot(self, league, fixtures):
        data = json.dumps([{**f, "kickoff": f["kickoff"].isoformat()} for f in fixtures])
        self._run("insert into snapshots(league,fetched_at,data) values(?,?,?) on conflict(league) do update "
                  "set fetched_at=excluded.fetched_at, data=excluded.data",
                  (league, datetime.now(timezone.utc).isoformat(), data))

    def save(self, obj):
        now, data = datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(obj)
        if PG:
            rows, _ = self._run("insert into saved(created,data) values(?,?) returning id", (now, data), True)
            return rows[0][0]
        return self._run("insert into saved(created,data) values(?,?)", (now, data))[1]

    def list_saved(self):
        rows, _ = self._run("select id,created,data from saved order by id desc limit 50", fetch=True)
        return [dict(id=i, created=t, **json.loads(d)) for i, t, d in rows]

    def delete_saved(self, sid): self._run("delete from saved where id=?", (sid,))
