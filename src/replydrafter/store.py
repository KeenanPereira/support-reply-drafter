"""The approval queue, in SQLite. Nothing here sends anything: approving only marks a reply as ready."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

COLS = ("id", "message", "intent", "confidence", "route", "reason", "article", "article_title", "reply", "status", "final_reply", "created", "decided")


class Queue:
    def __init__(self, path: str | Path = "queue.db"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            "create table if not exists queue (id integer primary key, message text not null, intent text, confidence real, "
            "route text not null, reason text, article text, article_title text, reply text, status text not null, "
            "final_reply text, created text not null, decided text)"
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def add(self, d: dict) -> int:
        status = "waiting for approval" if d["route"] == "draft" else "needs a person"
        cur = self.db.execute(
            "insert into queue (message, intent, confidence, route, reason, article, article_title, reply, status, created) values (?,?,?,?,?,?,?,?,?,?)",
            (d["message"], d["intent"], d["confidence"], d["route"], d["reason"], d.get("article"), d.get("article_title"), d["reply"], status, self._now()),
        )
        self.db.commit()
        return cur.lastrowid

    def get(self, id: int) -> dict | None:
        row = self.db.execute(f"select {', '.join(COLS)} from queue where id = ?", (id,)).fetchone()
        return dict(zip(COLS, row)) if row else None

    def list(self, status: str | None = None) -> list[dict]:
        sql, args = f"select {', '.join(COLS)} from queue", ()
        if status:
            sql, args = sql + " where status = ?", (status,)
        return [dict(zip(COLS, r)) for r in self.db.execute(sql + " order by id", args)]

    def decide(self, id: int, action: str, reply: str | None = None) -> dict:
        """approve (optionally with an edited reply) or reject. Each entry is decided once."""
        item = self.get(id)
        if item is None:
            raise KeyError(id)
        if item["status"] not in ("waiting for approval", "needs a person"):
            raise ValueError(f"already {item['status']}")
        if action == "approve":
            final = (reply or (item["reply"] if item["route"] == "draft" else "")).strip()
            if not final:
                raise ValueError("no reply to approve: write one")
            status = "approved" if final == item["reply"] else "approved with edits"
        elif action == "reject":
            final, status = None, "rejected"
        else:
            raise ValueError("action must be approve or reject")
        self.db.execute("update queue set status = ?, final_reply = ?, decided = ? where id = ?", (status, final, self._now(), id))
        self.db.commit()
        return self.get(id)
