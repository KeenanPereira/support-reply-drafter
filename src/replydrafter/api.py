"""POST /draft puts a cited draft in the queue. An agent approves, edits or rejects it. Nothing is sent."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .store import Queue


class Message(BaseModel):
    message: str = Field(min_length=3, max_length=1000)


class Decision(BaseModel):
    action: str = Field(pattern="^(approve|reject)$")
    reply: str | None = Field(default=None, max_length=2000)


def create_app(drafter=None, queue: Queue | None = None) -> FastAPI:
    app = FastAPI(title="Grounded support reply drafts")
    state = {"drafter": drafter, "queue": queue}

    def get_queue() -> Queue:
        if state["queue"] is None:
            state["queue"] = Queue(os.environ.get("QUEUE_DB", "queue.db"))
        return state["queue"]

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/draft")
    def draft(m: Message) -> dict:
        if state["drafter"] is None:
            from .draft import build_drafter

            state["drafter"] = build_drafter()
        return get_queue().get(get_queue().add(state["drafter"].draft(m.message)))

    @app.get("/queue")
    def queue_list(status: str | None = None) -> list[dict]:
        return get_queue().list(status)

    @app.post("/queue/{id}")
    def decide(id: int, d: Decision) -> dict:
        try:
            return get_queue().decide(id, d.action, d.reply)
        except KeyError:
            raise HTTPException(404, "no such entry")
        except ValueError as e:
            raise HTTPException(409, str(e))

    return app


app = create_app()
