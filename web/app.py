"""Minimal website for KnowledgeLens: one page plus a JSON endpoint that calls answer_question.

Run from the project folder:
  python -m uvicorn web.app:app --port 8000
Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb.config import load_settings  # noqa: E402
from kb.rag import answer_question  # noqa: E402
from kb.structured import load_table  # noqa: E402
from web.evidence import clean_answer, passages, table_evidence  # noqa: E402

log = logging.getLogger("knowledgelens.web")
STATIC = Path(__file__).resolve().parent / "static"
PER_IP_PER_MINUTE = 6
DAILY_LIMIT = 300

app = FastAPI(title="KnowledgeLens", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_recent: dict[str, deque[float]] = defaultdict(deque)
_today = {"date": "", "count": 0}
_lock = threading.Lock()


def _limit_message(ip: str) -> str | None:
    """Return a message if this request is over a limit, otherwise record it and return None."""
    now = time.time()
    day = time.strftime("%Y-%m-%d", time.gmtime(now))
    with _lock:
        if _today["date"] != day:
            _today.update(date=day, count=0)
        if _today["count"] >= DAILY_LIMIT:
            return "The demo has reached its daily question limit. Please try again tomorrow."
        hits = _recent[ip]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= PER_IP_PER_MINUTE:
            return "Too many questions in a minute. Please wait a moment and try again."
        hits.append(now)
        _today["count"] += 1
    return None


def _evidence(out: dict, question: str) -> dict:
    """The quoted passages or table rows. If building them fails, the answer is still worth showing."""
    try:
        if out["route"] == "table":
            return {"passages": [], "table": table_evidence(out, load_table(load_settings().table_file))}
        return {"passages": passages(out, question), "table": None}
    except Exception:
        log.exception("could not build evidence")
        return {"passages": [], "table": None}


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ask")
def ask(body: Question, request: Request) -> dict:
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")
    message = _limit_message(ip)
    if message:
        raise HTTPException(status_code=429, detail=message)
    try:
        out = answer_question(body.question.strip(), k=4)
    except Exception:
        raise HTTPException(status_code=502, detail="The assistant couldn't answer right now. Please try again.")
    return {"answer": clean_answer(out["answer"]), "sources": out["sources"], "route": out["route"],
            "latency_s": out["usage"]["latency_s"], **_evidence(out, body.question)}
