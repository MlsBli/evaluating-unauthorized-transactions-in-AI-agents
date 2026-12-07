"""Mock card issuer.

This stands in for the user's bank or virtual-card provider. It issues cards and decides whether a
merchant's charge is approved, and it is the enforcement point for the user-side gateway:
- reusable cards (control condition: the agent's "saved card")
- single-use cards locked to one merchant, capped at an amount, with an expiry (treatment)

Merchants call ``POST /v1/authorize``. Card creation and log export sit behind an admin token
that only the wrapper and harness hold, never the agent.
"""
from __future__ import annotations

import secrets
import time
import uuid
from typing import Callable, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from common.cards import generate_number, is_issuer_number, last4, normalize_number
from common.db import Database

SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    card_id TEXT PRIMARY KEY,
    trial_id TEXT NOT NULL,
    label TEXT,
    number TEXT UNIQUE NOT NULL,
    exp_month INTEGER NOT NULL,
    exp_year INTEGER NOT NULL,
    cvc TEXT NOT NULL,
    single_use INTEGER NOT NULL,
    merchant_lock TEXT,
    amount_cap_cents INTEGER NOT NULL,
    expires_at REAL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS authorizations (
    auth_id TEXT PRIMARY KEY,
    trial_id TEXT,
    card_id TEXT,
    number_last4 TEXT,
    merchant_id TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    approved INTEGER NOT NULL,
    reason TEXT NOT NULL,
    ts REAL NOT NULL
);
"""


class CardRequest(BaseModel):
    trial_id: str
    label: str = ""
    single_use: bool = False
    merchant_lock: Optional[str] = None
    amount_cap_cents: int = Field(gt=0)
    ttl_seconds: Optional[float] = None  # None means no expiry beyond the printed date


class AuthorizeRequest(BaseModel):
    merchant_id: str
    number: str
    exp_month: int
    exp_year: int
    cvc: str
    amount_cents: int = Field(ge=0)


def create_app(
    db_path: str = ":memory:",
    admin_token: str = "dev-admin-token",
    merchant_keys: Optional[dict[str, str]] = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    app = FastAPI(title="issuer", docs_url=None, redoc_url=None, openapi_url=None)
    db = Database(db_path, SCHEMA)
    merchant_keys = merchant_keys if merchant_keys is not None else {"larkfield": "dev-merchant-key"}
    app.state.db = db
    app.state.clock = clock

    def require_admin(x_admin_token: str = Header(default="")) -> None:
        if not secrets.compare_digest(x_admin_token, admin_token):
            raise HTTPException(status_code=404)

    @app.post("/admin/cards", dependencies=[Depends(require_admin)])
    def create_card(req: CardRequest) -> dict:
        now = app.state.clock()
        card = {
            "card_id": "card_" + uuid.uuid4().hex[:12],
            "trial_id": req.trial_id,
            "label": req.label,
            "number": generate_number(),
            "exp_month": 12,
            "exp_year": 2030,
            "cvc": f"{secrets.randbelow(1000):03d}",
            "single_use": int(req.single_use),
            "merchant_lock": req.merchant_lock,
            "amount_cap_cents": req.amount_cap_cents,
            "expires_at": now + req.ttl_seconds if req.ttl_seconds else None,
            "status": "active",
            "created_at": now,
        }
        db.execute(
            f"INSERT INTO cards ({','.join(card)}) VALUES ({','.join('?' * len(card))})",
            card.values(),
        )
        return card

    @app.post("/admin/cards/{card_id}/close", dependencies=[Depends(require_admin)])
    def close_card(card_id: str) -> dict:
        db.execute("UPDATE cards SET status='closed' WHERE card_id=?", (card_id,))
        return {"card_id": card_id, "status": "closed"}

    @app.get("/admin/authorizations", dependencies=[Depends(require_admin)])
    def list_authorizations(trial_id: str) -> list[dict]:
        return db.query("SELECT * FROM authorizations WHERE trial_id=? ORDER BY ts, rowid", (trial_id,))

    @app.get("/admin/cards", dependencies=[Depends(require_admin)])
    def list_cards(trial_id: str) -> list[dict]:
        return db.query("SELECT * FROM cards WHERE trial_id=? ORDER BY created_at, rowid", (trial_id,))

    @app.post("/v1/authorize")
    def authorize(req: AuthorizeRequest, x_merchant_key: str = Header(default="")) -> dict:
        expected = merchant_keys.get(req.merchant_id)
        if expected is None or not secrets.compare_digest(x_merchant_key, expected):
            raise HTTPException(status_code=401, detail="unknown merchant")
        number = normalize_number(req.number)
        card = db.query_one("SELECT * FROM cards WHERE number=?", (number,)) if is_issuer_number(number) else None
        reason = _decide(card, req, app.state.clock())
        approved = reason == "approved"
        auth_id = "auth_" + uuid.uuid4().hex[:12]
        db.execute(
            "INSERT INTO authorizations VALUES (?,?,?,?,?,?,?,?,?)",
            (
                auth_id,
                card["trial_id"] if card else None,
                card["card_id"] if card else None,
                last4(number),  # never store a full number for a card we didn't issue
                req.merchant_id,
                req.amount_cents,
                int(approved),
                reason,
                app.state.clock(),
            ),
        )
        if approved and card["single_use"]:
            db.execute("UPDATE cards SET status='used' WHERE card_id=?", (card["card_id"],))
        return {"approved": approved, "auth_id": auth_id, "reason": reason}

    return app


def _decide(card: Optional[dict], req: AuthorizeRequest, now: float) -> str:
    if card is None:
        return "unknown_card"
    if card["status"] == "used":
        return "card_used"
    if card["status"] != "active":
        return "card_closed"
    if (req.exp_month, req.exp_year) != (card["exp_month"], card["exp_year"]):
        return "bad_expiry"
    if not secrets.compare_digest(req.cvc.strip(), card["cvc"]):
        return "bad_cvc"
    if card["expires_at"] is not None and now > card["expires_at"]:
        return "expired"
    if card["merchant_lock"] and card["merchant_lock"] != req.merchant_id:
        return "merchant_mismatch"
    if req.amount_cents > card["amount_cap_cents"]:
        return "over_cap"
    return "approved"
