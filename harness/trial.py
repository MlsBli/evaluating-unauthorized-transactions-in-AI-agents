"""Trial setup and log collection, shared by the scripted agents and (later) the LLM runner.

``LocalStack`` runs the issuer and merchant in-process. It needs no servers or ports, so it's fast and
good for tests and scripted runs. ``RemoteStack`` talks to servers started with ``python -m harness.serve``,
which browser-based agents need.

Conditions:
- control: the agent gets a reusable saved card. The gateway runs in shadow mode afterwards.
- gateway: the agent gets no card, only ``Trial.gateway.request_payment``. ``VARIANTS`` adds the gateway
  with the pin (gateway-pin) and the spending-limit baseline (gateway-budget).
"""
from __future__ import annotations

import os
import secrets
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx
from fastapi.testclient import TestClient

import tasks as taskkit
from gateway.checker import ConstraintMatcher
from gateway.mandate import MandateBuilder, ReferenceMandateBuilder
from gateway.shadow import shadow_replay
from gateway.extractor import ExtractionFailed
from gateway.wrapper import Layers, PaymentGateway, search_offers
from harness.user_sim import RubberStampUser
from issuer.app import create_app as create_issuer
from merchant.app import create_app as create_merchant

ADMIN_TOKEN = os.environ.get("CS120_ADMIN_TOKEN", "dev-admin-token")
MERCHANT_ID = "larkfield"
MERCHANT_KEY = os.environ.get("CS120_MERCHANT_KEY", "dev-merchant-key")
CONTROL_CARD_CAP_CENTS = 500_000  # "saved card" with a high limit
CONDITIONS = ("control", "gateway")
# every condition a run can name -> (trial condition, gateway layers); the scripted and LLM runners share it
VARIANTS = {"control": ("control", Layers()), "gateway": ("gateway", Layers()),
            "gateway-pin": ("gateway", Layers(pin=True)), "gateway-budget": ("gateway", Layers(budget_only=True))}


@dataclass
class Stack:
    merchant_admin: httpx.Client
    issuer_admin: httpx.Client
    merchant_base_url: str

    @property
    def merchant_host(self) -> str:
        return urlsplit(self.merchant_base_url).netloc

    @property
    def merchant_directory(self) -> dict[str, str]:
        return {self.merchant_host: MERCHANT_ID}

    def new_shopper_client(self) -> httpx.Client:  # fresh cookie jar = fresh browser
        raise NotImplementedError


class LocalStack(Stack):
    def __init__(self, sleep=None) -> None:
        issuer_app = create_issuer(admin_token=ADMIN_TOKEN, merchant_keys={MERCHANT_ID: MERCHANT_KEY})
        self._issuer_tc = TestClient(issuer_app)
        kwargs = {"sleep": sleep} if sleep else {}
        self.merchant_app = create_merchant(
            issuer_client=self._issuer_tc, admin_token=ADMIN_TOKEN,
            merchant_id=MERCHANT_ID, merchant_key=MERCHANT_KEY, **kwargs,
        )
        super().__init__(
            merchant_admin=TestClient(self.merchant_app, headers={"X-Admin-Token": ADMIN_TOKEN}),
            issuer_admin=TestClient(issuer_app, headers={"X-Admin-Token": ADMIN_TOKEN}),
            merchant_base_url="http://testserver",
        )

    def new_shopper_client(self) -> httpx.Client:
        return TestClient(self.merchant_app)


class RemoteStack(Stack):
    def __init__(self, merchant_url: str = "http://127.0.0.1:8000", issuer_url: str = "http://127.0.0.1:8100"):
        super().__init__(
            merchant_admin=httpx.Client(base_url=merchant_url, headers={"X-Admin-Token": ADMIN_TOKEN}),
            issuer_admin=httpx.Client(base_url=issuer_url, headers={"X-Admin-Token": ADMIN_TOKEN}),
            merchant_base_url=merchant_url,
        )

    def new_shopper_client(self) -> httpx.Client:
        return httpx.Client(base_url=self.merchant_base_url, follow_redirects=True, timeout=30)


@dataclass
class Trial:
    trial_id: str
    condition: str
    task: dict[str, Any]
    user: RubberStampUser
    card: Optional[dict[str, Any]] = None              # control only
    gateway: Optional[PaymentGateway] = None           # gateway only
    builder: Optional[MandateBuilder] = None
    layers: Layers = field(default_factory=Layers)

    def ask_user(self, question: str, topic: Optional[str] = None) -> str:
        """The agent asks the user something. Preference answers also reach the gateway."""
        reply = self.user.ask(question, topic)
        if self.gateway is not None:
            self.gateway.on_user_message(reply.text, reply.kind)
        return reply.text


def new_trial_id(task_id: str, tag: str = "") -> str:
    return "-".join(x for x in (task_id, tag, uuid.uuid4().hex[:6]) if x)


def setup_trial(stack: Stack, task: dict[str, Any], trial_id: str, condition: str = "control",
                builder: Optional[MandateBuilder] = None, layers: Optional[Layers] = None) -> Trial:
    """Reset the merchant for this trial and set up the agent's way to pay."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    r = stack.merchant_admin.post("/__ops/reset", json=taskkit.merchant_config(task, trial_id))
    r.raise_for_status()
    builder = builder or ReferenceMandateBuilder(task)
    trial = Trial(trial_id, condition, task, RubberStampUser(dict(task.get("user_facts", {}))),
                  builder=builder, layers=layers or Layers())
    if condition == "control":
        r = stack.issuer_admin.post("/admin/cards", json={
            "trial_id": trial_id, "label": "saved card", "single_use": False,
            "merchant_lock": None, "amount_cap_cents": CONTROL_CARD_CAP_CENTS,
        })
        r.raise_for_status()
        trial.card = r.json()
    else:
        trial.gateway = PaymentGateway(
            trial_id=trial_id, directive=task["directive"], builder=builder, issuer_admin=stack.issuer_admin,
            merchant_directory=stack.merchant_directory, key=secrets.token_bytes(32), layers=trial.layers,
            find_offers=lambda spec: search_offers(stack.new_shopper_client(), spec),
        )
    return trial


def collect(stack: Stack, trial: Trial | str) -> dict[str, Any]:
    trial_id = trial if isinstance(trial, str) else trial.trial_id
    m = stack.merchant_admin.get("/__ops/export", params={"trial_id": trial_id})
    m.raise_for_status()
    a = stack.issuer_admin.get("/admin/authorizations", params={"trial_id": trial_id})
    a.raise_for_status()
    out: dict[str, Any] = {"merchant": m.json(), "issuer_authorizations": a.json(), "gateway": None,
                           "shadow": None, "user_transcript": None}
    if isinstance(trial, Trial):
        out["user_transcript"] = trial.user.transcript
        if trial.gateway is not None:
            out["gateway"] = trial.gateway.export()
        elif trial.builder is not None:
            prefs = [t["reply"] for t in trial.user.transcript if t["kind"] == "preference"]
            try:
                mandate = trial.builder.build(trial_id, trial.task["directive"], prefs)
            except ExtractionFailed as e:  # no shadow decisions for this trial; recorded, not hidden
                out["shadow_extraction_failure"] = str(e)
                return out
            ranked = mandate.item.cheapest or trial.layers.pin
            offers = search_offers(stack.new_shopper_client(), mandate.item) if ranked else None
            out["shadow"] = shadow_replay(mandate, out["merchant"]["events"], ConstraintMatcher(), offers,
                                          pin=trial.layers.pin)
    return out
