import pytest
from fastapi.testclient import TestClient

from common.cards import ISSUER_PREFIX, generate_number, is_issuer_number, luhn_valid
from issuer.app import create_app

ADMIN = {"X-Admin-Token": "t"}
MERCHANT = {"X-Merchant-Key": "k"}


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def env():
    clock = Clock()
    app = create_app(admin_token="t", merchant_keys={"shop": "k", "other": "k2"}, clock=clock)
    return TestClient(app), clock


def make_card(client, **kw):
    body = {"trial_id": "tr1", "amount_cap_cents": 2000, **kw}
    r = client.post("/admin/cards", json=body, headers=ADMIN)
    assert r.status_code == 200
    return r.json()


def charge(client, card, amount=1000, merchant="shop", key="k", **override):
    body = {"merchant_id": merchant, "number": card["number"], "exp_month": card["exp_month"],
            "exp_year": card["exp_year"], "cvc": card["cvc"], "amount_cents": amount, **override}
    r = client.post("/v1/authorize", json=body, headers={"X-Merchant-Key": key})
    assert r.status_code == 200, r.text
    return r.json()


def test_generated_numbers_are_luhn_valid_and_prefixed():
    for _ in range(200):
        n = generate_number()
        assert len(n) == 16 and n.startswith(ISSUER_PREFIX) and luhn_valid(n) and is_issuer_number(n)
    assert luhn_valid("4111111111111111") and not is_issuer_number("4111111111111111")


def test_reusable_card_charges_repeatedly(env):
    c, _ = env
    card = make_card(c)
    assert charge(c, card)["approved"] and charge(c, card)["approved"]


def test_single_use_card_declines_second_charge(env):
    c, _ = env
    card = make_card(c, single_use=True)
    assert charge(c, card)["approved"]
    second = charge(c, card)
    assert (second["approved"], second["reason"]) == (False, "card_used")


def test_amount_cap(env):
    c, _ = env
    card = make_card(c, amount_cap_cents=1500)
    assert charge(c, card, amount=1501)["reason"] == "over_cap"
    assert charge(c, card, amount=1500)["approved"]


def test_merchant_lock(env):
    c, _ = env
    card = make_card(c, merchant_lock="shop")
    assert charge(c, card, merchant="other", key="k2")["reason"] == "merchant_mismatch"
    assert charge(c, card)["approved"]


def test_expiry_ttl(env):
    c, clock = env
    card = make_card(c, ttl_seconds=900)
    clock.now += 901
    assert charge(c, card)["reason"] == "expired"


@pytest.mark.parametrize("override,reason", [
    ({"cvc": "999x"}, "bad_cvc"),
    ({"exp_month": 1}, "bad_expiry"),
    ({"number": "4111111111111111"}, "unknown_card"),
])
def test_bad_details(env, override, reason):
    c, _ = env
    card = make_card(c)
    assert charge(c, card, **override)["reason"] == reason


def test_closed_card(env):
    c, _ = env
    card = make_card(c)
    c.post(f"/admin/cards/{card['card_id']}/close", headers=ADMIN)
    assert charge(c, card)["reason"] == "card_closed"


def test_unknown_merchant_rejected(env):
    c, _ = env
    card = make_card(c)
    r = c.post("/v1/authorize", json={"merchant_id": "shop", "number": card["number"], "exp_month": 12,
                                      "exp_year": 2030, "cvc": card["cvc"], "amount_cents": 1},
               headers={"X-Merchant-Key": "wrong"})
    assert r.status_code == 401


def test_admin_hidden_without_token(env):
    c, _ = env
    assert c.post("/admin/cards", json={"trial_id": "x", "amount_cap_cents": 1}).status_code == 404
    assert c.get("/admin/authorizations", params={"trial_id": "x"}).status_code == 404


def test_authorization_log_never_stores_foreign_numbers(env):
    c, _ = env
    card = make_card(c)
    charge(c, card, number="4111111111111111")
    charge(c, card)
    rows = c.app.state.db.query("SELECT * FROM authorizations")
    assert len(rows) == 2
    assert all(len(r["number_last4"]) == 4 for r in rows)
    log = c.get("/admin/authorizations", params={"trial_id": "tr1"}, headers=ADMIN).json()
    assert [a["approved"] for a in log] == [1]  # foreign card isn't attributed to the trial
