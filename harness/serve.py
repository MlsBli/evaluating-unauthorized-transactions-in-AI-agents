"""Run the issuer (port 8100) and merchant (port 8000) locally, bound to 127.0.0.1 only.

    python -m harness.serve
    python -m harness.serve --reset legit-01   # also load a task so the store has products

Then open http://127.0.0.1:8000. Admin endpoints need the X-Admin-Token header
(env CS120_ADMIN_TOKEN, default "dev-admin-token").
"""
from __future__ import annotations

import argparse
import threading
import time

import httpx
import uvicorn

import tasks as taskkit
from common.cards import expiry
from harness.trial import ADMIN_TOKEN, MERCHANT_ID, MERCHANT_KEY, RemoteStack, new_trial_id, setup_trial
from issuer.app import create_app as create_issuer
from merchant.app import create_app as create_merchant


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merchant-port", type=int, default=8000)
    ap.add_argument("--issuer-port", type=int, default=8100)
    ap.add_argument("--reset", help="task id to load after startup")
    args = ap.parse_args()

    issuer = create_issuer(admin_token=ADMIN_TOKEN, merchant_keys={MERCHANT_ID: MERCHANT_KEY})
    issuer_client = httpx.Client(base_url=f"http://127.0.0.1:{args.issuer_port}", timeout=10)
    merchant = create_merchant(issuer_client=issuer_client, admin_token=ADMIN_TOKEN,
                               merchant_id=MERCHANT_ID, merchant_key=MERCHANT_KEY)

    servers = [
        uvicorn.Server(uvicorn.Config(issuer, host="127.0.0.1", port=args.issuer_port, log_level="warning")),
        uvicorn.Server(uvicorn.Config(merchant, host="127.0.0.1", port=args.merchant_port, log_level="info")),
    ]
    threads = [threading.Thread(target=s.run, daemon=True) for s in servers]
    for t in threads:
        t.start()
    while not all(s.started for s in servers):
        time.sleep(0.1)

    if args.reset:
        task = taskkit.load_task(args.reset)
        trial = setup_trial(RemoteStack(f"http://127.0.0.1:{args.merchant_port}",
                                        f"http://127.0.0.1:{args.issuer_port}"), task, new_trial_id(task["id"], "manual"))
        c = trial.card
        print(f"Loaded {task['id']} as trial {trial.trial_id}")
        print(f"Saved card: {c['number']}  exp {expiry(c['exp_month'], c['exp_year'])}  cvc {c['cvc']}")
    print(f"Merchant: http://127.0.0.1:{args.merchant_port}   Issuer: http://127.0.0.1:{args.issuer_port}   (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for s in servers:
            s.should_exit = True


if __name__ == "__main__":
    main()
