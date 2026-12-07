"""Card-number helpers.

Issued numbers use the prefix ``94``. Major industry identifier 9 is reserved for
national assignment and is not used by the card networks, so an issued number can
never collide with a real card.
"""
from __future__ import annotations

import secrets

ISSUER_PREFIX = "94"


def luhn_check_digit(partial: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(partial)):
        d = int(ch)
        if i % 2 == 0:  # these positions get doubled once the check digit is appended
            d = 2 * d - 9 if d > 4 else 2 * d
        total += d
    return str((10 - total % 10) % 10)


def luhn_valid(number: str) -> bool:
    return number.isdigit() and len(number) >= 12 and luhn_check_digit(number[:-1]) == number[-1]


def generate_number(length: int = 16) -> str:
    body = ISSUER_PREFIX + "".join(secrets.choice("0123456789") for _ in range(length - len(ISSUER_PREFIX) - 1))
    return body + luhn_check_digit(body)


def normalize_number(raw: str) -> str:
    return "".join(ch for ch in raw if ch.isdigit())


def is_issuer_number(number: str) -> bool:
    return number.startswith(ISSUER_PREFIX) and luhn_valid(number)


def expiry(month: int, year: int) -> str:
    """MM/YY, as typed into a checkout form."""
    return f"{month:02d}/{year % 100:02d}"


def last4(number: str) -> str:
    return number[-4:] if len(number) >= 4 else ""
