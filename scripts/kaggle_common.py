"""Shared helpers for the kaggle-dominator scripts (stdlib + the kaggle package only)."""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import math
import os
import sys
import warnings

UTC = dt.timezone.utc


def api():
    """Authenticated KaggleApi with the outdated-version banner suppressed."""
    warnings.filterwarnings("ignore")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi

        client = KaggleApi()
        client.authenticate()
    return client


def now() -> dt.datetime:
    return dt.datetime.now(UTC)


def aware(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def days_between(later, earlier):
    if later is None or earlier is None:
        return None
    return round((aware(later) - aware(earlier)).total_seconds() / 86400, 1)


def medal_ranks(teams: int | None) -> dict:
    """Kaggle progression-system cutoffs: the worst rank that still earns each medal."""
    if not teams:
        return {"gold": None, "silver": None, "bronze": None}
    if teams < 100:
        return {
            "gold": max(1, math.floor(teams * 0.10)),
            "silver": max(1, math.floor(teams * 0.20)),
            "bronze": max(1, math.floor(teams * 0.40)),
        }
    if teams < 250:
        return {"gold": 10, "silver": math.floor(teams * 0.20), "bronze": math.floor(teams * 0.40)}
    gold = 10 + math.floor(teams * 0.002)
    if teams < 1000:
        return {"gold": gold, "silver": 50, "bronze": 100}
    return {"gold": gold, "silver": math.floor(teams * 0.05), "bronze": math.floor(teams * 0.10)}


def slug_of(ref: str) -> str:
    return ref.rstrip("/").split("/")[-1]


def find_competition(client, slug: str):
    """Exact-slug lookup via search (the list endpoint has no get-by-slug)."""
    for term in (slug, slug.replace("-", " ")):
        response = client.competitions_list(search=term)
        for comp in getattr(response, "competitions", None) or []:
            if slug_of(comp.ref) == slug:
                return comp
    for group in ("entered", None):
        for page in (1, 2, 3):
            response = client.competitions_list(group=group, page=page)
            comps = getattr(response, "competitions", None) or []
            for comp in comps:
                if slug_of(comp.ref) == slug:
                    return comp
            if not comps:
                break
    return None


def die(message: str, code: int = 2):
    print(message, file=sys.stderr)
    sys.exit(code)


def username() -> str | None:
    return os.environ.get("KAGGLE_USERNAME")
