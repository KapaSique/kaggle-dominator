"""Scan open Kaggle competitions for medal value, freshness, and entry status.

Usage:
  bash scripts/kpy scripts/scan_fronts.py              # medal-awarding, still open
  bash scripts/kpy scripts/scan_fronts.py --all        # include non-medal (marked M=-)
  bash scripts/kpy scripts/scan_fronts.py --entered    # only competitions you joined

Columns: left = days to deadline, age = days since launch (small = unsettled frontier),
teams now, medal cutoffs (worst rank that still earns gold/silver/bronze at TODAY's team
count; the field grows until the deadline), M = awards_points, open = new entrants still
allowed, K = notebook-only submissions, d/day = daily submission limit, you = your rank.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_common import api, aware, days_between, medal_ranks, now, slug_of  # noqa: E402


def collect(client, entered_only: bool):
    """Page the listing sorted by latest deadline and stop once a page is fully closed."""
    seen, rows, t = set(), [], now()
    for page in range(1, 10):
        kwargs = {"page": page, "sort_by": "latestDeadline"}
        if entered_only:
            kwargs["group"] = "entered"
        try:
            response = client.competitions_list(**kwargs)
        except Exception as error:  # network hiccups should not hide what was already found
            print(f"warning: page {page} failed: {error}", file=sys.stderr)
            break
        comps = getattr(response, "competitions", None) or []
        if not comps:
            break
        for comp in comps:
            slug = slug_of(comp.ref)
            if slug not in seen:
                seen.add(slug)
                rows.append(comp)
        deadlines = [aware(c.deadline) for c in comps if c.deadline is not None]
        if deadlines and max(deadlines) < t:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="include competitions that award no medals")
    parser.add_argument("--entered", action="store_true", help="only competitions you have joined")
    args = parser.parse_args()

    client = api()
    t = now()
    table = []
    for comp in collect(client, args.entered):
        deadline = aware(comp.deadline)
        if deadline is None or deadline < t:
            continue
        medal = bool(comp.awards_points)
        if not medal and not args.all:
            continue
        entry = aware(comp.new_entrant_deadline)
        cut = medal_ranks(comp.team_count)
        table.append(
            (
                days_between(deadline, t),
                deadline.strftime("%Y-%m-%d"),
                days_between(t, comp.enabled_date),
                comp.team_count or 0,
                f"{cut['gold']}/{cut['silver']}/{cut['bronze']}",
                "Y" if medal else "-",
                "Y" if entry is None or entry > t else "NO",
                "Y" if comp.is_kernels_submissions_only else "-",
                comp.max_daily_submissions,
                comp.user_rank or "",
                slug_of(comp.ref),
                comp.category,
                comp.reward,
            )
        )
    table.sort(key=lambda row: row[0])
    print(f"{'left':>6} {'deadline':<10} {'age':>6} {'teams':>6} {'g/s/b ranks':<14} M  open K  d/day {'you':>5}  slug  [category | reward]")
    for r in table:
        print(
            f"{r[0]:>6} {r[1]:<10} {str(r[2]):>6} {r[3]:>6} {r[4]:<14} {r[5]}  {r[6]:<4} {r[7]}  {str(r[8]):>5} {str(r[9]):>5}  "
            f"{r[10]}  [{r[11]} | {r[12]}]"
        )
    if not table:
        print("(no open competitions matched)")
    print("\nNext: bash scripts/kpy scripts/front_card.py <slug>   # live cutoffs, plateau, limits, your position")


if __name__ == "__main__":
    main()
