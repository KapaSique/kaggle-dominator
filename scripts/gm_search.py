"""Search the winning-methods corpus instead of reading it (gm-methods.md alone is ~800 KB).

Usage:
  python3 scripts/gm_search.py "pseudo label noisy student"            # top 8 hits, compact
  python3 scripts/gm_search.py "santa tsp lkh" --domain optimization --top 5
  python3 scripts/gm_search.py "hill climbing" --full --top 2           # whole entries
  python3 scripts/gm_search.py --domains                                # list domains

Searches: gm-methods.md (462 methods, 15 domains), doctrine-and-antipatterns.md
(principles with "Inverts when", anti-patterns with cheap detection), gm-profiles.md
(how named grandmasters work), and measured-lessons.md (this account's measured rules).
Ranking: every query term must appear somewhere in the entry (prefix match); title and
trigger hits weigh more. Output gives file:line so you can open just that entry.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "references")
SOURCES = {
    "gm-methods.md": "method",
    "doctrine-and-antipatterns.md": "doctrine",
    "gm-profiles.md": "profile",
    "measured-lessons.md": "measured",
}
FIELD = re.compile(
    r"^\*\*(Mechanism|Evidence|Trigger|Pitfall|Why|Inverts when|Detection|Claim|Scope/limits|"
    r"What happens|Cheap check|Fix|Signature moves|Study these)\.\*\*\s*(.*)"
)
LABELS = ("Trigger", "Claim", "What happens", "Inverts when", "Pitfall", "Cheap check", "Signature moves")


def entries():
    for name, kind in SOURCES.items():
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            continue
        domain, current, field = "", None, None
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if line.startswith("## ") and kind != "measured":
                    if current:
                        yield current
                        current = None
                    domain = line[3:].strip()
                elif line.startswith("### ") or (kind == "measured" and line.startswith("## ")):
                    if current:
                        yield current
                    field = None
                    current = {"file": name, "kind": kind, "line": number, "domain": domain,
                               "title": line.lstrip("#").strip(), "body": [], "fields": {}}
                elif current is not None:
                    current["body"].append(line.rstrip("\n"))
                    match = FIELD.match(line)
                    if match:
                        field = match.group(1)
                        current["fields"][field] = match.group(2).strip()
                    elif field and line.strip() and not line.lstrip().startswith(("-", "|", "```", "1.")):
                        current["fields"][field] += " " + line.strip()  # wrapped continuation
                    else:
                        field = None
        if current:
            yield current


def score(entry, terms):
    title = entry["title"].lower()
    trigger = (entry["fields"].get("Trigger", "") + " " + entry["fields"].get("Inverts when", "")).lower()
    body = " ".join(entry["body"]).lower() + " " + entry["domain"].lower()
    total = 0.0
    for term in terms:
        pattern = re.compile(r"\b" + re.escape(term))
        hits_title = len(pattern.findall(title))
        hits_trigger = len(pattern.findall(trigger))
        hits_body = len(pattern.findall(body))
        if not (hits_title or hits_trigger or hits_body):
            return 0.0
        total += 3 * min(hits_title, 2) + 2 * min(hits_trigger, 3) + min(hits_body, 5) ** 0.5
    if entry["kind"] == "measured":
        total *= 1.3  # account-measured evidence outranks literature when both match
    return total


def clip(text: str, width: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= width else text[: width - 1] + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--domain", help="substring of a domain/section name, e.g. 'tabular', 'simulation'")
    parser.add_argument("--kind", choices=sorted(set(SOURCES.values())))
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--full", action="store_true", help="print whole entries")
    parser.add_argument("--domains", action="store_true", help="list domains and counts")
    args = parser.parse_args()

    all_entries = list(entries())
    if args.domains:
        counts = {}
        for e in all_entries:
            counts[(e["file"], e["domain"])] = counts.get((e["file"], e["domain"]), 0) + 1
        for (file, domain), n in counts.items():
            print(f"{n:>4}  {file}  ::  {domain}")
        return
    terms = [t for t in re.split(r"[^\w+-]+", args.query.lower()) if len(t) > 1]
    if not terms:
        sys.exit("give a query, e.g.: python3 scripts/gm_search.py \"adversarial validation drift\"")
    pool = [
        e for e in all_entries
        if (not args.domain or args.domain.lower() in e["domain"].lower())
        and (not args.kind or e["kind"] == args.kind)
    ]
    ranked = sorted(((score(e, terms), e) for e in pool), key=lambda x: -x[0])
    ranked = [(s, e) for s, e in ranked if s > 0][: args.top]
    if not ranked:
        print("no entry contains every term; try fewer or broader terms")
        return
    for s, e in ranked:
        print(f"[{e['kind']}] {e['title']}")
        where = f"references/{e['file']}:{e['line']}"
        print(f"  where: {where}  ({e['domain']})" if e["domain"] else f"  where: {where}")
        if args.full:
            print("\n".join("  " + line for line in e["body"] if line.strip()))
        else:
            f = e["fields"]
            for label in LABELS:
                if label in f:
                    print(f"  {label.lower()}: {clip(f[label], 260)}")
            if not any(k in f for k in LABELS):
                print(f"  {clip(' '.join(e['body']), 300)}")
        print()


if __name__ == "__main__":
    main()
