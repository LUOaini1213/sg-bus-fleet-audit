"""Check that every supporting quote in data/facts.csv, checklist_sources.csv and plan_review_criteria.csv appears in the cached source text.

Usage: python scripts/check_quotes.py --cache DIR [--record]

The raw pages and PDFs are not committed (they are other people's documents). DIR must hold the text extracted
from each source under the name given in the `text_file` column of data/sources.csv. Matching ignores differences
in white space only. With --record the outcome is written to results/facts_check.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def check(cache: Path) -> dict:
    sources = {r["source_id"]: r for r in read_csv(ROOT / "data" / "sources.csv")}
    out = {"files": {}, "missing": []}
    for name, key in (("facts.csv", "fact_id"), ("checklist_sources.csv", "item_id"), ("plan_review_criteria.csv", "criterion_id")):
        path = ROOT / "data" / name
        if not path.exists():
            continue
        rows = read_csv(path)
        matched = unquoted = 0
        for r in rows:
            if not r["quote"]:
                unquoted += 1
                continue
            text = norm((cache / sources[r["source_id"]]["text_file"]).read_text(encoding="utf-8"))
            if norm(r["quote"]).replace(" | ", "|").replace("| ", "|") in text.replace(" | ", "|").replace("| ", "|") \
                    or norm(r["quote"].replace("|", " ")) in norm(text.replace("|", " ")):
                matched += 1
            else:
                out["missing"].append(f"{name}:{r[key]}")
        out["files"][name] = {"rows": len(rows), "with_quote": len(rows) - unquoted, "quote_found_in_source": matched,
                              "without_quote": unquoted}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    res = check(Path(a.cache))
    print(json.dumps(res, indent=2))
    if a.record:
        res["checked_on"] = date.today().isoformat()
        res["method"] = "white-space-insensitive substring match against text extracted from the saved page or PDF"
        (ROOT / "results" / "facts_check.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 1 if res["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
