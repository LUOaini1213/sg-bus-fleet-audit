"""A very small fault-tree calculator and a preventive-action tracker for the worked SYNTHETIC incident.

A tree is nested dictionaries: {"gate": "OR" | "AND", "name": ..., "children": [...]} or a basic event
{"event": id, "p": probability}. Basic events are treated as independent. The probabilities in the worked
example are ILLUSTRATIVE placeholders, chosen only to show the arithmetic.
"""
from __future__ import annotations

from datetime import date
from itertools import product


def probability(node: dict) -> float:
    """Top-event probability with independent basic events: AND multiplies, OR is one minus the product of complements."""
    if "event" in node:
        return float(node["p"])
    ps = [probability(c) for c in node["children"]]
    out = 1.0
    if node["gate"] == "AND":
        for p in ps:
            out *= p
        return out
    if node["gate"] == "OR":
        for p in ps:
            out *= (1.0 - p)
        return 1.0 - out
    raise ValueError(f"unknown gate {node['gate']}")


def cut_sets(node: dict) -> list[frozenset]:
    """Minimal cut sets: the smallest combinations of basic events that produce the top event."""
    if "event" in node:
        return [frozenset([node["event"]])]
    parts = [cut_sets(c) for c in node["children"]]
    if node["gate"] == "OR":
        sets = [s for p in parts for s in p]
    else:
        sets = [frozenset().union(*combo) for combo in product(*parts)]
    sets = sorted(set(sets), key=lambda s: (len(s), sorted(s)))
    return [s for s in sets if not any(o < s for o in sets)]


def tracker_status(actions: list[dict], today: date) -> dict:
    """Count preventive actions by state. An action is overdue if it is not closed and its due date has passed;
    'closed' needs a closing date and 'verified' needs an effectiveness check on top of that."""
    out = {"total": len(actions), "open": 0, "overdue": 0, "closed": 0, "verified": 0}
    for a in actions:
        if a["closed_date"]:
            out["closed"] += 1
            if a["effectiveness_checked"] == "Y":
                out["verified"] += 1
        else:
            out["open"] += 1
            if date.fromisoformat(a["due_date"]) < today:
                out["overdue"] += 1
    return out
