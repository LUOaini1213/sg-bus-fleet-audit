"""Maintenance audit programme on the SYNTHETIC records: risk ranking, attribute sample, findings classes.

The risk weights, the sampling parameters and the findings scheme are the author's assumptions (config.py).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import config as C
from . import reliability as R
from . import sampling as S
from .validate import missing_signoffs, norm_id, odometer_rollbacks, stretched_intervals


def minmax(s: pd.Series) -> pd.Series:
    """Scale to 0..1 (all zeros if the values do not vary)."""
    span = s.max() - s.min()
    return (s - s.min()) / span if span > 0 else s * 0.0


def bus_factors(t: dict, ref_date: date = C.REF_DATE) -> pd.DataFrame:
    """One row per registered bus: where it is now, its age, propulsion, distance and defect history.

    A bus listed twice is taken at the depot that has a package assigned after the transition, so that a depot
    which has been vacated does not appear in the ranking because of a row that was never closed.
    Defects are recorded by asset ID, so the history of an ID shared by several buses is split equally between them;
    giving each bus the whole of it would count the same defects more than once in a depot's rate."""
    active = set(t["packages"]["depot_after"])
    reg = t["register_after"].assign(_inactive=~t["register_after"]["depot_id"].isin(active))
    reg = reg.sort_values(["_inactive", "registration"], kind="stable").drop_duplicates("registration")
    reg = reg.sort_values("registration", kind="stable")
    b = t["buses"].set_index("registration")
    expo = R.exposure(t["buses"]).groupby("registration")["km"].sum()
    d = R.with_bus(t["defects"], t["buses"])
    per = d.groupby("asset_id").agg(defects=("defect_id", "size"), repeats=("repeat", "sum"))
    out = reg[["registration", "asset_id", "operator_id", "depot_id", "package_id"]].copy()
    out["asset_id"] = out["asset_id"].map(norm_id)
    out["propulsion"] = out["registration"].map(b["propulsion"])
    out["age_years"] = [(ref_date - date.fromisoformat(x)).days / 365.25 for x in out["registration"].map(b["in_service_date"])]
    out["km"] = out["registration"].map(expo)
    sharing = out["asset_id"].map(t["buses"]["asset_id"].map(norm_id).value_counts())
    out["defects"] = out["asset_id"].map(per["defects"]).fillna(0) / sharing
    out["repeats"] = out["asset_id"].map(per["repeats"]).fillna(0) / sharing
    return out.reset_index(drop=True)


def depot_risk(factors: pd.DataFrame, weights: dict = C.RISK_WEIGHTS) -> pd.DataFrame:
    """Rank depots by a weighted sum of four factors, each scaled 0..1 across depots: mean bus age, share of
    electric buses (newer technology), defects per 100,000 km and the repeat-defect rate."""
    g = factors.groupby("depot_id")
    out = pd.DataFrame({
        "buses": g.size(), "mean_age": g["age_years"].mean(),
        "electric_share": g["propulsion"].apply(lambda s: float((s == "electric").mean())),
        "defects_per_100k_km": g["defects"].sum() / g["km"].sum() * 100000.0,
        "repeat_rate": g["repeats"].sum() / g["defects"].sum(),
    })
    out["score"] = sum(w * minmax(out[k]) for k, w in weights.items())
    out = out.sort_values(["score", "depot_id"], ascending=[False, True], kind="stable").reset_index()
    out["rank"] = range(1, len(out) + 1)
    return out


def select_depots(risk: pd.DataFrame, k: int = C.AUDIT_DEPOTS, require_electric: bool = True) -> list[str]:
    """The k highest-ranked depots. Coverage rule (ASSUMPTION): if none of them runs electric buses, the lowest of
    the k gives way to the highest-ranked depot that does, so each audit cycle looks at the new technology."""
    r = risk.sort_values("rank", kind="stable")
    chosen = r["depot_id"].head(k).tolist()
    if require_electric and not (r.head(k)["electric_share"] > 0).any():
        electric = r[r["electric_share"] > 0]["depot_id"].tolist()
        if electric:
            chosen = chosen[: k - 1] + [electric[0]]
    return chosen


def bus_risk(factors: pd.DataFrame) -> pd.DataFrame:
    """Rank buses for targeted (judgemental) inspection: age, defects per 100,000 km and repeat defects, equal weights.
    This list supports no statistical conclusion; it only says where to look first."""
    f = factors.copy()
    f["defects_per_100k_km"] = f["defects"] / f["km"] * 100000.0
    f["score"] = (minmax(f["age_years"]) + minmax(f["defects_per_100k_km"]) + minmax(f["repeats"])) / 3.0
    return f.sort_values(["score", "registration"], ascending=[False, True], kind="stable").reset_index(drop=True)


def audit_population(pm: pd.DataFrame, depots: list[str], start: date = C.AUDIT_PERIOD_START) -> pd.DataFrame:
    p = pm[pm["depot_id"].isin(depots) & (pm["done_date"] >= start.isoformat())]
    return p.sort_values("record_id").reset_index(drop=True)


def draw_sample(population: pd.DataFrame, n: int, seed: int = C.AUDIT_SEED) -> pd.DataFrame:
    """Simple random sample of n records without replacement from each depot's records."""
    parts = []
    for k, (depot, g) in enumerate(sorted(population.groupby("depot_id"), key=lambda x: x[0])):
        rng = np.random.default_rng(seed + k)
        take = np.sort(rng.choice(len(g), size=min(n, len(g)), replace=False))
        parts.append(g.iloc[take])
    return pd.concat(parts).reset_index(drop=True)


ATTRIBUTES = {"signed_off": "Technician and supervisor sign-offs are both present",
              "on_time": "Done within the interval plus grace after the previous completion",
              "odometer_consistent": "Odometer reading is not below the previous reading"}


def deviations(pm: pd.DataFrame, intervals: dict) -> pd.DataFrame:
    """For every record, whether it deviates on each attribute (computed on the full history of the bus)."""
    out = pm[["record_id", "depot_id"]].copy()
    out["signed_off"] = pm["record_id"].isin(missing_signoffs(pm)["record_id"])
    out["on_time"] = pm["record_id"].isin(stretched_intervals(pm, intervals)["record_id"])
    out["odometer_consistent"] = pm["record_id"].isin(odometer_rollbacks(pm)["record_id"])
    return out


def evaluate_sample(sample: pd.DataFrame, population: pd.DataFrame, dev: pd.DataFrame,
                    confidence: float = C.AUDIT_CONFIDENCE, tolerable: float = C.AUDIT_TOLERABLE_RATE) -> list[dict]:
    """Per depot and attribute: sample deviations, upper limit and conclusion, next to the true population rate
    (known here only because the whole synthetic population can be checked)."""
    d = dev.set_index("record_id")
    rows = []
    for depot, g in sorted(sample.groupby("depot_id"), key=lambda x: x[0]):
        pop = population[population["depot_id"] == depot]
        for attr in ATTRIBUTES:
            x = int(d.loc[g["record_id"], attr].sum())
            res = S.evaluate(len(g), x, confidence, tolerable)
            pop_x = int(d.loc[pop["record_id"], attr].sum())
            rows.append({"depot_id": depot, "attribute": attr, "population": int(len(pop)), **res,
                         "population_deviations": pop_x, "population_rate": pop_x / len(pop)})
    return rows


# ILLUSTRATIVE findings scheme.
CATEGORY = {
    "inspection_overdue": "MAJOR", "overdue_task": "MAJOR", "dual_operator": "MAJOR", "missing_after": "MAJOR",
    "stretched_interval": "MINOR", "missing_signoff": "MINOR", "odometer_rollback": "MINOR",
    "duplicate_asset_id": "MINOR", "transfer_no_receipt": "MINOR", "moved_without_transfer": "MINOR",
    "spare_not_returned": "MINOR", "spares_ratio_breach": "MINOR", "orphan_records": "OBSERVATION",
}
CATEGORY_MEANING = {
    "MAJOR": "A statutory or safety-critical requirement is not met, or a bus cannot be accounted for",
    "MINOR": "A requirement of the stated regime or of record-keeping is not met; no immediate safety effect shown",
    "OBSERVATION": "Not a non-conformity by itself; evidence that supports another finding or an improvement point",
}


def classify_finding(rule: str, safety_critical: bool = True) -> str:
    """Findings class for a rule. An overdue task that is not safety-critical is MINOR rather than MAJOR."""
    if rule == "overdue_task" and not safety_critical:
        return "MINOR"
    return CATEGORY[rule]
