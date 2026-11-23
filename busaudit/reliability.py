"""Simple reliability measures on the SYNTHETIC defect records.

The defect rates were put into the generator by hand (config.DEFECT_*), so the shapes these measures show are the
generator's assumptions coming back out. They demonstrate the calculation; they are not findings about any fleet.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from . import config as C
from .validate import norm_id

AGE_BANDS = [(0, 1, "under 1"), (1, 5, "1 to 4"), (5, 10, "5 to 9"), (10, 14, "10 to 13"), (14, 99, "14 and over")]


def age_band(age: float) -> str:
    for lo, hi, name in AGE_BANDS:
        if lo <= age < hi:
            return name
    return AGE_BANDS[-1][2]


def age_on(in_service: date, d: date) -> int:
    """Whole years in service on date d."""
    return int((d - in_service).days // 365.25)


def exposure(buses: pd.DataFrame, start: date = C.WINDOW_START, end: date = C.REF_DATE,
             utilisation: float = C.UTILISATION) -> pd.DataFrame:
    """Distance run by each bus in the period, split by its age in whole years: days in service x average daily
    distance x utilisation. One row per bus and age."""
    rows = []
    for b in buses.itertuples():
        ins = date.fromisoformat(b.in_service_date)
        seg = max(start, ins)
        while seg <= end:
            age = age_on(ins, seg)
            seg_end = min(end, ins + timedelta(days=int((age + 1) * 365.25) - 1))
            if seg_end < seg:
                seg_end = seg
            days = (seg_end - seg).days + 1
            rows.append({"registration": b.registration, "asset_id": norm_id(b.asset_id), "propulsion": b.propulsion,
                         "age": age, "age_band": age_band(age), "days": days,
                         "km": days * b.avg_daily_km * utilisation})
            seg = seg_end + timedelta(days=1)
    return pd.DataFrame(rows)


def mdbf(km: float, failures: int):
    """Mean distance between failures: distance run divided by the number of in-service failures (None if none)."""
    return None if failures == 0 else km / failures


def repeat_flags(defects: pd.DataFrame, window_days: int = C.REPEAT_WINDOW_DAYS) -> pd.Series:
    """True for a defect on the same asset and system reported within `window_days` after the previous one."""
    d = defects.assign(a=defects["asset_id"].map(norm_id), t=pd.to_datetime(defects["reported_date"]))
    d = d.sort_values(["a", "system", "t", "defect_id"], kind="stable")
    gap = d.groupby(["a", "system"])["t"].diff().dt.days
    return (gap <= window_days).reindex(defects.index)


def with_bus(defects: pd.DataFrame, buses: pd.DataFrame) -> pd.DataFrame:
    """Defects with the propulsion and age band of the bus at the report date (first match on a shared asset ID)."""
    b = buses.assign(asset_id=buses["asset_id"].map(norm_id)).drop_duplicates("asset_id").set_index("asset_id")
    d = defects.assign(asset_id=defects["asset_id"].map(norm_id))
    d["propulsion"] = d["asset_id"].map(b["propulsion"])
    ins = d["asset_id"].map(b["in_service_date"])
    d["age"] = [age_on(date.fromisoformat(i), date.fromisoformat(r)) for i, r in zip(ins, d["reported_date"])]
    d["age_band"] = d["age"].map(age_band)
    d["repeat"] = repeat_flags(defects).to_numpy()
    return d


def by_group(defects_b: pd.DataFrame, expo: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per group: distance, defects, in-service failures, repeat defects, MDBF and defects per 100,000 km."""
    km = expo.groupby(col)["km"].sum()
    g = defects_b.groupby(col)
    out = pd.DataFrame({"km": km, "defects": g.size(), "in_service_failures": g["in_service_failure"].apply(lambda s: int((s == "Y").sum())),
                        "repeat_defects": g["repeat"].sum()}).fillna(0)
    for c in ("defects", "in_service_failures", "repeat_defects"):
        out[c] = out[c].astype(int)
    out["mdbf_km"] = [mdbf(k, f) for k, f in zip(out["km"], out["in_service_failures"])]
    out["defects_per_100k_km"] = out["defects"] / out["km"] * 100000.0
    out["repeat_rate"] = [r / d if d else 0.0 for r, d in zip(out["repeat_defects"], out["defects"])]
    return out.reset_index().rename(columns={"index": col})
