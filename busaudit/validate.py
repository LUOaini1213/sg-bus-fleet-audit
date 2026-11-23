"""Asset-data validation rules for the SYNTHETIC fleet records.

Each rule takes plain tables and returns the rows that break it. Identifiers are compared after trimming white
space and upper-casing, because 'bus-0123 ' and 'BUS-0123' are the same asset typed twice.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from . import config as C


def norm_id(s) -> str:
    return str(s).strip().upper()


def _blank(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip() == ""


def duplicate_asset_ids(register: pd.DataFrame) -> pd.DataFrame:
    """Asset IDs that are attached to more than one registration number."""
    r = register.assign(asset_id=register["asset_id"].map(norm_id))
    n = r.groupby("asset_id")["registration"].nunique()
    out = r[r["asset_id"].isin(n[n > 1].index)][["asset_id", "registration"]].drop_duplicates()
    return out.sort_values(["asset_id", "registration"]).reset_index(drop=True)


def dual_operator(register: pd.DataFrame) -> pd.DataFrame:
    """Registration numbers recorded under more than one operator in the same register."""
    n = register.groupby("registration")["operator_id"].nunique()
    out = register[register["registration"].isin(n[n > 1].index)]
    return out[["registration", "asset_id", "operator_id", "depot_id"]].sort_values(["registration", "operator_id"]).reset_index(drop=True)


def _pm_sorted(pm: pd.DataFrame) -> pd.DataFrame:
    d = pm.assign(asset_id=pm["asset_id"].map(norm_id), done=pd.to_datetime(pm["done_date"]))
    return d.sort_values(["asset_id", "done", "record_id"], kind="stable")


def odometer_rollbacks(pm: pd.DataFrame) -> pd.DataFrame:
    """Records whose odometer reading is below the previous reading for the same asset ID."""
    d = _pm_sorted(pm)
    prev = d.groupby("asset_id")["odometer_km"].shift()
    out = d[d["odometer_km"] < prev].assign(previous_km=prev[d["odometer_km"] < prev].astype(int))
    return out[["record_id", "asset_id", "done_date", "odometer_km", "previous_km"]].reset_index(drop=True)


def missing_signoffs(pm: pd.DataFrame) -> pd.DataFrame:
    """Records without a technician or without a supervisor sign-off (blank or white space only)."""
    out = pm[_blank(pm["technician_id"]) | _blank(pm["supervisor_id"])]
    return out[["record_id", "asset_id", "task_code", "done_date", "technician_id", "supervisor_id"]].reset_index(drop=True)


def stretched_intervals(pm: pd.DataFrame, intervals: dict, grace: float = C.GRACE) -> pd.DataFrame:
    """Completions that came later than the interval plus the grace allowance after the previous completion."""
    d = _pm_sorted(pm).sort_values(["asset_id", "task_code", "done", "record_id"], kind="stable")
    gap = d.groupby(["asset_id", "task_code"])["done"].diff().dt.days
    limit = d["task_code"].map(intervals) * (1.0 + grace)
    late = gap > limit
    out = d[late].assign(gap_days=gap[late].astype(int), ratio=(gap[late] / d.loc[late, "task_code"].map(intervals)).round(3))
    return out[["record_id", "asset_id", "task_code", "done_date", "gap_days", "ratio"]].reset_index(drop=True)


def _bus_table(buses: pd.DataFrame) -> pd.DataFrame:
    b = buses.assign(asset_id=buses["asset_id"].map(norm_id))
    return b.drop_duplicates("asset_id", keep="first")


def overdue_tasks(pm: pd.DataFrame, buses: pd.DataFrame, tasks: pd.DataFrame, ref_date: date = C.REF_DATE,
                  grace: float = C.GRACE, window_start: date = C.WINDOW_START) -> pd.DataFrame:
    """Applicable tasks whose last completion is older than the interval plus grace at the reference date.

    A task never recorded is counted from the later of the in-service date and the start of the records."""
    last = _pm_sorted(pm).groupby(["asset_id", "task_code"])["done"].max()
    rows = []
    ref = pd.Timestamp(ref_date)
    for b in _bus_table(buses).itertuples():
        for t in tasks.itertuples():
            if b.propulsion not in t.applies_to.split("|"):
                continue
            base = last.get((b.asset_id, t.task_code))
            if base is None or pd.isna(base):
                base = max(pd.Timestamp(b.in_service_date), pd.Timestamp(window_start))
            days = (ref - base).days
            if days > t.interval_days * (1.0 + grace):
                rows.append({"asset_id": b.asset_id, "task_code": t.task_code, "last_done": base.date().isoformat(),
                             "days_since": days, "ratio": round(days / t.interval_days, 3)})
    return pd.DataFrame(rows, columns=["asset_id", "task_code", "last_done", "days_since", "ratio"])


def overdue_inspections(inspections: pd.DataFrame, buses: pd.DataFrame, ref_date: date = C.REF_DATE,
                        interval_days: int = C.INSPECTION_INTERVAL_DAYS) -> pd.DataFrame:
    """Buses whose last periodic inspection (or in-service date, if never inspected) is more than six months back."""
    i = inspections.assign(asset_id=inspections["asset_id"].map(norm_id), d=pd.to_datetime(inspections["inspection_date"]))
    last = i.groupby("asset_id")["d"].max()
    ref = pd.Timestamp(ref_date)
    rows = []
    for b in _bus_table(buses).itertuples():
        base = last.get(b.asset_id)
        if base is None or pd.isna(base):
            base = pd.Timestamp(b.in_service_date)
        days = (ref - base).days
        if days > interval_days:
            rows.append({"asset_id": b.asset_id, "last_inspection": base.date().isoformat(), "days_since": days})
    return pd.DataFrame(rows, columns=["asset_id", "last_inspection", "days_since"])


def orphan_records(records: pd.DataFrame, register: pd.DataFrame) -> pd.DataFrame:
    """Asset IDs that have records but no row in the register."""
    known = set(register["asset_id"].map(norm_id))
    ids = records["asset_id"].map(norm_id)
    out = ids[~ids.isin(known)].value_counts().rename_axis("asset_id").reset_index(name="records")
    return out.sort_values("asset_id").reset_index(drop=True)


def spares_ratio(register: pd.DataFrame, packages: pd.DataFrame, scheduled_col: str = "scheduled_buses_after",
                 band: tuple = C.SPARES_BAND) -> pd.DataFrame:
    """Spare buses held against each package, as a ratio of its scheduled buses, with a flag outside the band."""
    spare = register[register["status"].isin(["SPARE", "TRANSITION_SPARE"])].groupby("package_id").size()
    out = packages[["package_id", scheduled_col]].rename(columns={scheduled_col: "scheduled"}).copy()
    out["spares"] = out["package_id"].map(spare).fillna(0).astype(int)
    out["ratio"] = (out["spares"] / out["scheduled"]).round(4)
    out["breach"] = (out["ratio"] < band[0]) | (out["ratio"] > band[1])
    return out


def spares_not_returned(transfers: pd.DataFrame, ref_date: date = C.REF_DATE) -> pd.DataFrame:
    """Temporary spares whose expected return date has passed without a completed return transfer."""
    t = transfers.assign(asset_id=transfers["asset_id"].map(norm_id))
    lent = t[(t["reason"] == "TRANSITION_SPARE") & (t["expected_return_date"] != "")]
    back = t[(t["reason"] == "TRANSITION_SPARE_RETURN") & ~_blank(t["receive_date"])]
    returned = back.groupby("asset_id")["release_date"].max()
    rows = []
    for r in lent.itertuples():
        came_back = r.asset_id in returned.index and returned[r.asset_id] >= r.release_date
        if not came_back and r.expected_return_date < ref_date.isoformat():
            rows.append({"transfer_id": r.transfer_id, "asset_id": r.asset_id, "to_operator": r.to_operator,
                         "expected_return_date": r.expected_return_date})
    return pd.DataFrame(rows, columns=["transfer_id", "asset_id", "to_operator", "expected_return_date"])


def run_all(t: dict) -> dict[str, pd.DataFrame]:
    intervals = dict(zip(t["pm_tasks"]["task_code"], t["pm_tasks"]["interval_days"]))
    return {
        "duplicate_asset_id": duplicate_asset_ids(t["register_after"]),
        "dual_operator": dual_operator(t["register_after"]),
        "odometer_rollback": odometer_rollbacks(t["pm_records"]),
        "missing_signoff": missing_signoffs(t["pm_records"]),
        "stretched_interval": stretched_intervals(t["pm_records"], intervals),
        "overdue_task": overdue_tasks(t["pm_records"], t["buses"], t["pm_tasks"]),
        "inspection_overdue": overdue_inspections(t["inspections"], t["buses"]),
        "orphan_records": orphan_records(t["pm_records"], t["register_after"]),
        "spares_ratio_breach": (lambda s: s[s["breach"]].reset_index(drop=True))(spares_ratio(t["register_after"], t["packages"])),
        "spare_not_returned": spares_not_returned(t["transfers"]),
    }


# rule -> (planted problem type, columns that identify one problem)
SCORING = {
    "duplicate_asset_id": ("DUPLICATE_ASSET_ID", ["asset_id"]),
    "dual_operator": ("DUAL_OPERATOR", ["registration"]),
    "odometer_rollback": ("ODOMETER_ROLLBACK", ["record_id"]),
    "missing_signoff": ("MISSING_SIGNOFF", ["record_id"]),
    "stretched_interval": ("STRETCHED_INTERVAL", ["record_id"]),
    "overdue_task": ("OVERDUE_TASK", ["asset_id", "task_code"]),
    "inspection_overdue": ("INSPECTION_OVERDUE", ["asset_id"]),
    "spares_ratio_breach": ("SPARES_RATIO_BREACH", ["package_id"]),
    "spare_not_returned": ("SPARE_NOT_RETURNED", ["asset_id"]),
    "transfer_no_receipt": ("TRANSFER_NO_RECEIPT", ["registration"]),
    "moved_without_transfer": ("MOVED_WITHOUT_TRANSFER", ["registration"]),
    "missing_after": ("MISSING_AFTER", ["registration"]),
}


def score(findings: dict[str, pd.DataFrame], key: pd.DataFrame, grace: float = C.GRACE) -> list[dict]:
    """Compare what each rule found with what was planted: hits, misses and false alarms, counted per problem.

    A planted late task whose lateness is inside the grace allowance is a miss 'by design': the regime permits it,
    so no rule can report it. False alarms are split by whether the asset ID involved is a planted duplicate."""
    dup_ids = set(key[key["type"] == "DUPLICATE_ASSET_ID"]["asset_id"].map(norm_id))
    out = []
    for rule, (kind, cols) in SCORING.items():
        found = findings[rule].drop_duplicates(cols)
        planted = key[key["type"] == kind]
        f = set(map(tuple, found[cols].astype(str).to_numpy()))
        p = set(map(tuple, planted[cols].astype(str).to_numpy()))
        within = set()
        if kind in ("OVERDUE_TASK", "STRETCHED_INTERVAL"):
            w = planted[planted["magnitude"].astype(float) <= 1.0 + grace]
            within = set(map(tuple, w[cols].astype(str).to_numpy()))
        false = f - p
        if "asset_id" in found.columns:
            lookup = {tuple(r): norm_id(a) for r, a in zip(found[cols].astype(str).to_numpy(), found["asset_id"])}
            false_dup = {x for x in false if lookup.get(x) in dup_ids}
        else:
            false_dup = set()
        out.append({"rule": rule, "planted_type": kind, "planted": len(p), "hits": len(f & p),
                    "misses": len(p - f), "misses_within_grace": len((p - f) & within),
                    "misses_unexplained": len((p - f) - within), "false_alarms": len(false),
                    "false_alarms_from_duplicate_ids": len(false_dup),
                    "false_alarms_other": len(false - false_dup)})
    return out
