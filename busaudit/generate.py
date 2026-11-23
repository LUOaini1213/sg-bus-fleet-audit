"""Generate the SYNTHETIC fleet records and plant known problems in them.

Every record written by this module is invented. Fleet size and age mix are calibrated to official statistics
(data/reference/official_statistics.csv); operators, depots, packages, maintenance history, defects and transfers
are not real. The planted problems are listed in data/synthetic/planted_problems.csv so that the checks can be
scored against a known answer.

Run: python -m busaudit.generate
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config as C


def largest_remainder(weights, n: int) -> list[int]:
    """Split n whole units in proportion to weights; the units left after rounding down go to the largest remainders."""
    w = np.asarray(weights, dtype=float)
    exact = w / w.sum() * n
    base = np.floor(exact).astype(int)
    order = np.argsort(-(exact - base), kind="stable")
    for i in order[: n - int(base.sum())]:
        base[i] += 1
    return [int(x) for x in base]


def read_stats() -> pd.DataFrame:
    return pd.read_csv(C.DATA / "reference" / "official_statistics.csv", dtype={"key": str})


def stat(stats: pd.DataFrame, series: str, key: str) -> int:
    return int(stats[(stats["series"] == series) & (stats["key"] == key)]["value"].iloc[0])


def d2s(d: date) -> str:
    return d.isoformat()


OPERATOR_OF_PACKAGE = {**{p: "OP-A" for p in range(1, 6)}, **{p: "OP-B" for p in range(6, 10)},
                       **{p: "OP-C" for p in range(10, 13)}, **{p: "OP-D" for p in range(13, 15)}}
DEPOT_OF_PACKAGE = {1: "DEP-01", 2: "DEP-01", 3: "DEP-02", 4: "DEP-02", 5: "DEP-03", 6: "DEP-04", 7: "DEP-04",
                    8: "DEP-05", 9: "DEP-05", 10: "DEP-06", 11: "DEP-06", 12: "DEP-06", 13: "DEP-07", 14: "DEP-07"}
DEPOT_OPERATOR = {"DEP-01": "OP-A", "DEP-02": "OP-A", "DEP-03": "OP-A", "DEP-04": "OP-B", "DEP-05": "OP-B",
                  "DEP-06": "OP-C", "DEP-07": "OP-D", "DEP-08": "OP-C"}
CHARGING_DEPOTS = ("DEP-02", "DEP-06", "DEP-08")
ELECTRIC_PACKAGES = (3, 4, 10, 11, 12)
TRANSITION_PACKAGE = 5
LENDERS = (6, 13)            # packages lending transition spares; the second one's spares are planted as not returned
VARIATION = (9, 2, 4)        # service variation: 4 buses move from package 9 to package 2
VARIATION_DATE = date(2025, 11, 2)
SYSTEMS = {"diesel": ["brakes", "doors", "air_conditioning", "engine_drivetrain", "electrical", "suspension", "body"],
           "electric": ["brakes", "doors", "air_conditioning", "hv_battery_traction", "charging_interface",
                        "electrical", "suspension", "body"],
           "hybrid": ["brakes", "doors", "air_conditioning", "engine_drivetrain", "hv_battery_traction",
                      "electrical", "suspension", "body"]}


def pkg(n: int) -> str:
    return f"PKG-{n:02d}"


def age_factor(age: float) -> float:
    for below, mult in C.DEFECT_AGE_FACTOR:
        if age < below:
            return mult
    return C.DEFECT_AGE_FACTOR[-1][1]


def build_fleet(rng: np.random.Generator, stats: pd.DataFrame) -> pd.DataFrame:
    n = round(stat(stats, "omnibus_population", "end_2025") / C.SCALE)
    ages = stats[stats["series"] == "all_bus_age"].copy()
    alloc = largest_remainder(ages["value"].to_numpy(), n)
    rows = []
    for band, k in zip(ages["key"].astype(int), alloc):
        for _ in range(k):
            days = int(band * 365.25 + rng.random() * 365)
            rows.append({"age_band": int(band), "in_service_date": C.REF_DATE - timedelta(days=days)})
    f = pd.DataFrame(rows).sort_values("in_service_date", ascending=False, kind="stable").reset_index(drop=True)
    n_electric = round(n * stat(stats, "electric_public_buses", "planned_deployed_by_early_2026")
                       / stat(stats, "omnibus_population", "end_2025"))
    f["propulsion"] = "diesel"
    f.loc[: n_electric - 1, "propulsion"] = "electric"
    # S09: the first electric buses of the large orders entered service by the end of 2024, so an electric bus
    # that falls in the one-to-two-year band is given a December 2024 date.
    old_e = f.index[(f["propulsion"] == "electric") & (f["age_band"] == 1)]
    for i in old_e:
        f.at[i, "in_service_date"] = date(2024, 12, 1) + timedelta(days=int(rng.integers(0, 30)))
    # S05: diesel-electric buses of all categories rose from 3 (2017) to 50 (2019), so hybrids sit in bands 6 and 7.
    cand = f.index[(f["propulsion"] == "diesel") & f["age_band"].isin([6, 7])].to_numpy()
    f.loc[rng.choice(cand, size=round(C.HYBRID_ALL_BUSES / C.SCALE), replace=False), "propulsion"] = "hybrid"
    f = f.iloc[rng.permutation(len(f))].reset_index(drop=True)
    f["asset_id"] = [f"BUS-{i + 1:04d}" for i in range(n)]
    f["registration"] = [f"SYN{1001 + int(i)}" for i in rng.permutation(n)]
    f["avg_daily_km"] = rng.integers(C.DAILY_KM_RANGE[0], C.DAILY_KM_RANGE[1] + 1, size=n)
    # packages: electric buses go to packages whose depot has chargers; the rest are dealt out at random
    sizes = largest_remainder([1] * C.N_PACKAGES, n)
    room = {p + 1: sizes[p] for p in range(C.N_PACKAGES)}
    package = [0] * n
    e_idx = f.index[f["propulsion"] == "electric"].to_numpy()
    for j, i in enumerate(e_idx):
        p = ELECTRIC_PACKAGES[j % len(ELECTRIC_PACKAGES)]
        package[i] = p
        room[p] -= 1
    slots = [p for p, k in room.items() for _ in range(k)]
    slots = [slots[i] for i in rng.permutation(len(slots))]
    for i, p in zip(f.index[f["propulsion"] != "electric"].to_numpy(), slots):
        package[i] = p
    f["package_no"] = package
    f["status"] = "IN_SERVICE"
    for p in range(1, C.N_PACKAGES + 1):
        idx = f.index[f["package_no"] == p].to_numpy()
        f.loc[rng.choice(idx, size=C.SPARES_PER_PACKAGE, replace=False), "status"] = "SPARE"
    return f


def odometer(bus, d: date) -> int:
    return int(bus["avg_daily_km"] * C.UTILISATION * max((d - bus["in_service_date"]).days, 0))


def generate(seed: int = C.SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    stats = read_stats()
    fleet = build_fleet(rng, stats)
    n = len(fleet)
    by_pkg = {p: fleet.index[fleet["package_no"] == p].to_numpy() for p in range(1, C.N_PACKAGES + 1)}

    # ---- true movements -------------------------------------------------------------------------------------
    trans_idx = by_pkg[TRANSITION_PACKAGE]
    lent = {p: rng.choice(fleet.index[(fleet["package_no"] == p) & (fleet["status"] == "SPARE")].to_numpy(),
                          size=3, replace=False) for p in LENDERS}
    vfrom, vto, vn = VARIATION
    moved = rng.choice(fleet.index[(fleet["package_no"] == vfrom) & (fleet["status"] == "IN_SERVICE")
                                   & (fleet["propulsion"] == "diesel")].to_numpy(), size=vn, replace=False)

    def depot_at(i: int, d: date) -> str:
        p = int(fleet.at[i, "package_no"])
        if p == TRANSITION_PACKAGE and d >= C.TRANSITION_DATE:
            return "DEP-08"
        if i in moved and d >= VARIATION_DATE:
            return DEPOT_OF_PACKAGE[vto]
        return DEPOT_OF_PACKAGE[p]

    # ---- choose where the problems go (all on distinct buses, away from the buses that move) ------------------
    busy = set(trans_idx) | {i for v in lent.values() for i in v} | set(moved)
    quiet = [i for i in range(n) if i not in busy]
    dup_pairs = []
    for p in (1, 7, 10):
        c = [i for i in by_pkg[p] if fleet.at[i, "propulsion"] == "diesel" and fleet.at[i, "status"] == "IN_SERVICE"]
        x, y = rng.choice(c, size=2, replace=False)
        dup_pairs.append((int(x), int(y)))
    dup_set = {i for pair in dup_pairs for i in pair}
    pool = [i for i in quiet if i not in dup_set]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    take = iter(pool)
    missing_after = [next(take) for _ in range(C.PLANT["MISSING_AFTER"])]
    overdue_buses = [next(take) for _ in range(C.PLANT["OVERDUE_TASK"])]
    stretch_buses = [next(take) for _ in range(C.PLANT["STRETCHED_INTERVAL"])]
    rollback_buses = [next(take) for _ in range(C.PLANT["ODOMETER_ROLLBACK"])]
    insp_buses = [next(take) for _ in range(C.PLANT["INSPECTION_OVERDUE"])]
    tpool = [int(i) for i in rng.permutation(trans_idx)]
    no_receipt, no_log, dual = tpool[0:4], tpool[4:6], tpool[6:8]
    key: list[dict] = []

    def plant(kind, table, i=None, **kw):
        key.append({"problem_id": f"P{len(key) + 1:03d}", "type": kind, "table": table,
                    "asset_id": "" if i is None else fleet.at[i, "asset_id"],
                    "registration": "" if i is None else fleet.at[i, "registration"],
                    "task_code": kw.get("task_code", ""), "record_id": kw.get("record_id", ""),
                    "package_id": kw.get("package_id", ""), "magnitude": kw.get("magnitude", ""),
                    "note": kw.get("note", "")})

    # ---- preventive-maintenance history -----------------------------------------------------------------------
    pm_rows = []
    late_marks = []   # (bus index, task, date) of the record that was pushed late
    for i in range(n):
        bus = fleet.loc[i]
        start = max(C.WINDOW_START, bus["in_service_date"])
        for code, _desc, interval, applies, _crit in C.TASKS:
            if bus["propulsion"] not in applies:
                continue
            dates = []
            d = start + timedelta(days=int(rng.integers(0, interval)))
            while d <= C.REF_DATE:
                dates.append(d)
                d = d + timedelta(days=int(round(interval * rng.uniform(0.88, 1.04))))
            if i in overdue_buses and code == "T01":
                last = dates.pop()   # the most recent service is missing from the records
                ratio = (C.REF_DATE - dates[-1]).days / interval
                if ratio <= 1.0:     # not actually overdue: push the remaining last record back so that it is
                    dates.append(last)
                    while (C.REF_DATE - dates[-1]).days <= interval:
                        dates.pop()
                    ratio = (C.REF_DATE - dates[-1]).days / interval
                plant("OVERDUE_TASK", "pm_records", i, task_code=code, magnitude=round(ratio, 3),
                      note="days since last completion divided by the interval")
            if i in stretch_buses and code == "T01":
                k = int(rng.integers(1, len(dates) - 1))
                m = float(rng.uniform(1.03, 1.5))
                new = dates[k - 1] + timedelta(days=int(round(interval * m)))
                assert new < dates[k + 1]
                dates[k] = new
                late_marks.append((i, code, new, (new - dates[k - 1]).days / interval))
            for d in dates:
                dep = depot_at(i, d)
                pm_rows.append({"bus": i, "task_code": code, "done_date": d, "odometer_km": odometer(bus, d),
                                "depot_id": dep,
                                "technician_id": f"T-{dep[-2:]}{int(rng.integers(1, 13)):02d}",
                                "supervisor_id": f"S-{dep[-2:]}{int(rng.integers(1, 4)):02d}"})
    pm = pd.DataFrame(pm_rows).sort_values(["done_date", "bus", "task_code"], kind="stable").reset_index(drop=True)
    pm["record_id"] = [f"PM-{i + 1:06d}" for i in range(len(pm))]
    for i, code, d, ratio in late_marks:
        rid = pm[(pm["bus"] == i) & (pm["task_code"] == code) & (pm["done_date"] == d)]["record_id"].iloc[0]
        plant("STRETCHED_INTERVAL", "pm_records", i, task_code=code, record_id=rid, magnitude=round(ratio, 3),
              note="gap since the previous completion divided by the interval")
    for i in rollback_buses:
        g = pm[pm["bus"] == i]
        ok = g.index[(g["done_date"] > g["done_date"].shift()).fillna(False).to_numpy()].to_numpy()
        j = int(rng.choice(ok))
        prev = int(g.loc[g.index[g.index.get_loc(j) - 1], "odometer_km"])
        drop = int(rng.integers(50, 5001))
        pm.at[j, "odometer_km"] = max(prev - drop, 0)
        plant("ODOMETER_ROLLBACK", "pm_records", i, record_id=pm.at[j, "record_id"], magnitude=min(drop, prev),
              note="km below the previous reading")
    clean = pm.index[~pm["bus"].isin(dup_set | set(rollback_buses))].to_numpy()
    for k, j in enumerate(rng.choice(clean, size=C.PLANT["MISSING_SIGNOFF"], replace=False)):
        col, val = ("supervisor_id", "") if k < 12 else (("supervisor_id", " ") if k < 15 else ("technician_id", ""))
        pm.at[j, col] = val
        plant("MISSING_SIGNOFF", "pm_records", int(pm.at[j, "bus"]), record_id=pm.at[j, "record_id"],
              note=f"{col} {'blank' if val == '' else 'white space only'}")

    # ---- statutory inspections ----------------------------------------------------------------------------------
    insp_rows = []
    for i in range(n):
        bus = fleet.loc[i]
        if bus["in_service_date"] >= C.WINDOW_START:
            d = bus["in_service_date"] + timedelta(days=int(rng.integers(170, 184)))
        else:
            d = C.WINDOW_START + timedelta(days=int(rng.integers(0, C.INSPECTION_INTERVAL_DAYS)))
        dates = []
        while d <= C.REF_DATE:
            dates.append(d)
            d = d + timedelta(days=int(rng.integers(170, 184)))
        if i in insp_buses and dates:
            dates.pop()
            since = (C.REF_DATE - (dates[-1] if dates else bus["in_service_date"])).days
            plant("INSPECTION_OVERDUE", "inspections", i, magnitude=since, note="days since the last inspection")
        insp_rows += [{"bus": i, "inspection_date": d, "result": "PASS"} for d in dates]
    insp = pd.DataFrame(insp_rows).sort_values(["inspection_date", "bus"], kind="stable").reset_index(drop=True)
    insp["inspection_id"] = [f"IN-{i + 1:05d}" for i in range(len(insp))]

    # ---- defects ------------------------------------------------------------------------------------------------
    def_rows = []
    for i in range(n):
        bus = fleet.loc[i]
        start = max(C.WINDOW_START, bus["in_service_date"])
        seg = start
        while seg <= C.REF_DATE:
            age = int((seg - bus["in_service_date"]).days // 365.25)
            seg_end = min(C.REF_DATE, bus["in_service_date"] + timedelta(days=int((age + 1) * 365.25) - 1))
            if seg_end < seg:
                seg_end = seg
            days = (seg_end - seg).days + 1
            for off in sorted(rng.integers(0, days, size=_count(rng, bus, age, days, depot_at(i, seg)))):
                d = seg + timedelta(days=int(off))
                dep = depot_at(i, d)
                system = str(rng.choice(SYSTEMS[bus["propulsion"]]))
                row = {"bus": i, "reported_date": d, "depot_id": dep, "system": system,
                       "severity": int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])),
                       "in_service_failure": "Y" if rng.random() < C.IN_SERVICE_FAILURE_SHARE else "N"}
                def_rows.append(row)
                share = C.REPEAT_SHARE_HOT_DEPOT if dep == C.DEFECT_HOT_DEPOT[0] else C.REPEAT_SHARE
                d2 = d + timedelta(days=int(rng.integers(3, 26)))
                if rng.random() < share and d2 <= C.REF_DATE:
                    def_rows.append({**row, "reported_date": d2, "depot_id": depot_at(i, d2),
                                     "in_service_failure": "Y" if rng.random() < C.IN_SERVICE_FAILURE_SHARE else "N"})
            seg = seg_end + timedelta(days=1)
    defects = pd.DataFrame(def_rows).sort_values(["reported_date", "bus", "system"], kind="stable").reset_index(drop=True)
    defects["defect_id"] = [f"DF-{i + 1:05d}" for i in range(len(defects))]
    defects["rectified_date"] = [d + timedelta(days=int(k)) for d, k in
                                 zip(defects["reported_date"], rng.integers(0, 6, size=len(defects)))]

    # ---- registers and the transfer log ---------------------------------------------------------------------------
    def reg_row(i, p, status, depot=None, operator=None):
        return {"registration": fleet.at[i, "registration"], "asset_id": fleet.at[i, "asset_id"],
                "operator_id": operator or OPERATOR_OF_PACKAGE[p], "depot_id": depot or DEPOT_OF_PACKAGE[p],
                "package_id": pkg(p), "status": status}

    before = pd.DataFrame([reg_row(i, int(fleet.at[i, "package_no"]), fleet.at[i, "status"]) for i in range(n)])
    after_rows, tr = [], []

    def transfer(i, reason, src, dst, d_rel, d_rec, expected_return=""):
        o = odometer(fleet.loc[i], d_rel)
        tr.append({"bus": i, "asset_id": fleet.at[i, "asset_id"], "reason": reason,
                   "from_operator": src[0], "from_depot": src[1], "from_package": src[2],
                   "to_operator": dst[0], "to_depot": dst[1], "to_package": dst[2],
                   "release_date": d2s(d_rel), "released_by": f"R-{src[1][-2:]}01", "odometer_release_km": o,
                   "receive_date": d2s(d_rec), "received_by": f"R-{dst[1][-2:]}02",
                   "odometer_receive_km": o + int(rng.integers(5, 40)),
                   "expected_return_date": expected_return, "status": "COMPLETED"})

    new_home = ("OP-C", "DEP-08", pkg(TRANSITION_PACKAGE))
    for i in range(n):
        p = int(fleet.at[i, "package_no"])
        home = (OPERATOR_OF_PACKAGE[p], DEPOT_OF_PACKAGE[p], pkg(p))
        if p == TRANSITION_PACKAGE:
            transfer(i, "CONTRACT_TRANSITION", home, new_home, C.TRANSITION_DATE, C.TRANSITION_DATE)
            after_rows.append(reg_row(i, p, fleet.at[i, "status"], depot="DEP-08", operator="OP-C"))
        elif any(i in v for v in lent.values()):
            transfer(i, "TRANSITION_SPARE", home, new_home, C.TRANSITION_DATE, C.TRANSITION_DATE,
                     expected_return=d2s(C.SPARE_RETURN_DUE))
            if p == LENDERS[0]:
                back = date(2025, 11, 10) + timedelta(days=int(rng.integers(0, 19)))
                transfer(i, "TRANSITION_SPARE_RETURN", new_home, home, back, back)
                after_rows.append(reg_row(i, p, "SPARE"))
            else:
                after_rows.append({**reg_row(i, TRANSITION_PACKAGE, "TRANSITION_SPARE", depot="DEP-08", operator="OP-C")})
                plant("SPARE_NOT_RETURNED", "transfers", i, package_id=pkg(TRANSITION_PACKAGE),
                      note="temporary spare still with the incoming operator after the expected return date")
        elif i in moved:
            dst = (OPERATOR_OF_PACKAGE[vto], DEPOT_OF_PACKAGE[vto], pkg(vto))
            transfer(i, "SERVICE_VARIATION", home, dst, VARIATION_DATE, VARIATION_DATE + timedelta(days=1))
            after_rows.append(reg_row(i, vto, "IN_SERVICE"))
        else:
            after_rows.append(reg_row(i, p, fleet.at[i, "status"]))
    after = pd.DataFrame(after_rows)
    transfers = pd.DataFrame(tr).sort_values(["release_date", "bus", "reason"], kind="stable").reset_index(drop=True)
    plant("SPARES_RATIO_BREACH", "register_after", package_id=pkg(TRANSITION_PACKAGE), note="above the permitted band")
    plant("SPARES_RATIO_BREACH", "register_after", package_id=pkg(LENDERS[1]), note="below the permitted band")

    for k, i in enumerate(no_receipt):
        j = transfers.index[transfers["bus"] == i][0]
        transfers.loc[j, ["receive_date", "received_by", "odometer_receive_km"]] = ["", "", np.nan]
        if k < 2:
            transfers.at[j, "status"] = "OPEN"
        plant("TRANSFER_NO_RECEIPT", "transfers", i, package_id=pkg(TRANSITION_PACKAGE),
              note="released, no receiving record; status left as " + transfers.at[j, "status"])
    for i in no_log:
        transfers = transfers[transfers["bus"] != i]
        plant("MOVED_WITHOUT_TRANSFER", "transfers", i, package_id=pkg(TRANSITION_PACKAGE),
              note="register shows the new operator; no transfer record exists")
    for i in dual:
        p = int(fleet.at[i, "package_no"])
        after = pd.concat([after, pd.DataFrame([reg_row(i, p, fleet.at[i, "status"])])], ignore_index=True)
        plant("DUAL_OPERATOR", "register_after", i, package_id=pkg(p), note="old operator's row was not closed")
    for i in missing_after:
        after = after[after["registration"] != fleet.at[i, "registration"]]
        plant("MISSING_AFTER", "register_after", i, package_id=pkg(int(fleet.at[i, "package_no"])),
              note="in the register before the transition, absent after it, no disposal or transfer record")
    transfers = transfers.reset_index(drop=True)
    transfers.insert(0, "transfer_id", [f"TR-{i + 1:04d}" for i in range(len(transfers))])

    # ---- duplicate asset IDs: bus x is recorded everywhere under bus y's ID ---------------------------------------
    master = fleet[["registration", "asset_id", "propulsion", "in_service_date", "avg_daily_km"]].copy()
    variants = [lambda s: s, lambda s: s.lower(), lambda s: s + " "]
    for (x, y), var in zip(dup_pairs, variants):
        yid, reg_x = fleet.at[y, "asset_id"], fleet.at[x, "registration"]
        plant("DUPLICATE_ASSET_ID", "buses", x, note=f"recorded under {yid}, which belongs to {fleet.at[y, 'registration']}")
        key[-1]["asset_id"] = yid
        for t in (master, before, after):
            t.loc[t["registration"] == reg_x, "asset_id"] = var(yid)
        fleet.at[x, "asset_id"] = yid

    ids = fleet["asset_id"]
    for t in (pm, insp, defects):
        t.insert(1, "asset_id", t["bus"].map(ids))
    packages = pd.DataFrame([{
        "package_id": pkg(p), "operator_before": OPERATOR_OF_PACKAGE[p],
        "operator_after": "OP-C" if p == TRANSITION_PACKAGE else OPERATOR_OF_PACKAGE[p],
        "depot_before": DEPOT_OF_PACKAGE[p], "depot_after": "DEP-08" if p == TRANSITION_PACKAGE else DEPOT_OF_PACKAGE[p],
        "scheduled_buses_before": len(by_pkg[p]) - C.SPARES_PER_PACKAGE,
        "scheduled_buses_after": len(by_pkg[p]) - C.SPARES_PER_PACKAGE + (vn if p == vto else -vn if p == vfrom else 0),
    } for p in range(1, C.N_PACKAGES + 1)])
    depots = pd.DataFrame([{"depot_id": d, "operator_id": o, "has_charging": "Y" if d in CHARGING_DEPOTS else "N"}
                           for d, o in DEPOT_OPERATOR.items()])
    operators = pd.DataFrame([{"operator_id": f"OP-{c}", "name": f"Operator {c} (synthetic)"} for c in "ABCD"])
    tasks = pd.DataFrame([{"task_code": t[0], "description": t[1], "interval_days": t[2],
                           "applies_to": "|".join(t[3]), "safety_critical": "Y" if t[4] else "N",
                           "label": "ILLUSTRATIVE"} for t in C.TASKS])
    sort_reg = ["operator_id", "package_id", "registration"]
    out = {
        "operators": operators, "depots": depots, "packages": packages, "pm_tasks": tasks,
        "buses": master.sort_values("registration").assign(in_service_date=lambda d: d["in_service_date"].map(d2s)),
        "register_before": before.sort_values(sort_reg), "register_after": after.sort_values(sort_reg),
        "pm_records": pm[["record_id", "asset_id", "task_code", "done_date", "odometer_km", "depot_id",
                          "technician_id", "supervisor_id"]].assign(done_date=lambda d: d["done_date"].map(d2s)),
        "inspections": insp[["inspection_id", "asset_id", "inspection_date", "result"]]
        .assign(inspection_date=lambda d: d["inspection_date"].map(d2s)),
        "defects": defects[["defect_id", "asset_id", "reported_date", "depot_id", "system", "severity",
                            "in_service_failure", "rectified_date"]]
        .assign(reported_date=lambda d: d["reported_date"].map(d2s), rectified_date=lambda d: d["rectified_date"].map(d2s)),
        "transfers": transfers.drop(columns=["bus"]).assign(
            odometer_receive_km=lambda d: d["odometer_receive_km"].map(lambda v: "" if pd.isna(v) else str(int(v)))),
        "planted_problems": pd.DataFrame(key),
    }
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def _count(rng, bus, age: int, days: int, depot: str) -> int:
    rate = C.DEFECT_BASE_PER_YEAR * age_factor(age)
    if bus["propulsion"] == "electric":
        rate *= C.DEFECT_ELECTRIC_FACTOR
    if depot == C.DEFECT_HOT_DEPOT[0]:
        rate *= C.DEFECT_HOT_DEPOT[1]
    return int(rng.poisson(rate * days / 365.25))


def write(tables: dict[str, pd.DataFrame], folder=C.SYN) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")


def load(folder=C.SYN) -> dict[str, pd.DataFrame]:
    """Read the committed tables. Identifiers and sign-off fields are read as text exactly as recorded."""
    out = {}
    for path in sorted(folder.glob("*.csv")):
        out[path.stem] = pd.read_csv(path, dtype=str, keep_default_na=False)
    for name, cols in {"pm_records": ["odometer_km"], "buses": ["avg_daily_km"], "defects": ["severity"],
                       "pm_tasks": ["interval_days"],
                       "packages": ["scheduled_buses_before", "scheduled_buses_after"]}.items():
        for c in cols:
            out[name][c] = out[name][c].astype(int)
    return out


def main() -> None:
    tables = generate()
    write(tables)
    for k, v in tables.items():
        print(f"{k}: {len(v)} rows")


if __name__ == "__main__":
    main()
