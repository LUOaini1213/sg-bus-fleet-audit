"""Hand-worked cases for each validation rule. Every frame here is a few invented rows."""
from datetime import date

import pandas as pd

from busaudit import validate as V

REF = date(2025, 12, 31)


def pm(rows):
    cols = ["record_id", "asset_id", "task_code", "done_date", "odometer_km", "depot_id", "technician_id", "supervisor_id"]
    return pd.DataFrame(rows, columns=cols)


def test_duplicate_asset_ids_ignores_case_and_spaces():
    reg = pd.DataFrame({"registration": ["R1", "R2", "R3", "R4"], "asset_id": ["BUS-1", "bus-1 ", "BUS-2", "BUS-3"]})
    out = V.duplicate_asset_ids(reg)
    assert out["registration"].tolist() == ["R1", "R2"]
    assert set(out["asset_id"]) == {"BUS-1"}


def test_same_bus_listed_twice_is_not_a_shared_id():
    reg = pd.DataFrame({"registration": ["R1", "R1"], "asset_id": ["BUS-1", "BUS-1"]})
    assert V.duplicate_asset_ids(reg).empty


def test_dual_operator():
    reg = pd.DataFrame({"registration": ["R1", "R1", "R2", "R2", "R3"], "asset_id": ["A", "A", "B", "B", "C"],
                        "operator_id": ["OP-A", "OP-C", "OP-B", "OP-B", "OP-A"], "depot_id": ["D1", "D8", "D4", "D5", "D1"]})
    out = V.dual_operator(reg)
    assert set(out["registration"]) == {"R1"} and len(out) == 2


def test_odometer_rollback_strict_and_per_asset():
    d = pm([["PM-1", "A", "T01", "2025-01-01", 1000, "D", "t", "s"],
            ["PM-2", "A", "T01", "2025-02-01", 1000, "D", "t", "s"],      # equal reading: not a roll-back
            ["PM-3", "A", "T01", "2025-03-01", 999, "D", "t", "s"],       # one km lower: roll-back
            ["PM-4", "A", "T01", "2025-04-01", 1500, "D", "t", "s"],
            ["PM-5", "B", "T01", "2025-02-15", 10, "D", "t", "s"]])       # another bus with a low reading
    out = V.odometer_rollbacks(d)
    assert out["record_id"].tolist() == ["PM-3"]
    assert out["previous_km"].tolist() == [1000]


def test_odometer_rollback_uses_date_order_not_file_order():
    d = pm([["PM-9", "A", "T01", "2025-03-01", 3000, "D", "t", "s"],
            ["PM-1", "A", "T01", "2025-01-01", 1000, "D", "t", "s"],
            ["PM-5", "A", "T02", "2025-02-01", 2000, "D", "t", "s"]])
    assert V.odometer_rollbacks(d).empty
    d.loc[2, "odometer_km"] = 900
    assert V.odometer_rollbacks(d)["record_id"].tolist() == ["PM-5"]


def test_odometer_rollback_treats_id_variants_as_one_bus():
    d = pm([["PM-1", "BUS-1", "T01", "2025-01-01", 5000, "D", "t", "s"],
            ["PM-2", "bus-1 ", "T01", "2025-02-01", 4000, "D", "t", "s"]])
    assert V.odometer_rollbacks(d)["record_id"].tolist() == ["PM-2"]


def test_missing_signoffs_blank_or_white_space_in_either_field():
    d = pm([["PM-1", "A", "T01", "2025-01-01", 1, "D", "t", "s"],
            ["PM-2", "A", "T01", "2025-01-02", 1, "D", "", "s"],
            ["PM-3", "A", "T01", "2025-01-03", 1, "D", "t", "  "],
            ["PM-4", "A", "T01", "2025-01-04", 1, "D", "t", ""]])
    assert V.missing_signoffs(d)["record_id"].tolist() == ["PM-2", "PM-3", "PM-4"]


def test_stretched_interval_boundary():
    # interval 40 days, grace 10%: a gap of 44 days is allowed, 45 is a deviation
    d = pm([["PM-1", "A", "T01", "2025-01-01", 1, "D", "t", "s"],
            ["PM-2", "A", "T01", "2025-02-14", 2, "D", "t", "s"],     # 44 days
            ["PM-3", "A", "T01", "2025-03-31", 3, "D", "t", "s"],     # 45 days
            ["PM-4", "A", "T02", "2025-03-31", 3, "D", "t", "s"],     # other task: no previous completion
            ["PM-5", "B", "T01", "2025-06-30", 3, "D", "t", "s"]])    # other bus: no previous completion
    out = V.stretched_intervals(d, {"T01": 40, "T02": 40}, grace=0.10)
    assert out["record_id"].tolist() == ["PM-3"]
    assert out["gap_days"].tolist() == [45] and out["ratio"].tolist() == [1.125]


def test_stretched_interval_uses_each_tasks_own_interval():
    d = pm([["PM-1", "A", "T03", "2025-01-01", 1, "D", "t", "s"], ["PM-2", "A", "T03", "2025-03-02", 2, "D", "t", "s"],
            ["PM-3", "A", "T01", "2025-01-01", 1, "D", "t", "s"], ["PM-4", "A", "T01", "2025-03-02", 2, "D", "t", "s"]])
    out = V.stretched_intervals(d, {"T01": 40, "T03": 180}, grace=0.10)
    assert out["record_id"].tolist() == ["PM-4"]


BUSES = pd.DataFrame({"registration": ["R1", "R2", "R3"], "asset_id": ["A", "B", "E"],
                      "propulsion": ["diesel", "diesel", "electric"],
                      "in_service_date": ["2015-01-01", "2025-12-01", "2025-06-01"], "avg_daily_km": [200, 200, 200]})
TASKS = pd.DataFrame({"task_code": ["T01", "T05"], "interval_days": [40, 90], "applies_to": ["diesel|electric", "electric"]})


def test_overdue_tasks_boundary_and_applicability():
    d = pm([["PM-1", "A", "T01", "2025-11-17", 1, "D", "t", "s"],     # 44 days before the reference date: allowed
            ["PM-2", "E", "T01", "2025-11-16", 1, "D", "t", "s"],     # 45 days: overdue
            ["PM-3", "E", "T05", "2025-10-01", 1, "D", "t", "s"]])    # 91 days of 90 with 10% grace: allowed
    out = V.overdue_tasks(d, BUSES, TASKS, ref_date=REF, grace=0.10, window_start=date(2024, 1, 1))
    assert out[["asset_id", "task_code"]].to_numpy().tolist() == [["E", "T01"]]
    assert out["days_since"].tolist() == [45]


def test_overdue_task_never_recorded_counts_from_in_service_or_start_of_records():
    none = pm([])
    out = V.overdue_tasks(none, BUSES, TASKS, ref_date=REF, grace=0.10, window_start=date(2024, 1, 1))
    got = {(r.asset_id, r.task_code): r.days_since for r in out.itertuples()}
    # A: old bus, counted from the start of the records (2024-01-01); B: 30 days in service, not overdue
    assert got == {("A", "T01"): 730, ("E", "T01"): 213, ("E", "T05"): 213}


def test_overdue_task_uses_latest_completion():
    d = pm([["PM-1", "A", "T01", "2025-01-01", 1, "D", "t", "s"], ["PM-2", "A", "T01", "2025-12-20", 2, "D", "t", "s"]])
    out = V.overdue_tasks(d, BUSES.iloc[:1], TASKS, ref_date=REF, grace=0.10)
    assert out.empty


def test_overdue_inspections_boundary():
    insp = pd.DataFrame({"inspection_id": ["I1", "I2", "I3"], "asset_id": ["A", "A", "E"],
                         "inspection_date": ["2025-01-01", "2025-07-01", "2025-06-30"], "result": ["PASS"] * 3})
    out = V.overdue_inspections(insp, BUSES, ref_date=REF, interval_days=183)
    # A: 183 days since 1 July, allowed. E: 184 days, overdue. B: never inspected, 30 days in service, allowed.
    assert out["asset_id"].tolist() == ["E"] and out["days_since"].tolist() == [184]


def test_orphan_records():
    reg = pd.DataFrame({"asset_id": ["A", "b "]})
    recs = pd.DataFrame({"asset_id": ["A", "B", "C", "C"]})
    out = V.orphan_records(recs, reg)
    assert out.to_dict("records") == [{"asset_id": "C", "records": 2}]


def test_spares_ratio_band_edges():
    reg = pd.DataFrame({"package_id": ["P1"] * 7 + ["P2"] * 13 + ["P3"] * 14 + ["P4"] * 6 + ["P5"],
                        "status": ["SPARE"] * 6 + ["TRANSITION_SPARE"] + ["SPARE"] * 13 + ["SPARE"] * 14 + ["SPARE"] * 6 + ["IN_SERVICE"]})
    pk = pd.DataFrame({"package_id": ["P1", "P2", "P3", "P4", "P5"], "scheduled_buses_after": [100] * 5})
    out = V.spares_ratio(reg, pk, band=(0.07, 0.13)).set_index("package_id")
    assert out["spares"].to_dict() == {"P1": 7, "P2": 13, "P3": 14, "P4": 6, "P5": 0}
    assert out["breach"].to_dict() == {"P1": False, "P2": False, "P3": True, "P4": True, "P5": True}
    assert out.at["P3", "ratio"] == 0.14


def transfers(rows):
    cols = ["transfer_id", "asset_id", "reason", "to_operator", "release_date", "receive_date", "expected_return_date"]
    return pd.DataFrame(rows, columns=cols)


def test_spares_not_returned():
    t = transfers([
        ["TR-1", "A", "TRANSITION_SPARE", "OP-C", "2025-10-05", "2025-10-05", "2025-11-30"],          # never returned
        ["TR-2", "B", "TRANSITION_SPARE", "OP-C", "2025-10-05", "2025-10-05", "2025-11-30"],
        ["TR-3", "B", "TRANSITION_SPARE_RETURN", "OP-B", "2025-11-20", "2025-11-20", ""],             # returned
        ["TR-4", "C", "TRANSITION_SPARE", "OP-C", "2025-10-05", "2025-10-05", "2025-11-30"],
        ["TR-5", "C", "TRANSITION_SPARE_RETURN", "OP-B", "2025-11-20", "", ""],                       # return not received
        ["TR-6", "D", "TRANSITION_SPARE", "OP-C", "2025-12-20", "2025-12-20", "2026-01-31"],          # not yet due
        ["TR-7", "E", "CONTRACT_TRANSITION", "OP-C", "2025-10-05", "2025-10-05", ""]])
    out = V.spares_not_returned(t, ref_date=REF)
    assert out["asset_id"].tolist() == ["A", "C"]


def test_spare_due_on_the_reference_date_is_not_yet_late():
    t = transfers([["TR-1", "A", "TRANSITION_SPARE", "OP-C", "2025-10-05", "2025-10-05", "2025-12-31"]])
    assert V.spares_not_returned(t, ref_date=REF).empty
    assert len(V.spares_not_returned(t, ref_date=date(2026, 1, 1))) == 1


def test_score_counts_hits_misses_and_false_alarms():
    key = pd.DataFrame([
        {"type": "STRETCHED_INTERVAL", "asset_id": "A", "registration": "R1", "task_code": "T01", "record_id": "PM-1", "package_id": "", "magnitude": "1.3"},
        {"type": "STRETCHED_INTERVAL", "asset_id": "A", "registration": "R1", "task_code": "T01", "record_id": "PM-2", "package_id": "", "magnitude": "1.10"},
        {"type": "STRETCHED_INTERVAL", "asset_id": "A", "registration": "R1", "task_code": "T01", "record_id": "PM-3", "package_id": "", "magnitude": "1.2"},
        {"type": "ODOMETER_ROLLBACK", "asset_id": "B", "registration": "R2", "task_code": "", "record_id": "PM-7", "package_id": "", "magnitude": "50"},
        {"type": "DUPLICATE_ASSET_ID", "asset_id": "D", "registration": "R4", "task_code": "", "record_id": "", "package_id": "", "magnitude": ""},
    ])
    empty = pd.DataFrame(columns=["record_id", "asset_id", "task_code", "registration", "package_id"])
    f = {rule: empty for rule in V.SCORING}
    f["stretched_interval"] = pd.DataFrame({"record_id": ["PM-1", "PM-9"], "asset_id": ["A", "C"]})
    f["odometer_rollback"] = pd.DataFrame({"record_id": ["PM-7", "PM-8", "PM-6"], "asset_id": ["B", "d ", "C"]})
    f["duplicate_asset_id"] = pd.DataFrame({"asset_id": ["D", "D"], "registration": ["R4", "R5"]})
    s = {x["rule"]: x for x in V.score(f, key, grace=0.10)}
    st = s["stretched_interval"]
    assert (st["planted"], st["hits"], st["misses"], st["misses_within_grace"], st["misses_unexplained"], st["false_alarms"]) == (3, 1, 2, 1, 1, 1)
    od = s["odometer_rollback"]
    assert (od["hits"], od["false_alarms"], od["false_alarms_from_duplicate_ids"], od["false_alarms_other"]) == (1, 2, 1, 1)
    assert (s["duplicate_asset_id"]["planted"], s["duplicate_asset_id"]["hits"], s["duplicate_asset_id"]["false_alarms"]) == (1, 1, 0)


# ---- added after the first mutation run: cases the suite did not pin down ------------------------------------------

def test_odometer_order_follows_dates_when_a_record_was_keyed_in_late():
    # PM-2 was entered before PM-7 but describes a later visit; by date the readings rise, so nothing is wrong
    d = pm([["PM-2", "A", "T01", "2025-03-01", 3000, "D", "t", "s"],
            ["PM-7", "A", "T01", "2025-01-01", 1000, "D", "t", "s"]])
    assert V.odometer_rollbacks(d).empty


def test_stretched_interval_is_measured_within_one_task_only():
    # a different task done 59 days after the safety check is not a late safety check
    d = pm([["PM-1", "A", "T01", "2025-01-01", 1, "D", "t", "s"],
            ["PM-2", "A", "T02", "2025-03-01", 2, "D", "t", "s"]])
    assert V.stretched_intervals(d, {"T01": 40, "T02": 40}, grace=0.10).empty


def test_bus_never_inspected_is_overdue_from_its_in_service_date():
    none = pd.DataFrame(columns=["inspection_id", "asset_id", "inspection_date", "result"])
    out = V.overdue_inspections(none, BUSES, ref_date=REF, interval_days=183)
    got = dict(zip(out["asset_id"], out["days_since"]))
    assert got == {"A": 4017, "E": 213}          # A in service 2015-01-01; B (30 days) is not yet due
    assert out[out["asset_id"] == "A"]["last_inspection"].iloc[0] == "2015-01-01"


def test_a_shared_asset_id_hides_an_overdue_task():
    """A limit of the rules, stated in the README: the other bus's record resets the clock."""
    tasks = pd.DataFrame([{"task_code": "T01", "interval_days": 40, "applies_to": "diesel"}])
    late, current = ("2025-06-01", "2025-12-20")
    cols = ["registration", "asset_id", "propulsion", "in_service_date"]
    own = pd.DataFrame([["R1", "A", "diesel", "2015-01-01"], ["R2", "B", "diesel", "2015-01-01"]], columns=cols)
    p = pm([["1", "A", "T01", late, 1, "D", "t", "s"], ["2", "B", "T01", current, 1, "D", "t", "s"]])
    assert V.overdue_tasks(p, own, tasks, ref_date=REF)["asset_id"].tolist() == ["A"]
    assert V.overdue_tasks(p.assign(asset_id="A"), own.assign(asset_id="A"), tasks, ref_date=REF).empty
