"""Hand-worked cases for the reliability measures, the risk ranking, the sample draw and the fault tree."""
from datetime import date

import pandas as pd
import pytest

from busaudit import audit as A
from busaudit import faulttree as FT
from busaudit import reliability as R


def bus(reg, asset, prop, ins, km=200):
    return {"registration": reg, "asset_id": asset, "propulsion": prop, "in_service_date": ins, "avg_daily_km": km}


def test_age_bands_and_age_on():
    assert [R.age_band(a) for a in (0, 0.99, 1, 4, 5, 9, 10, 13, 14, 30)] == \
        ["under 1", "under 1", "1 to 4", "1 to 4", "5 to 9", "5 to 9", "10 to 13", "10 to 13", "14 and over", "14 and over"]
    assert R.age_on(date(2020, 1, 1), date(2020, 12, 31)) == 0
    assert R.age_on(date(2020, 1, 1), date(2021, 1, 1)) == 1
    assert R.age_on(date(2020, 1, 1), date(2025, 6, 1)) == 5


def test_exposure_counts_days_in_service_times_distance():
    b = pd.DataFrame([bus("R1", "A", "diesel", "2024-07-01")])
    e = R.exposure(b, start=date(2024, 1, 1), end=date(2024, 12, 31), utilisation=0.9)
    assert len(e) == 1 and e["age"].iloc[0] == 0
    assert e["days"].iloc[0] == 184                                   # 1 July to 31 December inclusive
    assert e["km"].iloc[0] == pytest.approx(184 * 200 * 0.9)


def test_exposure_splits_at_the_anniversary():
    b = pd.DataFrame([bus("R1", "a ", "diesel", "2023-07-01", km=100)])
    e = R.exposure(b, start=date(2024, 1, 1), end=date(2024, 12, 31), utilisation=1.0)
    assert e["age"].tolist() == [0, 1]
    assert e["days"].sum() == 366                                     # 2024 is a leap year; every day counted once
    assert e["days"].tolist() == [182, 184]                           # age 0 runs to 30 June 2024 (day 365), age 1 from 1 July
    assert e["asset_id"].tolist() == ["A", "A"]
    assert e["km"].sum() == pytest.approx(36600)


def test_mdbf():
    assert R.mdbf(100000.0, 4) == 25000.0
    assert R.mdbf(100000.0, 0) is None


def defects(rows):
    return pd.DataFrame(rows, columns=["defect_id", "asset_id", "reported_date", "system", "in_service_failure"])


def test_repeat_flags_window_and_grouping():
    d = defects([["D1", "A", "2025-01-01", "brakes", "N"],
                 ["D2", "A", "2025-01-31", "brakes", "N"],      # 30 days later: repeat
                 ["D3", "A", "2025-03-03", "brakes", "N"],      # 31 days after D2: not a repeat
                 ["D4", "A", "2025-01-05", "doors", "N"],       # other system
                 ["D5", "B", "2025-01-02", "brakes", "N"],      # other bus
                 ["D6", "a ", "2025-03-10", "brakes", "N"]])    # same bus typed differently, 7 days after D3: repeat
    assert R.repeat_flags(d, window_days=30).tolist() == [False, True, False, False, False, True]


def test_by_group_numbers():
    b = pd.DataFrame([bus("R1", "A", "diesel", "2010-01-01"), bus("R2", "E", "electric", "2024-07-01")])
    e = R.exposure(b, start=date(2024, 1, 1), end=date(2024, 12, 31), utilisation=0.5)
    d = defects([["D1", "A", "2024-02-01", "brakes", "Y"], ["D2", "A", "2024-02-11", "brakes", "N"],
                 ["D3", "A", "2024-06-01", "doors", "Y"], ["D4", "E", "2024-08-01", "doors", "N"]])
    db = R.with_bus(d, b)
    assert db["propulsion"].tolist() == ["diesel", "diesel", "diesel", "electric"]
    assert db["age"].tolist() == [14, 14, 14, 0]
    g = R.by_group(db, e, "propulsion").set_index("propulsion")
    assert g.at["diesel", "km"] == pytest.approx(366 * 200 * 0.5)
    assert g.at["diesel", "defects"] == 3 and g.at["diesel", "in_service_failures"] == 2 and g.at["diesel", "repeat_defects"] == 1
    assert g.at["diesel", "mdbf_km"] == pytest.approx(36600 / 2)
    assert g.at["diesel", "defects_per_100k_km"] == pytest.approx(3 / 36600 * 100000)
    assert g.at["diesel", "repeat_rate"] == pytest.approx(1 / 3)
    assert g.at["electric", "mdbf_km"] is None or pd.isna(g.at["electric", "mdbf_km"])
    assert g.at["electric", "km"] == pytest.approx(184 * 200 * 0.5)


# ---- audit ------------------------------------------------------------------------------------------------------

def test_minmax():
    assert A.minmax(pd.Series([2.0, 4.0, 6.0])).tolist() == [0.0, 0.5, 1.0]
    assert A.minmax(pd.Series([3.0, 3.0])).tolist() == [0.0, 0.0]


FACTORS = pd.DataFrame({
    "registration": [f"R{i}" for i in range(6)], "depot_id": ["D1", "D1", "D2", "D2", "D3", "D3"],
    "propulsion": ["diesel", "diesel", "diesel", "electric", "diesel", "diesel"],
    "age_years": [10.0, 10.0, 2.0, 2.0, 6.0, 6.0], "km": [100000.0] * 6,
    "defects": [10, 10, 5, 5, 20, 20], "repeats": [1, 1, 0, 0, 10, 10]})


def test_depot_risk_scores_and_order():
    w = {"mean_age": 0.25, "electric_share": 0.15, "defects_per_100k_km": 0.30, "repeat_rate": 0.30}
    r = A.depot_risk(FACTORS, w).set_index("depot_id")
    assert r.at["D1", "defects_per_100k_km"] == pytest.approx(10.0) and r.at["D3", "repeat_rate"] == pytest.approx(0.5)
    assert r.at["D2", "electric_share"] == 0.5 and r.at["D1", "buses"] == 2
    # D1: age 1.0, electric 0, defects (10-5)/15, repeats 0.1/0.5 -> 0.25 + 0.30/3 + 0.30*0.2 = 0.41
    assert r.at["D1", "score"] == pytest.approx(0.41)
    # D2: age 0, electric 1, defects 0, repeats 0 -> 0.15 ; D3: age 0.5, electric 0, defects 1, repeats 1 -> 0.725
    assert r.at["D2", "score"] == pytest.approx(0.15) and r.at["D3", "score"] == pytest.approx(0.725)
    assert r["rank"].to_dict() == {"D3": 1, "D1": 2, "D2": 3}


def test_select_depots_coverage_rule():
    r = A.depot_risk(FACTORS)
    assert A.select_depots(r, 2) == ["D3", "D2"]                       # D1 gives way to the electric depot
    assert A.select_depots(r, 2, require_electric=False) == ["D3", "D1"]
    assert A.select_depots(r, 3) == ["D3", "D1", "D2"]                 # already covered: plain top three
    no_e = A.depot_risk(FACTORS.assign(propulsion="diesel"))
    assert A.select_depots(no_e, 2) == ["D3", "D1"]                    # no electric depot exists: nothing to swap in


def test_bus_risk_orders_by_score():
    b = A.bus_risk(FACTORS)
    assert b["registration"].iloc[0] in ("R4", "R5")                   # depot D3 buses: most defects and repeats
    assert b["score"].is_monotonic_decreasing
    assert b[b["registration"] == "R0"]["defects_per_100k_km"].iloc[0] == pytest.approx(10.0)


def records(n_per_depot=50):
    rows = []
    for d in ("D1", "D2"):
        for i in range(n_per_depot):
            rows.append({"record_id": f"{d}-{i:03d}", "depot_id": d, "asset_id": "A", "task_code": "T01",
                         "done_date": "2025-01-01" if i < 10 else "2024-12-31", "odometer_km": i,
                         "technician_id": "t", "supervisor_id": "s"})
    return pd.DataFrame(rows)


def test_audit_population_filters_depot_and_period():
    p = A.audit_population(records(), ["D1"], start=date(2025, 1, 1))
    assert len(p) == 10 and set(p["depot_id"]) == {"D1"} and p["done_date"].min() == "2025-01-01"


def test_draw_sample_is_reproducible_and_without_replacement():
    pop = records()
    s1, s2 = A.draw_sample(pop, 20, seed=3), A.draw_sample(pop, 20, seed=3)
    assert s1["record_id"].tolist() == s2["record_id"].tolist()
    assert s1["record_id"].is_unique and s1.groupby("depot_id").size().to_dict() == {"D1": 20, "D2": 20}
    assert set(s1["record_id"]) <= set(pop["record_id"])
    assert A.draw_sample(pop, 20, seed=4)["record_id"].tolist() != s1["record_id"].tolist()
    assert len(A.draw_sample(pop, 500, seed=3)) == 100                  # cannot draw more than exist


def test_evaluate_sample_counts_and_population_truth():
    pop = records(100)
    dev = pd.DataFrame({"record_id": pop["record_id"], "depot_id": pop["depot_id"],
                        "signed_off": [i % 50 == 0 for i in range(200)],          # 2 per depot
                        "on_time": False, "odometer_consistent": [i < 10 for i in range(200)]})   # 10 in D1
    sample = pop[pop["record_id"].isin([f"D1-{i:03d}" for i in range(0, 60)] + [f"D2-{i:03d}" for i in range(40, 100)])]
    ev = {(e["depot_id"], e["attribute"]): e for e in A.evaluate_sample(sample, pop, dev, 0.95, 0.05)}
    d1 = ev[("D1", "odometer_consistent")]
    assert (d1["n"], d1["deviations"], d1["population"], d1["population_deviations"]) == (60, 10, 100, 10)
    assert d1["supported"] is False and d1["population_rate"] == pytest.approx(0.10)
    d1s = ev[("D1", "signed_off")]
    assert (d1s["deviations"], d1s["population_deviations"]) == (2, 2)
    d2 = ev[("D2", "signed_off")]
    assert (d2["deviations"], d2["population_deviations"], d2["supported"]) == (1, 2, False)   # 60 records are too few for 5%
    assert ev[("D2", "on_time")]["deviations"] == 0


def test_deviations_uses_the_three_rules():
    pm = pd.DataFrame([
        ["PM-1", "A", "T01", "2025-01-01", 100, "D1", "t", "s"], ["PM-2", "A", "T01", "2025-03-01", 90, "D1", "t", ""]],
        columns=["record_id", "asset_id", "task_code", "done_date", "odometer_km", "depot_id", "technician_id", "supervisor_id"])
    d = A.deviations(pm, {"T01": 40}).set_index("record_id")
    assert d.loc["PM-1", ["signed_off", "on_time", "odometer_consistent"]].tolist() == [False, False, False]
    assert d.loc["PM-2", ["signed_off", "on_time", "odometer_consistent"]].tolist() == [True, True, True]


def test_classification_scheme():
    assert A.classify_finding("inspection_overdue") == "MAJOR"
    assert A.classify_finding("overdue_task", safety_critical=True) == "MAJOR"
    assert A.classify_finding("overdue_task", safety_critical=False) == "MINOR"
    assert A.classify_finding("missing_signoff") == "MINOR" and A.classify_finding("orphan_records") == "OBSERVATION"
    assert A.classify_finding("missing_after") == "MAJOR" and A.classify_finding("dual_operator") == "MAJOR"
    assert set(A.CATEGORY.values()) == set(A.CATEGORY_MEANING)


# ---- fault tree -------------------------------------------------------------------------------------------------

def ev(i, p):
    return {"event": i, "p": p}


def test_fault_tree_probability():
    assert FT.probability(ev("A", 0.3)) == 0.3
    assert FT.probability({"gate": "OR", "children": [ev("A", 0.1), ev("B", 0.2)]}) == pytest.approx(0.28)
    assert FT.probability({"gate": "AND", "children": [ev("A", 0.1), ev("B", 0.2)]}) == pytest.approx(0.02)
    nested = {"gate": "AND", "children": [ev("A", 0.5), {"gate": "OR", "children": [ev("B", 0.1), ev("C", 0.2)]}]}
    assert FT.probability(nested) == pytest.approx(0.5 * 0.28)
    with pytest.raises(ValueError):
        FT.probability({"gate": "XOR", "children": [ev("A", 0.1)]})


def test_cut_sets_are_minimal():
    nested = {"gate": "AND", "children": [ev("A", 0.5), {"gate": "OR", "children": [ev("B", 0.1), ev("C", 0.2)]}]}
    assert FT.cut_sets(nested) == [frozenset({"A", "B"}), frozenset({"A", "C"})]
    absorb = {"gate": "OR", "children": [ev("A", 0.1), {"gate": "AND", "children": [ev("A", 0.1), ev("B", 0.2)]}]}
    assert FT.cut_sets(absorb) == [frozenset({"A"})]
    assert FT.cut_sets({"gate": "OR", "children": [ev("B", 0.1), ev("A", 0.2)]}) == [frozenset({"A"}), frozenset({"B"})]


def test_tracker_status():
    acts = [{"due_date": "2025-12-01", "closed_date": "2025-11-30", "effectiveness_checked": "Y"},
            {"due_date": "2025-12-01", "closed_date": "2025-12-05", "effectiveness_checked": "N"},
            {"due_date": "2025-12-30", "closed_date": "", "effectiveness_checked": "N"},       # overdue on 31 December
            {"due_date": "2025-12-31", "closed_date": "", "effectiveness_checked": "N"},       # due today: not overdue
            {"due_date": "2026-01-31", "closed_date": "", "effectiveness_checked": "Y"}]       # open: cannot be verified
    assert FT.tracker_status(acts, date(2025, 12, 31)) == {"total": 5, "open": 3, "overdue": 1, "closed": 2, "verified": 1}


# ---- added after the first mutation run ----------------------------------------------------------------------------

def test_coverage_rule_leaves_the_selection_alone_when_an_electric_depot_already_leads():
    f = FACTORS.assign(propulsion=["diesel", "diesel", "diesel", "diesel", "electric", "electric"])   # D3 is electric
    r = A.depot_risk(f)
    assert r["depot_id"].iloc[0] == "D3"
    assert A.select_depots(r, 2) == r["depot_id"].head(2).tolist()
    assert len(set(A.select_depots(r, 2))) == 2


def test_each_depot_gets_its_own_random_draw():
    s = A.draw_sample(records(), 20, seed=3)
    pos = {d: sorted(int(x.split("-")[1]) for x in g["record_id"]) for d, g in s.groupby("depot_id")}
    assert pos["D1"] != pos["D2"]


def test_each_attribute_is_tested_by_its_own_rule():
    cols = ["record_id", "asset_id", "task_code", "done_date", "odometer_km", "depot_id", "technician_id", "supervisor_id"]
    pm = pd.DataFrame([
        ["PM-1", "A", "T01", "2025-01-01", 100, "D1", "t", "s"],
        ["PM-2", "A", "T01", "2025-03-01", 200, "D1", "t", "s"],     # 59 days: late, nothing else wrong
        ["PM-3", "A", "T01", "2025-03-20", 150, "D1", "t", "s"],     # on time, odometer below the last reading
        ["PM-4", "A", "T01", "2025-04-10", 300, "D1", " ", "s"]],    # on time, no technician sign-off
        columns=cols)
    d = A.deviations(pm, {"T01": 40}).set_index("record_id")[["signed_off", "on_time", "odometer_consistent"]]
    assert d.loc["PM-1"].tolist() == [False, False, False]
    assert d.loc["PM-2"].tolist() == [False, True, False]
    assert d.loc["PM-3"].tolist() == [False, False, True]
    assert d.loc["PM-4"].tolist() == [True, False, False]


def test_defects_on_a_shared_asset_id_are_counted_once():
    buses = pd.DataFrame([bus("R1", "A", "diesel", "2015-01-01"), bus("R2", "a ", "diesel", "2015-01-01"),
                          bus("R3", "B", "diesel", "2015-01-01"), bus("R4", "C", "diesel", "2015-01-01")])
    reg = buses[["registration", "asset_id"]].assign(operator_id="O", depot_id=["D1", "D1", "D1", "D2"], package_id="P", status="IN_SERVICE")
    defects = pd.DataFrame([{"defect_id": f"d{i}", "asset_id": a, "reported_date": f"2025-0{i + 1}-01", "system": "doors",
                             "in_service_failure": "N"} for i, a in enumerate(["A", "A", "A", "A", "B"])])
    f = A.bus_factors({"packages": pd.DataFrame({"depot_after": ["D1", "D2"]}), "register_after": reg, "buses": buses, "defects": defects})
    assert dict(zip(f["registration"], f["defects"])) == {"R1": 2, "R2": 2, "R3": 1, "R4": 0}     # 5 defects in all, not 9
    risk = A.depot_risk(f).set_index("depot_id")
    assert risk.at["D1", "defects_per_100k_km"] == pytest.approx(5 / f[f["depot_id"] == "D1"]["km"].sum() * 100000)
