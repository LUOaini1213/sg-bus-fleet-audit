"""Checks on the committed synthetic data set, its regeneration, the results files and the workbook."""
import io
import json
import re
from datetime import date

import pandas as pd
import pytest

from busaudit import config as C
from busaudit import generate as G
from busaudit import reconcile as RC
from busaudit import report
from busaudit import sampling as S
from busaudit import validate as V


@pytest.fixture(scope="module")
def t():
    return G.load()


@pytest.fixture(scope="module")
def fresh():
    return report.run()


def test_largest_remainder():
    assert G.largest_remainder([1, 1, 1], 10) == [4, 3, 3]
    assert G.largest_remainder([50, 30, 20], 7) == [4, 2, 1]      # exact 3.5, 2.1, 1.4: the spare unit goes to 3.5
    assert sum(G.largest_remainder([942, 1037, 787, 535], 607)) == 607


def test_age_factor_bands():
    assert [G.age_factor(a) for a in (0, 1, 9, 10, 13, 14, 40)] == [1.6, 1.0, 1.0, 1.4, 1.4, 1.9, 1.9]


def test_official_statistics_are_transcribed_consistently():
    s = G.read_stats()
    ages = s[s["series"] == "all_bus_age"]["value"]
    assert len(ages) == 20 and ages.sum() == G.stat(s, "all_bus_population", "end_2025") == 18357
    fuel = s[s["series"] == "all_bus_fuel"]["value"].sum()
    assert fuel == 18357
    assert G.stat(s, "omnibus_population", "end_2025") == 6067
    known = set(pd.read_csv(C.DATA / "sources.csv")["source_id"])
    assert set(s["source_id"]) <= known


@pytest.mark.golden
def test_fleet_is_calibrated_as_stated(t):
    b = t["buses"]
    assert len(b) == 607 and b["registration"].is_unique
    assert b["propulsion"].value_counts().to_dict() == {"diesel": 560, "electric": 42, "hybrid": 5}
    e = b[b["propulsion"] == "electric"]["in_service_date"]
    assert e.min() >= "2024-12-01" and e.max() <= C.REF_DATE.isoformat()       # consistent with source S09
    h = b[b["propulsion"] == "hybrid"]["in_service_date"]
    assert h.min() >= "2018-01-01" and h.max() <= "2019-12-31"
    assert len(t["packages"]) == C.N_PACKAGES and len(t["operators"]) == C.N_OPERATORS


@pytest.mark.golden
def test_planted_key_matches_the_configured_counts(t):
    assert t["planted_problems"]["type"].value_counts().to_dict() == C.PLANT
    assert t["planted_problems"]["problem_id"].is_unique


@pytest.mark.golden
def test_synthetic_records_name_no_real_operator_depot_or_place(t):
    real = re.compile(r"SBS|SMRT|Tower Transit|Go-Ahead|Citaro|BYD|Yutong|Zhongtong|Sengkang|Tampines|Bedok|Mandai|"
                      r"Hougang|Ulu Pandan|Bulim|Loyang|Seletar|Kim Chuan|Gali Batu|East Coast", re.I)
    for name in sorted(p.name for p in C.SYN.iterdir()):
        text = (C.SYN / name).read_text(encoding="utf-8")
        assert not real.search(text), name
    assert set(t["operators"]["name"]) == {f"Operator {c} (synthetic)" for c in "ABCD"}
    assert set(t["pm_tasks"]["label"]) == {"ILLUSTRATIVE"}
    assert t["register_before"]["registration"].str.fullmatch(r"SYN\d{4}").all()


@pytest.mark.golden
def test_detection_on_the_committed_data_is_fully_explained(fresh):
    v = fresh["validation"]
    tot = v["totals"]
    assert tot["planted"] == sum(C.PLANT.values()) == 85
    assert tot["hits"] + tot["misses"] == tot["planted"]
    assert tot["misses_unexplained"] == 0 and tot["false_alarms_other"] == 0
    assert v["odometer_rule_after_excluding_shared_ids"]["flags"] == v["odometer_rule_after_excluding_shared_ids"]["hits"] == C.PLANT["ODOMETER_ROLLBACK"]
    assert v["orphans_match_missing_buses"] is True


@pytest.mark.golden
def test_reconciliation_accounts_for_every_bus(fresh, t):
    r = fresh["reconciliation"]
    assert r["total_classified"] == 607 == r["accounted_for"] + r["exceptions"]
    assert sum(r["classes"].values()) == 607
    assert r["exceptions"] == sum(C.PLANT[k] for k in ("TRANSFER_NO_RECEIPT", "MOVED_WITHOUT_TRANSFER", "DUAL_OPERATOR", "MISSING_AFTER"))
    assert r["row_counts_tie"] is True                # the planted errors cancel in the row count
    assert sum(x["opening"] for x in r["roll_forward"]) == 607
    assert [s["package_id"] for s in r["spares"] if s["breach"]] == ["PKG-05", "PKG-13"]


@pytest.mark.golden
def test_committed_results_match_a_fresh_run(fresh):
    for name, obj in fresh.items():
        committed = json.loads((C.RESULTS / f"{name}.json").read_text(encoding="utf-8"))
        assert committed == json.loads(json.dumps(obj)), name


@pytest.mark.slow
def test_synthetic_files_regenerate_from_the_seed(t):
    again = G.generate()
    for name, df in again.items():
        text = df.to_csv(index=False, lineterminator="\n")
        committed = (C.SYN / f"{name}.csv").read_text(encoding="utf-8")
        assert text == committed, name


@pytest.mark.slow
def test_workbook_formulas_agree_with_python(tmp_path, t):
    import formulas
    from busaudit import workbook as W
    path = tmp_path / "wb.xlsx"
    W.build(t).save(path)
    sol = formulas.ExcelModel().loads(str(path)).finish().calculate()

    def val(sheet, cell):
        v = sol[f"'[wb.xlsx]{sheet.upper()}'!{cell}"].value[0, 0]
        return v.item() if hasattr(v, "item") else v

    rf = RC.roll_forward(t["register_before"], t["register_after"], t["transfers"])
    for i, r in enumerate(rf.itertuples(), start=2):
        got = [val("Reconciliation", f"{c}{i}") for c in "ABCDEFG"]
        assert got == [r.operator_id, r.opening, r.released, r.received, r.expected_closing, r.register_closing, r.difference]
    tot = len(rf) + 2
    assert val("Reconciliation", f"B{tot}") == 607 and val("Reconciliation", f"G{tot}") == rf["difference"].sum()
    assert val("Reconciliation", f"B{tot + 2}") == len(t["register_before"]) and val("Reconciliation", f"B{tot + 4}") == "YES"

    sp = V.spares_ratio(t["register_after"], t["packages"])
    for i, r in enumerate(sp.itertuples(), start=2):
        assert val("Spares", f"C{i}") == r.spares
        assert val("Spares", f"D{i}") == pytest.approx(r.spares / r.scheduled)
        assert val("Spares", f"E{i}") == ("BREACH" if r.breach else "OK")
    assert val("Spares", f"E{len(sp) + 2}") == int(sp["breach"].sum())

    classes = RC.classify(t["register_before"], t["register_after"], t["transfers"])
    summ = RC.summary(classes, t["register_before"], t["register_after"])
    for i, c in enumerate(RC.CLASSES, start=2):
        assert val("Class_Counts", f"B{i}") == summ["classes"][c], c
    end = len(RC.CLASSES) + 1
    assert val("Class_Counts", f"B{end + 1}") == summ["total_classified"]
    assert val("Class_Counts", f"B{end + 2}") == summ["accounted_for"]
    assert val("Class_Counts", f"B{end + 3}") == summ["exceptions"]

    audit = json.loads((C.RESULTS / "audit.json").read_text(encoding="utf-8"))
    for i, e in enumerate(audit["evaluation"], start=3):
        assert [val("Sample_Result", f"{c}{i}") for c in "ABCD"] == [e["depot_id"], e["attribute"], e["n"], e["deviations"]]
        assert val("Sample_Result", f"F{i}") == ("SUPPORTED" if e["supported"] else "NOT SUPPORTED")
    first = 3 + len(audit["evaluation"]) + 2
    n = S.sample_size(C.AUDIT_CONFIDENCE, C.AUDIT_TOLERABLE_RATE, C.AUDIT_ALLOWED_DEVIATIONS)
    for k, p in enumerate((0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10)):
        assert val("Sample_Result", f"A{first + k}") == p
        assert val("Sample_Result", f"B{first + k}") == pytest.approx(S.prob_accept(n, p, 1), abs=1e-12)


@pytest.mark.golden
def test_committed_workbook_matches_a_fresh_build(t):
    from openpyxl import load_workbook

    from busaudit import workbook as W

    def cells(wb):
        return {(s.title, c.coordinate): c.value for s in wb for row in s.iter_rows() for c in row if c.value is not None}
    fresh = io.BytesIO()
    W.build(t).save(fresh)
    assert cells(load_workbook(W.OUT)) == cells(load_workbook(fresh))


def test_workbook_cells_are_formulas_not_pasted_numbers(t):
    from busaudit import workbook as W
    wb = W.build(t)
    for sheet, cells in {"Reconciliation": ["B2", "C2", "D2", "E2", "F2", "G2"], "Spares": ["C2", "D2", "E2"],
                         "Class_Counts": ["B2"], "Sample_Result": ["C3", "D3", "E3", "F3"]}.items():
        for c in cells:
            assert str(wb[sheet][c].value).startswith("="), (sheet, c)
    assert "SYNTHETIC" in wb["Read_me"]["A2"].value
    assert C.AUDIT_ALLOWED_DEVIATIONS == 1          # the pass-probability formula on Sample_Result is written for one


def test_reference_date_matches_the_statistics():
    assert C.REF_DATE == date(2025, 12, 31)
    s = G.read_stats()
    assert set(s[s["series"].isin(["all_bus_age", "all_bus_fuel"])]["as_of"]) == {"2025-12-31"}
