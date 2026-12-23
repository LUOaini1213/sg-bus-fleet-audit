"""Write the Excel workbook of the transfer reconciliation and the audit sample, with live formulas.

The data sheets hold the SYNTHETIC records as values. Every total, ratio and conclusion on the summary sheets is
an Excel formula over those sheets, so a reader can change a record and watch the result move. The file is
written without cached values; Excel calculates it on opening. tests/test_data_and_pipeline.py recalculates the formulas
with the `formulas` library and compares them with the Python results.

Run: python -m busaudit.workbook
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

from . import audit as A
from . import config as C
from . import generate as G
from . import reconcile as RC
from . import sampling as S

OUT = C.ROOT / "outputs" / "fleet_audit_workbook.xlsx"
BOLD = Font(bold=True)


def _sheet(wb, name: str, df: pd.DataFrame):
    ws = wb.create_sheet(name)
    ws.append(list(df.columns))
    for c in ws[1]:
        c.font = BOLD
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, str) and v == "") else v for v in row])
    return ws


def audit_sample(t: dict):
    factors = A.bus_factors(t)
    selected = A.select_depots(A.depot_risk(factors), C.AUDIT_DEPOTS)
    n = S.sample_size(C.AUDIT_CONFIDENCE, C.AUDIT_TOLERABLE_RATE, C.AUDIT_ALLOWED_DEVIATIONS)
    intervals = dict(zip(t["pm_tasks"]["task_code"], t["pm_tasks"]["interval_days"]))
    pop = A.audit_population(t["pm_records"], selected)
    sample = A.draw_sample(pop, n)
    dev = A.deviations(t["pm_records"], intervals).set_index("record_id")
    out = sample[["record_id", "depot_id", "asset_id", "task_code", "done_date"]].copy()
    for a in A.ATTRIBUTES:
        out[f"dev_{a}"] = dev.loc[sample["record_id"], a].astype(int).to_numpy()
    return selected, n, out


def build(t: dict | None = None) -> Workbook:
    t = t or G.load()
    wb = Workbook()
    ws = wb.active
    ws.title = "Read_me"
    for line in [
        "sg-bus-fleet-audit: transfer reconciliation and audit sample",
        "All fleet records in this workbook are SYNTHETIC. No real operator, depot or bus record is used.",
        "The problems in the records were planted on purpose and say nothing about any real operator.",
        "Maintenance intervals and the spares band are ILLUSTRATIVE.",
        "Personal portfolio project, built with AI assistance; not affiliated with or endorsed by LTA or any operator or manufacturer.",
        "Sheets Register_Before, Register_After, Transfers, Bus_Status and Audit_Sample hold values.",
        "Sheets Reconciliation, Spares, Class_Counts and Sample_Result hold formulas over them.",
    ]:
        ws.append([line])
    before, after, tr = t["register_before"], t["register_after"], t["transfers"].copy()
    _sheet(wb, "Register_Before", before)
    _sheet(wb, "Register_After", after)
    for c in ("odometer_release_km", "odometer_receive_km"):
        tr[c] = [None if v == "" else int(v) for v in tr[c]]
    wt = _sheet(wb, "Transfers", tr)
    nb, na, nt = len(before) + 1, len(after) + 1, len(tr) + 1
    cols = {c: chr(65 + i) for i, c in enumerate(tr.columns)}        # 17 columns, A to Q
    fo, to, rd = cols["from_operator"], cols["to_operator"], cols["receive_date"]
    wt["R1"], wt["S1"] = "crosses_operator", "received_cross_operator"
    wt["R1"].font = wt["S1"].font = BOLD
    for r in range(2, nt + 1):
        wt[f"R{r}"] = f"=IF({fo}{r}<>{to}{r},1,0)"
        wt[f"S{r}"] = f"=IF(AND({fo}{r}<>{to}{r},LEN({rd}{r})>0),1,0)"

    ws = wb.create_sheet("Reconciliation")
    ws.append(["operator_id", "opening", "released", "received", "expected_closing", "register_closing", "difference"])
    ops = sorted(set(before["operator_id"]) | set(after["operator_id"]))
    for i, op in enumerate(ops, start=2):
        ws.append([op,
                   f"=COUNTIF(Register_Before!$C$2:$C${nb},A{i})",
                   f"=SUMIF(Transfers!${fo}$2:${fo}${nt},A{i},Transfers!$R$2:$R${nt})",
                   f"=SUMIF(Transfers!${to}$2:${to}${nt},A{i},Transfers!$S$2:$S${nt})",
                   f"=B{i}-C{i}+D{i}",
                   f"=COUNTIF(Register_After!$C$2:$C${na},A{i})",
                   f"=F{i}-E{i}"])
    last = len(ops) + 1
    ws.append(["Total"] + [f"=SUM({c}2:{c}{last})" for c in "BCDEFG"])
    ws.append([])
    ws.append(["Rows before", f"=COUNTA(Register_Before!$A$2:$A${nb})"])
    ws.append(["Rows after", f"=COUNTA(Register_After!$A$2:$A${na})"])
    ws.append(["Row counts tie", f'=IF(B{last + 3}=B{last + 4},"YES","NO")'])

    ws = wb.create_sheet("Spares")
    ws.append(["package_id", "scheduled_buses", "spares", "ratio", "status", "", "band_low", C.SPARES_BAND[0]])
    pk = t["packages"]
    for i, r in enumerate(pk.itertuples(), start=2):
        ws.append([r.package_id, int(r.scheduled_buses_after),
                   f'=COUNTIFS(Register_After!$E$2:$E${na},A{i},Register_After!$F$2:$F${na},"SPARE")'
                   f'+COUNTIFS(Register_After!$E$2:$E${na},A{i},Register_After!$F$2:$F${na},"TRANSITION_SPARE")',
                   f"=C{i}/B{i}", f'=IF(OR(D{i}<$H$1,D{i}>$H$2),"BREACH","OK")'])
    ws["G2"], ws["H2"] = "band_high", C.SPARES_BAND[1]
    ws.append(["Breaches", None, None, None, f'=COUNTIF(E2:E{len(pk) + 1},"BREACH")'])

    classes = RC.classify(before, after, tr.assign(odometer_release_km=0))
    wc = _sheet(wb, "Bus_Status", classes[["registration", "asset_id", "before", "after", "transfers", "class"]])
    ncl = len(classes) + 1
    ws = wb.create_sheet("Class_Counts")
    ws.append(["class", "buses", "accounted_for"])
    for i, c in enumerate(RC.CLASSES, start=2):
        ws.append([c, f"=COUNTIF(Bus_Status!$F$2:$F${ncl},A{i})", 1 if c in RC.ACCOUNTED else 0])
    end = len(RC.CLASSES) + 1
    ws.append(["Total classified", f"=SUM(B2:B{end})"])
    ws.append(["Accounted for", f"=SUMPRODUCT(B2:B{end},C2:C{end})"])
    ws.append(["Exceptions", f"=B{end + 1}-B{end + 2}"])

    selected, n, sample = audit_sample(t)
    _sheet(wb, "Audit_Sample", sample)
    ns = len(sample) + 1
    ws = wb.create_sheet("Sample_Result")
    ws.append(["confidence", C.AUDIT_CONFIDENCE, "tolerable_rate", C.AUDIT_TOLERABLE_RATE, "allowed_deviations",
               C.AUDIT_ALLOWED_DEVIATIONS, "planned_sample_size", n])
    ws.append(["depot_id", "attribute", "sample_size", "deviations", "sample_rate", "conclusion"])
    row = 3
    for depot in sorted(selected):
        for j, a in enumerate(A.ATTRIBUTES):
            col = "FGH"[j]
            ws.append([depot, a, f"=COUNTIF(Audit_Sample!$B$2:$B${ns},A{row})",
                       f"=SUMIF(Audit_Sample!$B$2:$B${ns},A{row},Audit_Sample!${col}$2:${col}${ns})",
                       f"=D{row}/C{row}", f'=IF(D{row}<=$F$1,"SUPPORTED","NOT SUPPORTED")'])
            row += 1
    ws.append([])
    ws.append(["true_rate", "chance_sample_passes", "(one allowed deviation: (1-p)^n + n*p*(1-p)^(n-1))"])
    for p in (0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10):
        r = ws.max_row + 1
        ws.append([p, f"=(1-A{r})^$H$1+$H$1*A{r}*(1-A{r})^($H$1-1)"])
    for s in wb.worksheets:
        for c in s[1]:
            c.font = BOLD
    wb.properties.creator = "sg-bus-fleet-audit"
    wb.properties.created = wb.properties.modified = datetime(2026, 11, 24)
    return wb


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    build().save(OUT)
    print(f"wrote {OUT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
