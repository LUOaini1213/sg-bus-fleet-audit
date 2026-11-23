"""Reconcile the fleet register before and after a contract transition against the transfer log.

Every registration number in either register is put in exactly one class, so the classes add up to the number of
distinct buses seen. A bus is 'accounted for' only if its position after the transition is the one the transfer
log leads to and every transfer in its chain has a receiving record.
"""
from __future__ import annotations

import pandas as pd

from .validate import norm_id

LOC = ["operator_id", "depot_id", "package_id"]
ACCOUNTED = ("UNCHANGED", "TRANSFERRED", "RETURNED")
CLASSES = ACCOUNTED + ("TRANSFER_NO_RECEIPT", "MOVED_WITHOUT_TRANSFER", "TRANSFER_NOT_REFLECTED", "DUAL_OPERATOR",
                       "MISSING_AFTER", "NEW_AFTER")


def classify(before: pd.DataFrame, after: pd.DataFrame, transfers: pd.DataFrame) -> pd.DataFrame:
    b = before.drop_duplicates("registration").set_index("registration")
    owner = before.assign(a=before["asset_id"].map(norm_id)).groupby("a")["registration"].agg(list)
    chains: dict[str, list] = {}
    ambiguous = set()
    tr = transfers.sort_values(["release_date", "transfer_id"], kind="stable")
    for r in tr.itertuples():
        regs = owner.get(norm_id(r.asset_id), [])
        if len(regs) != 1:
            ambiguous.add(r.transfer_id)
            continue
        chains.setdefault(regs[0], []).append(r)
    after_locs = {reg: g[LOC].drop_duplicates() for reg, g in after.groupby("registration")}
    rows = []
    for reg in sorted(set(b.index) | set(after_locs)):
        chain = chains.get(reg, [])
        row = {"registration": reg, "asset_id": "", "before": "", "after": "", "transfers": len(chain), "class": ""}
        if reg not in b.index:
            a = after_locs[reg].iloc[0]
            row.update({"after": "/".join(a), "class": "NEW_AFTER"})
            rows.append(row)
            continue
        start = tuple(b.loc[reg, LOC])
        row.update({"asset_id": norm_id(b.at[reg, "asset_id"]), "before": "/".join(start)})
        if reg not in after_locs:
            row["class"] = "MISSING_AFTER"
            rows.append(row)
            continue
        locs = after_locs[reg]
        row["after"] = " + ".join("/".join(x) for x in locs.to_numpy())
        if locs["operator_id"].nunique() > 1:
            row["class"] = "DUAL_OPERATOR"
            rows.append(row)
            continue
        end = tuple(locs.iloc[0])
        if not chain:
            row["class"] = "UNCHANGED" if end == start else "MOVED_WITHOUT_TRANSFER"
            rows.append(row)
            continue
        here, received, broken = start, True, False
        for r in chain:
            if (r.from_operator, r.from_depot, r.from_package) != here:
                broken = True
            here = (r.to_operator, r.to_depot, r.to_package)
            if str(r.receive_date).strip() == "" or str(r.received_by).strip() == "":
                received = False
        if broken or here != end:
            row["class"] = "TRANSFER_NOT_REFLECTED"
        elif not received:
            row["class"] = "TRANSFER_NO_RECEIPT"
        else:
            row["class"] = "RETURNED" if end == start else "TRANSFERRED"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["ambiguous_transfers"] = sorted(ambiguous)
    return out


def roll_forward(before: pd.DataFrame, after: pd.DataFrame, transfers: pd.DataFrame) -> pd.DataFrame:
    """Per operator: opening rows, less buses released to another operator, plus buses received from another
    operator (receiving record present), compared with the rows in the register after the transition."""
    cross = transfers[transfers["from_operator"] != transfers["to_operator"]]
    received = cross[cross["receive_date"].astype(str).str.strip() != ""]
    ops = sorted(set(before["operator_id"]) | set(after["operator_id"]))
    rows = []
    for op in ops:
        opening = int((before["operator_id"] == op).sum())
        out_ = int((cross["from_operator"] == op).sum())
        in_ = int((received["to_operator"] == op).sum())
        closing = int((after["operator_id"] == op).sum())
        rows.append({"operator_id": op, "opening": opening, "released": out_, "received": in_,
                     "expected_closing": opening - out_ + in_, "register_closing": closing,
                     "difference": closing - (opening - out_ + in_)})
    return pd.DataFrame(rows)


def summary(classes: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame) -> dict:
    counts = {c: int((classes["class"] == c).sum()) for c in CLASSES}
    accounted = sum(counts[c] for c in ACCOUNTED)
    return {
        "rows_before": int(len(before)), "rows_after": int(len(after)),
        "distinct_buses_before": int(before["registration"].nunique()),
        "distinct_buses_after": int(after["registration"].nunique()),
        "row_counts_tie": bool(len(before) == len(after)),
        "classes": counts, "accounted_for": accounted, "exceptions": int(len(classes) - accounted),
        "total_classified": int(len(classes)),
        "ambiguous_transfers": classes.attrs.get("ambiguous_transfers", []),
    }


def findings(classes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The reconciliation exceptions in the shape the scoring in validate.score expects."""
    pick = lambda c: classes[classes["class"] == c][["registration", "asset_id"]].reset_index(drop=True)
    return {"transfer_no_receipt": pick("TRANSFER_NO_RECEIPT"), "moved_without_transfer": pick("MOVED_WITHOUT_TRANSFER"),
            "missing_after": pick("MISSING_AFTER")}
