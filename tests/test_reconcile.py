"""Hand-worked transition: nine invented buses, one in each reconciliation class."""
import pandas as pd

from busaudit import reconcile as RC

A, C_, B = ("OP-A", "D3", "P5"), ("OP-C", "D8", "P5"), ("OP-B", "D4", "P6")


def reg(rows):
    return pd.DataFrame([{"registration": r, "asset_id": a, "operator_id": loc[0], "depot_id": loc[1], "package_id": loc[2],
                          "status": "IN_SERVICE"} for r, a, loc in rows])


def tr(rows):
    out = []
    for i, (asset, src, dst, rel, rec) in enumerate(rows, start=1):
        out.append({"transfer_id": f"TR-{i:02d}", "asset_id": asset, "reason": "X",
                    "from_operator": src[0], "from_depot": src[1], "from_package": src[2],
                    "to_operator": dst[0], "to_depot": dst[1], "to_package": dst[2],
                    "release_date": rel, "released_by": "R1", "receive_date": rec, "received_by": "R2" if rec else ""})
    return pd.DataFrame(out)


BEFORE = reg([("R1", "B1", A), ("R2", "B2", A), ("R3", "B3", A), ("R4", "B4", A), ("R5", "B5", A),
              ("R6", "B6", B), ("R7", "B7", B), ("R8", "B8", A), ("R10", "B10", A)])
AFTER = reg([("R1", "B1", A),                    # unchanged
             ("R2", "B2", C_),                   # transferred with receipt
             ("R3", "B3", C_),                   # transferred, no receiving record
             ("R4", "B4", C_),                   # moved, no transfer record
             ("R5", "B5", A), ("R5", "B5", C_),  # listed under two operators
             ("R6", "B6", B),                    # lent and returned
             # R7 is missing
             ("R8", "B8", A),                    # transfer says it went to C; register still shows A
             ("R9", "B9", B),                    # new after
             ("R10", "B10", C_)])                # chain does not start where the bus was
TRANSFERS = tr([("B2", A, C_, "2025-10-05", "2025-10-05"),
                ("B3", A, C_, "2025-10-05", ""),
                ("B5", A, C_, "2025-10-05", "2025-10-05"),
                ("B6", B, C_, "2025-10-05", "2025-10-05"),
                ("b6 ", C_, B, "2025-11-20", "2025-11-20"),
                ("B8", A, C_, "2025-10-05", "2025-10-05"),
                ("B10", B, C_, "2025-10-05", "2025-10-05")])


def classes():
    return RC.classify(BEFORE, AFTER, TRANSFERS)


def test_each_bus_lands_in_the_expected_class():
    got = dict(zip(classes()["registration"], classes()["class"]))
    assert got == {"R1": "UNCHANGED", "R2": "TRANSFERRED", "R3": "TRANSFER_NO_RECEIPT", "R4": "MOVED_WITHOUT_TRANSFER",
                   "R5": "DUAL_OPERATOR", "R6": "RETURNED", "R7": "MISSING_AFTER", "R8": "TRANSFER_NOT_REFLECTED",
                   "R9": "NEW_AFTER", "R10": "TRANSFER_NOT_REFLECTED"}


def test_every_bus_is_classified_exactly_once():
    c = classes()
    assert c["registration"].is_unique
    assert set(c["registration"]) == set(BEFORE["registration"]) | set(AFTER["registration"])
    assert set(c["class"]) <= set(RC.CLASSES)


def test_summary_adds_up():
    s = RC.summary(classes(), BEFORE, AFTER)
    assert s["accounted_for"] == 3 and s["exceptions"] == 7 and s["total_classified"] == 10
    assert sum(s["classes"].values()) == 10
    assert (s["rows_before"], s["rows_after"], s["distinct_buses_before"], s["distinct_buses_after"]) == (9, 10, 9, 9)
    assert s["row_counts_tie"] is False


def test_received_by_blank_counts_as_no_receipt():
    t = TRANSFERS.copy()
    t.loc[0, "received_by"] = " "
    got = dict(zip(*[RC.classify(BEFORE, AFTER, t)[c] for c in ("registration", "class")]))
    assert got["R2"] == "TRANSFER_NO_RECEIPT"


def test_transfers_are_followed_in_date_order():
    t = TRANSFERS.iloc[::-1].reset_index(drop=True)       # file order reversed: the return row now comes first
    got = dict(zip(*[RC.classify(BEFORE, AFTER, t)[c] for c in ("registration", "class")]))
    assert got["R6"] == "RETURNED"


def test_transfer_on_a_shared_asset_id_is_set_aside_as_ambiguous():
    before = pd.concat([BEFORE, reg([("R11", "B2", B)])], ignore_index=True)
    after = pd.concat([AFTER, reg([("R11", "B2", B)])], ignore_index=True)
    c = RC.classify(before, after, TRANSFERS)
    assert c.attrs["ambiguous_transfers"] == ["TR-01"]
    got = dict(zip(c["registration"], c["class"]))
    assert got["R2"] == "MOVED_WITHOUT_TRANSFER" and got["R11"] == "UNCHANGED"


def test_roll_forward_by_operator():
    rf = RC.roll_forward(BEFORE, AFTER, TRANSFERS).set_index("operator_id")
    # OP-A: opens 7, releases B2 B3 B5 B8 (4), receives none -> 3 expected; register shows R1, R5, R8 = 3
    assert rf.loc["OP-A"].to_dict() == {"opening": 7, "released": 4, "received": 0, "expected_closing": 3, "register_closing": 3, "difference": 0}
    # OP-B: opens 2, releases B6 and B10 (2), receives B6 back (1) -> 1 expected; register shows R6, R9 = 2
    assert rf.loc["OP-B"].to_dict() == {"opening": 2, "released": 2, "received": 1, "expected_closing": 1, "register_closing": 2, "difference": 1}
    # OP-C: opens 0, releases B6 (1), receives B2 B5 B6 B8 B10 (5; B3 has no receipt) -> 4; register shows R2 R3 R4 R5 R10 = 5
    assert rf.loc["OP-C"].to_dict() == {"opening": 0, "released": 1, "received": 5, "expected_closing": 4, "register_closing": 5, "difference": 1}


def test_roll_forward_ignores_moves_inside_one_operator():
    t = tr([("B1", A, ("OP-A", "D1", "P1"), "2025-10-05", "2025-10-05")])
    rf = RC.roll_forward(BEFORE, BEFORE, t).set_index("operator_id")
    assert rf.loc["OP-A", "released"] == 0 and rf.loc["OP-A", "received"] == 0 and rf.loc["OP-A", "difference"] == 0


def test_findings_feed_the_scoring():
    f = RC.findings(classes())
    assert f["transfer_no_receipt"]["registration"].tolist() == ["R3"]
    assert f["moved_without_transfer"]["registration"].tolist() == ["R4"]
    assert f["missing_after"]["registration"].tolist() == ["R7"]
