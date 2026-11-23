"""Parameters of the stylised fleet, the ILLUSTRATIVE maintenance regime and the audit programme.

Nothing here is a real operator's, manufacturer's or LTA's figure unless the comment names a source ID from
data/sources.csv. Labels: REAL (official figure), DERIVED (computed from official figures), ASSUMPTION
(author's choice), ILLUSTRATIVE (stands in for something that is not public), SYNTHETIC (generated).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SYN = DATA / "synthetic"
RESULTS = ROOT / "results"

SEED = 20261124

# Dates (SYNTHETIC timeline; the reference date equals the as-of date of the official statistics, S04 to S06).
REF_DATE = date(2025, 12, 31)
WINDOW_START = date(2024, 1, 1)
SNAPSHOT_BEFORE = date(2025, 9, 30)
TRANSITION_DATE = date(2025, 10, 5)
SPARE_RETURN_DUE = date(2025, 11, 30)

SCALE = 10                    # ASSUMPTION: the stylised fleet is one tenth of the registered omnibus population
HYBRID_ALL_BUSES = 50         # REAL count of diesel-electric buses of all categories (S05); ASSUMPTION that they are public buses
N_PACKAGES = 14               # REAL number of bus packages (S01)
N_OPERATORS = 4               # REAL number of operators (S01); the synthetic ones are called Operator A to D
SPARES_PER_PACKAGE = 4        # ASSUMPTION
SPARES_BAND = (0.07, 0.13)    # ILLUSTRATIVE permitted spares ratio (spare buses / scheduled buses)
UTILISATION = 0.9             # ASSUMPTION: share of days a bus runs
DAILY_KM_RANGE = (170, 260)   # ASSUMPTION

# ILLUSTRATIVE preventive-maintenance regime. Not any manufacturer's or operator's regime.
GRACE = 0.10                  # ILLUSTRATIVE: a task may run up to 10% over its interval before it counts as a deviation
TASKS = [
    # code, description, interval in days, propulsion types it applies to, safety-critical
    ("T01", "Safety check: brakes, tyres, steering, lights, doors", 42, ("diesel", "hybrid", "electric"), True),
    ("T02", "Intermediate service: engine oil and filters", 90, ("diesel", "hybrid"), False),
    ("T03", "Major service", 180, ("diesel", "hybrid", "electric"), False),
    ("T04", "Annual check: fire detection and suppression, thermal scan", 365, ("diesel", "hybrid", "electric"), True),
    ("T05", "High-voltage battery and isolation check", 90, ("hybrid", "electric"), True),
    ("T06", "Charging interface inspection", 180, ("electric",), False),
]
TASK_INTERVAL = {t[0]: t[2] for t in TASKS}
TASK_SAFETY = {t[0]: t[4] for t in TASKS}

# REAL frequency (S13: omnibuses are inspected six-monthly); expressing it as 183 days is an ASSUMPTION.
INSPECTION_INTERVAL_DAYS = 183

# SYNTHETIC defect model (ASSUMPTION): defects per bus-year by age, a bathtub shape put in by hand.
DEFECT_BASE_PER_YEAR = 6.0
DEFECT_AGE_FACTOR = [(1, 1.6), (10, 1.0), (14, 1.4), (99, 1.9)]   # (age below, multiplier)
DEFECT_ELECTRIC_FACTOR = 0.8
DEFECT_HOT_DEPOT = ("DEP-05", 1.5)       # one depot is given a higher defect rate so risk ranking has something to find
IN_SERVICE_FAILURE_SHARE = 0.25
REPEAT_SHARE = 0.10
REPEAT_SHARE_HOT_DEPOT = 0.25
REPEAT_WINDOW_DAYS = 30                  # ASSUMPTION: same bus, same system, within 30 days counts as a repeat defect

# Planted problems (SYNTHETIC): how many of each kind the generator plants.
PLANT = {
    "OVERDUE_TASK": 20, "STRETCHED_INTERVAL": 15, "MISSING_SIGNOFF": 18, "ODOMETER_ROLLBACK": 8,
    "DUPLICATE_ASSET_ID": 3, "DUAL_OPERATOR": 2, "TRANSFER_NO_RECEIPT": 4, "MOVED_WITHOUT_TRANSFER": 2,
    "MISSING_AFTER": 2, "SPARE_NOT_RETURNED": 3, "SPARES_RATIO_BREACH": 2, "INSPECTION_OVERDUE": 6,
}

# Audit programme (ASSUMPTION unless stated).
AUDIT_PERIOD_START = date(2025, 1, 1)
AUDIT_CONFIDENCE = 0.95
AUDIT_TOLERABLE_RATE = 0.05
AUDIT_ALLOWED_DEVIATIONS = 1
AUDIT_DEPOTS = 3
AUDIT_SEED = 7
RISK_WEIGHTS = {"mean_age": 0.25, "electric_share": 0.15, "defects_per_100k_km": 0.30, "repeat_rate": 0.30}
