"""Plant bugs in the core logic one at a time and check that the test suite notices each one.

Usage: python scripts/mutate.py --record first|final|ci [--require-all]
Tests marked `golden` (they run on the committed data set) and `slow` are excluded, so a kill has to come from a
test with hand-worked expectations on a few invented rows. Every file is restored after its mutant has run (and
again on exit). Results go to results/mutation.json under the given key. Mutants judged equivalent (no input can
tell them apart) are listed in EQUIVALENT with a reason.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "mutation.json"
PYTEST = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "not golden and not slow",
          "--deselect", "tests/test_repo.py::test_mutation_record_is_complete",
          "--deselect", "tests/test_repo.py::test_generated_documents_are_up_to_date"]
VAL, REC, SAM, REL, AUD, FT, GEN = ("busaudit/validate.py", "busaudit/reconcile.py", "busaudit/sampling.py",
                                    "busaudit/reliability.py", "busaudit/audit.py", "busaudit/faulttree.py",
                                    "busaudit/generate.py")

MUTANTS = [
    # validation rules
    (VAL, 'return str(s).strip().upper()', 'return str(s).upper()'),
    (VAL, 'out = r[r["asset_id"].isin(n[n > 1].index)][["asset_id", "registration"]].drop_duplicates()',
     'out = r[r["asset_id"].isin(n[n >= 1].index)][["asset_id", "registration"]].drop_duplicates()'),
    (VAL, 'n = register.groupby("registration")["operator_id"].nunique()', 'n = register.groupby("registration")["depot_id"].nunique()'),
    (VAL, 'out = d[d["odometer_km"] < prev].assign(previous_km=prev[d["odometer_km"] < prev].astype(int))',
     'out = d[d["odometer_km"] <= prev].assign(previous_km=prev[d["odometer_km"] <= prev].astype(int))'),
    (VAL, 'return d.sort_values(["asset_id", "done", "record_id"], kind="stable")', 'return d.sort_values(["asset_id", "record_id"], kind="stable")'),
    (VAL, 'out = pm[_blank(pm["technician_id"]) | _blank(pm["supervisor_id"])]', 'out = pm[_blank(pm["supervisor_id"])]'),
    (VAL, 'return s.fillna("").astype(str).str.strip() == ""', 'return s.fillna("").astype(str) == ""'),
    (VAL, 'limit = d["task_code"].map(intervals) * (1.0 + grace)', 'limit = d["task_code"].map(intervals) * 1.0'),
    (VAL, 'late = gap > limit', 'late = gap >= limit'),
    (VAL, 'gap = d.groupby(["asset_id", "task_code"])["done"].diff().dt.days', 'gap = d.groupby(["asset_id"])["done"].diff().dt.days'),
    (VAL, 'if days > t.interval_days * (1.0 + grace):', 'if days >= t.interval_days * (1.0 + grace):'),
    (VAL, 'base = max(pd.Timestamp(b.in_service_date), pd.Timestamp(window_start))', 'base = min(pd.Timestamp(b.in_service_date), pd.Timestamp(window_start))'),
    (VAL, 'if b.propulsion not in t.applies_to.split("|"):', 'if False:'),
    (VAL, 'if days > interval_days:', 'if days >= interval_days:'),
    (VAL, '            base = pd.Timestamp(b.in_service_date)', '            base = ref'),
    (VAL, 'out = ids[~ids.isin(known)].value_counts()', 'out = ids[ids.isin(known)].value_counts()'),
    (VAL, 'spare = register[register["status"].isin(["SPARE", "TRANSITION_SPARE"])].groupby("package_id").size()',
     'spare = register[register["status"].isin(["SPARE"])].groupby("package_id").size()'),
    (VAL, 'out["breach"] = (out["ratio"] < band[0]) | (out["ratio"] > band[1])', 'out["breach"] = (out["ratio"] <= band[0]) | (out["ratio"] > band[1])'),
    (VAL, 'out["breach"] = (out["ratio"] < band[0]) | (out["ratio"] > band[1])', 'out["breach"] = out["ratio"] > band[1]'),
    (VAL, 'out["breach"] = (out["ratio"] < band[0]) | (out["ratio"] > band[1])', 'out["breach"] = (out["ratio"] < band[0]) | (out["ratio"] >= band[1])'),
    (VAL, 'back = t[(t["reason"] == "TRANSITION_SPARE_RETURN") & ~_blank(t["receive_date"])]', 'back = t[(t["reason"] == "TRANSITION_SPARE_RETURN")]'),
    (VAL, 'if not came_back and r.expected_return_date < ref_date.isoformat():', 'if not came_back and r.expected_return_date <= ref_date.isoformat():'),
    (VAL, 'w = planted[planted["magnitude"].astype(float) <= 1.0 + grace]', 'w = planted[planted["magnitude"].astype(float) < 1.0 + grace]'),
    (VAL, 'false = f - p', 'false = f'),
    (VAL, 'false_dup = {x for x in false if lookup.get(x) in dup_ids}', 'false_dup = set(false)'),
    # reconciliation
    (REC, 'if locs["operator_id"].nunique() > 1:', 'if locs["operator_id"].nunique() > 2:'),
    (REC, 'row["class"] = "UNCHANGED" if end == start else "MOVED_WITHOUT_TRANSFER"', 'row["class"] = "UNCHANGED"'),
    (REC, 'if str(r.receive_date).strip() == "" or str(r.received_by).strip() == "":', 'if str(r.receive_date).strip() == "":'),
    (REC, 'if broken or here != end:', 'if here != end:'),
    (REC, 'if broken or here != end:', 'if broken:'),
    (REC, 'elif not received:', 'elif False:'),
    (REC, 'row["class"] = "RETURNED" if end == start else "TRANSFERRED"', 'row["class"] = "TRANSFERRED"'),
    (REC, 'tr = transfers.sort_values(["release_date", "transfer_id"], kind="stable")', 'tr = transfers'),
    (REC, 'if len(regs) != 1:', 'if len(regs) == 0:'),
    (REC, 'cross = transfers[transfers["from_operator"] != transfers["to_operator"]]', 'cross = transfers'),
    (REC, 'received = cross[cross["receive_date"].astype(str).str.strip() != ""]', 'received = cross'),
    (REC, '"expected_closing": opening - out_ + in_, "register_closing": closing,', '"expected_closing": opening + out_ - in_, "register_closing": closing,'),
    (REC, 'accounted = sum(counts[c] for c in ACCOUNTED)', 'accounted = sum(counts[c] for c in CLASSES)'),
    (REC, 'ACCOUNTED = ("UNCHANGED", "TRANSFERRED", "RETURNED")', 'ACCOUNTED = ("UNCHANGED", "TRANSFERRED")'),
    # sampling arithmetic
    (SAM, 'return float(sum(comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k + 1)))',
     'return float(sum(comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k)))'),
    (SAM, 'while binom_cdf(allowed, n, tolerable_rate) > 1.0 - confidence + EPS:', 'while binom_cdf(allowed, n, tolerable_rate) > 1.0 - confidence + 0.01:'),
    (SAM, 'while binom_cdf(allowed, n, tolerable_rate) > 1.0 - confidence + EPS:', 'while binom_cdf(allowed, n, tolerable_rate) >= 1.0 - confidence - 0.002:'),
    (SAM, 'return binom_cdf(allowed, n, true_rate)', 'return binom_cdf(0, n, true_rate)'),
    (SAM, 'for i in range(min(k, n, deviants) + 1)) / total)', 'for i in range(min(k, n, deviants))) / total)'),
    (SAM, 'deviants = ceil(tolerable_rate * population - EPS)', 'deviants = int(tolerable_rate * population)'),
    (SAM, 'while n < population and hypergeom_cdf(allowed, population, deviants, n) > 1.0 - confidence + EPS:',
     'while n < population and hypergeom_cdf(0, population, deviants, n) > 1.0 - confidence + EPS:'),
    (SAM, 'if binom_cdf(deviations, n, mid) > 1.0 - confidence:', 'if binom_cdf(deviations, n, mid) > confidence:'),
    (SAM, '"supported": bool(ucl <= tolerable_rate + 1e-9)', '"supported": bool(ucl <= tolerable_rate * 2)'),
    (SAM, '"sample_rate": deviations / n, "upper_limit": ucl,', '"sample_rate": deviations / (n + 1), "upper_limit": ucl,'),
    # reliability measures
    (REL, 'return None if failures == 0 else km / failures', 'return None if failures == 0 else failures / km'),
    (REL, 'return (gap <= window_days).reindex(defects.index)', 'return (gap < window_days).reindex(defects.index)'),
    (REL, 'gap = d.groupby(["a", "system"])["t"].diff().dt.days', 'gap = d.groupby(["a"])["t"].diff().dt.days'),
    (REL, '"km": days * b.avg_daily_km * utilisation})', '"km": days * b.avg_daily_km})'),
    (REL, 'days = (seg_end - seg).days + 1', 'days = (seg_end - seg).days'),
    (REL, 'return int((d - in_service).days // 365.25)', 'return int((d - in_service).days // 365)'),
    (REL, 'out["defects_per_100k_km"] = out["defects"] / out["km"] * 100000.0', 'out["defects_per_100k_km"] = out["defects"] / out["km"] * 1000.0'),
    (REL, 'for r, d in zip(out["repeat_defects"], out["defects"])]', 'for r, d in zip(out["repeat_defects"], out["in_service_failures"])]'),
    (REL, '(5, 10, "5 to 9"), (10, 14, "10 to 13")', '(5, 9, "5 to 9"), (9, 14, "10 to 13")'),
    (REL, 'seg = max(start, ins)', 'seg = start'),
    # audit programme
    (AUD, 'return (s - s.min()) / span if span > 0 else s * 0.0', 'return (s - s.min()) / s.max() if span > 0 else s * 0.0'),
    (AUD, 'out = out.sort_values(["score", "depot_id"], ascending=[False, True], kind="stable").reset_index()',
     'out = out.sort_values(["score", "depot_id"], ascending=[True, True], kind="stable").reset_index()'),
    (AUD, 'if require_electric and not (r.head(k)["electric_share"] > 0).any():', 'if require_electric:'),
    (AUD, 'chosen = chosen[: k - 1] + [electric[0]]', 'chosen = chosen[1:] + [electric[0]]'),
    (AUD, '"defects_per_100k_km": g["defects"].sum() / g["km"].sum() * 100000.0,', '"defects_per_100k_km": g["defects"].mean() / g["km"].sum() * 100000.0,'),
    (AUD, 'p = pm[pm["depot_id"].isin(depots) & (pm["done_date"] >= start.isoformat())]', 'p = pm[pm["depot_id"].isin(depots) & (pm["done_date"] > start.isoformat())]'),
    (AUD, 'take = np.sort(rng.choice(len(g), size=min(n, len(g)), replace=False))', 'take = np.sort(rng.choice(len(g), size=min(n, len(g)), replace=True))'),
    (AUD, 'rng = np.random.default_rng(seed + k)', 'rng = np.random.default_rng(seed)'),
    (AUD, 'x = int(d.loc[g["record_id"], attr].sum())', 'x = int(d.loc[pop["record_id"], attr].sum())'),
    (AUD, 'if rule == "overdue_task" and not safety_critical:', 'if rule == "overdue_task":'),
    (AUD, 'out["on_time"] = pm["record_id"].isin(stretched_intervals(pm, intervals)["record_id"])',
     'out["on_time"] = pm["record_id"].isin(odometer_rollbacks(pm)["record_id"])'),
    (AUD, 'f["score"] = (minmax(f["age_years"]) + minmax(f["defects_per_100k_km"]) + minmax(f["repeats"])) / 3.0',
     'f["score"] = (minmax(f["age_years"]) - minmax(f["defects_per_100k_km"]) - minmax(f["repeats"])) / 3.0'),
    # fault tree and action tracker
    (FT, 'return 1.0 - out', 'return out'),
    (FT, 'ps = [probability(c) for c in node["children"]]', 'ps = [probability(c) for c in node["children"][:1]]'),
    (FT, 'return [s for s in sets if not any(o < s for o in sets)]', 'return sets'),
    (FT, 'sets = [frozenset().union(*combo) for combo in product(*parts)]', 'sets = [s for p in parts for s in p]'),
    (FT, 'if date.fromisoformat(a["due_date"]) < today:', 'if date.fromisoformat(a["due_date"]) <= today:'),
    (FT, 'if a["effectiveness_checked"] == "Y":', 'if True:'),
    # generator helpers
    (GEN, 'order = np.argsort(-(exact - base), kind="stable")', 'order = np.argsort(exact - base, kind="stable")'),
    (GEN, 'if age < below:', 'if age <= below:'),
]

# (mutant id, reason) for mutants no test can kill because they do not change behaviour
EQUIVALENT: list[tuple[int, str]] = []


def run_tests() -> bool:
    try:
        return subprocess.run(PYTEST, cwd=ROOT, capture_output=True, timeout=180).returncode == 0
    except subprocess.TimeoutExpired:
        return False        # a mutant that hangs the suite has been noticed


def count_tests() -> int:
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", out)
    return int(m.group(1)) if m else 0


def main(argv: list[str]) -> int:
    key = argv[argv.index("--record") + 1] if "--record" in argv else "final"
    originals = {}
    for rel, old, _ in MUTANTS:
        text = (ROOT / rel).read_bytes().decode("utf-8")
        if text.count(old) != 1:
            print(f"pattern not unique in {rel}: {old[:70]}")
            return 2
        originals[rel] = (ROOT / rel).read_bytes()
    if not run_tests():
        print("suite fails on unmutated code; aborting")
        return 2
    survivors = []
    try:
        for i, (rel, old, new) in enumerate(MUTANTS, 1):
            path = ROOT / rel
            src = originals[rel]
            try:
                path.write_bytes(src.decode("utf-8").replace(old, new).encode("utf-8"))
                killed = not run_tests()
            finally:
                path.write_bytes(src)
            print(f"mutant {i:2d} {'killed ' if killed else 'SURVIVED'} {rel}: {new.strip()[:70]}", flush=True)
            if not killed:
                survivors.append({"id": i, "file": rel, "original": old.strip(), "mutation": new.strip()})
    finally:
        for rel, src in originals.items():
            (ROOT / rel).write_bytes(src)
    if not run_tests():
        print("suite fails after restoring files; check the working tree")
        return 2
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    data["n_mutants"] = len(MUTANTS)
    data["tests_collected"] = count_tests()
    data["equivalent"] = [{"id": i, "reason": r} for i, r in EQUIVALENT]
    data["files"] = sorted({rel for rel, _, _ in MUTANTS})
    data[key] = {"total": len(MUTANTS), "killed": len(MUTANTS) - len(survivors), "survivors": survivors}
    if key != "ci":
        OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{key}: killed {len(MUTANTS) - len(survivors)} / {len(MUTANTS)}")
    equivalent_ids = {i for i, _ in EQUIVALENT}
    real = [s for s in survivors if s["id"] not in equivalent_ids]
    return 1 if "--require-all" in argv and real else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
