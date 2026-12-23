"""Run every analysis on the committed SYNTHETIC tables and write results/*.json.

Run: python -m busaudit.report            (works offline; reads only files in the repository)
"""
from __future__ import annotations

import csv
import json
from datetime import date

import pandas as pd

from . import audit as A
from . import config as C
from . import faulttree as FT
from . import generate as G
from . import planreview as PR
from . import reconcile as RC
from . import reliability as R
from . import sampling as S
from . import validate as V


def rnd(x, n=4):
    if isinstance(x, float):
        return round(x, n)
    if isinstance(x, dict):
        return {k: rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, n) for v in x]
    if hasattr(x, "item"):
        return rnd(x.item(), n)
    return x


def records(df: pd.DataFrame) -> list[dict]:
    return rnd(json.loads(df.to_json(orient="records")))


def read_rows(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def calibration(t: dict) -> dict:
    stats = G.read_stats()
    omni = G.stat(stats, "omnibus_population", "end_2025")
    e_pub = G.stat(stats, "electric_public_buses", "planned_deployed_by_early_2026")
    b = t["buses"]
    n = len(b)
    ages = stats[stats["series"] == "all_bus_age"]
    official = ages.set_index(ages["key"].astype(int))["value"]
    syn_age = pd.Series([R.age_on(date.fromisoformat(d), C.REF_DATE) for d in b["in_service_date"]]).value_counts()
    rows = []
    for band in official.index:
        o, s = official[band] / official.sum(), syn_age.get(band, 0) / n
        rows.append({"age": int(band), "official_all_buses": int(official[band]), "official_share": o,
                     "synthetic": int(syn_age.get(band, 0)), "synthetic_share": s, "difference_pp": (s - o) * 100})
    prop = b["propulsion"].value_counts()
    return rnd({
        "official_omnibuses_end_2025": omni, "scale": C.SCALE, "synthetic_buses": n,
        "size_difference_pct": (n * C.SCALE - omni) / omni * 100,
        "propulsion": {k: int(prop.get(k, 0)) for k in ("diesel", "hybrid", "electric")},
        "electric_share_synthetic_pct": prop.get("electric", 0) / n * 100,
        "electric_share_derived_pct": e_pub / omni * 100,
        "age_bands": rows,
        "age_max_abs_difference_pp": max(abs(r["difference_pp"]) for r in rows),
        "caveats": [
            "Official age and fuel tables cover all 18,357 buses of every category, not the 6,067 omnibuses alone",
            "The electric share divides a planned deployment figure (420, early 2026) by the end-2025 omnibus count",
            "Which buses are electric or hybrid, and every operator, depot and package, is invented",
        ],
    }, 3)


def _spares_listed_twice(after: pd.DataFrame) -> int:
    """Spare rows that belong to a bus recorded under two operators (each such bus inflates a spares count by one)."""
    spare = after[after["status"].isin(["SPARE", "TRANSITION_SPARE"])]
    dual = set(V.dual_operator(after)["registration"])
    return int(spare[spare["registration"].isin(dual)]["registration"].nunique())


def _spares_missing(before: pd.DataFrame, classes: pd.DataFrame) -> int:
    """Buses that were spares before the transition and are missing from the register after it."""
    gone = set(classes[classes["class"] == "MISSING_AFTER"]["registration"])
    return int(((before["status"] == "SPARE") & before["registration"].isin(gone)).sum())


def run() -> dict:
    t = G.load()
    key = t["planted_problems"]
    f = V.run_all(t)
    classes = RC.classify(t["register_before"], t["register_after"], t["transfers"])
    f.update(RC.findings(classes))
    recon = RC.summary(classes, t["register_before"], t["register_after"])
    scores = V.score(f, key)
    dup_ids = set(f["duplicate_asset_id"]["asset_id"])
    odo_clean = f["odometer_rollback"][~f["odometer_rollback"]["asset_id"].isin(dup_ids)]
    totals = {k: int(sum(s[k] for s in scores)) for k in
              ("planted", "hits", "misses", "misses_within_grace", "misses_unexplained", "false_alarms",
               "false_alarms_from_duplicate_ids", "false_alarms_other")}
    validation = {
        "rules": {k: int(len(v)) for k, v in f.items()},
        "score": scores, "totals": totals,
        "odometer_rule_after_excluding_shared_ids": {
            "flags": int(len(odo_clean)), "planted": int((key["type"] == "ODOMETER_ROLLBACK").sum()),
            "hits": int(odo_clean["record_id"].isin(key[key["type"] == "ODOMETER_ROLLBACK"]["record_id"]).sum())},
        "orphan_asset_ids": f["orphan_records"]["asset_id"].tolist(),
        "orphans_match_missing_buses": bool(set(f["orphan_records"]["asset_id"]) ==
                                            set(key[key["type"] == "MISSING_AFTER"]["asset_id"])),
        "grace": C.GRACE,
    }
    reconciliation = {**recon, "roll_forward": records(RC.roll_forward(t["register_before"], t["register_after"], t["transfers"])),
                      "spares": records(V.spares_ratio(t["register_after"], t["packages"])),
                      "spares_band": list(C.SPARES_BAND), "transfer_rows": int(len(t["transfers"])),
                      "spare_rows_listed_twice": int(_spares_listed_twice(t["register_after"])),
                      "spares_missing_after": int(_spares_missing(t["register_before"], classes)),
                      "exceptions_list": records(classes[~classes["class"].isin(RC.ACCOUNTED)])}

    # reliability
    expo = R.exposure(t["buses"])
    d = R.with_bus(t["defects"], t["buses"])
    by_age = R.by_group(d, expo, "age_band")
    by_age["order"] = by_age["age_band"].map({b[2]: i for i, b in enumerate(R.AGE_BANDS)})
    by_age = by_age.sort_values("order").drop(columns="order")
    by_prop = R.by_group(d, expo, "propulsion")
    fails = int((d["in_service_failure"] == "Y").sum())
    reliability = {
        "fleet": {"km": float(expo["km"].sum()), "defects": int(len(d)), "in_service_failures": fails,
                  "mdbf_km": R.mdbf(float(expo["km"].sum()), fails), "repeat_defects": int(d["repeat"].sum()),
                  "repeat_rate": float(d["repeat"].mean())},
        "by_age_band": records(by_age), "by_propulsion": records(by_prop),
        "repeat_window_days": C.REPEAT_WINDOW_DAYS,
        "note": "Defect rates by age, propulsion and depot were set in the generator; these figures return those inputs",
    }

    # audit programme
    factors = A.bus_factors(t)
    risk = A.depot_risk(factors)
    selected = A.select_depots(risk, C.AUDIT_DEPOTS)
    n = S.sample_size(C.AUDIT_CONFIDENCE, C.AUDIT_TOLERABLE_RATE, C.AUDIT_ALLOWED_DEVIATIONS)
    intervals = dict(zip(t["pm_tasks"]["task_code"], t["pm_tasks"]["interval_days"]))
    pop = A.audit_population(t["pm_records"], selected)
    sample = A.draw_sample(pop, n)
    dev = A.deviations(t["pm_records"], intervals)
    evaluation = A.evaluate_sample(sample, pop, dev)
    # chance that one random draw of this size contains none of the deviating records (hypergeometric, depots independent)
    deviating = set(dev[dev[list(A.ATTRIBUTES)].any(axis=1)]["record_id"])
    none_seen = 1.0
    for _, g in pop.groupby("depot_id"):
        none_seen *= S.hypergeom_cdf(0, len(g), int(g["record_id"].isin(deviating).sum()), min(n, len(g)))
    brisk = A.bus_risk(factors)
    targeted = brisk[brisk["depot_id"].isin(selected)].groupby("depot_id").head(5).copy()
    for c in ("defects", "repeats"):        # whole numbers unless an asset ID is shared (see audit.bus_factors)
        targeted[c] = pd.Series([int(x) if x == int(x) else x for x in targeted[c]], index=targeted.index, dtype=object)
    reg_depot = t["register_after"].assign(a=t["register_after"]["asset_id"].map(V.norm_id)).drop_duplicates("a").set_index("a")["depot_id"]
    pm_depot = t["pm_records"].set_index("record_id")["depot_id"]
    register = []
    unit = {"dual_operator": ["registration"], "duplicate_asset_id": ["asset_id"]}
    for rule, df in f.items():
        if rule == "odometer_rollback":
            df = odo_clean      # flags on asset IDs shared by two buses are artefacts of the shared ID, not findings
        df = df.drop_duplicates(unit[rule]) if rule in unit else df
        if rule == "overdue_task":
            crit = df["task_code"].map(C.TASK_SAFETY)
            cats = [A.classify_finding(rule, bool(c)) for c in crit]
        else:
            cats = [A.classify_finding(rule)] * len(df)
        if "record_id" in df.columns:
            depots = df["record_id"].map(pm_depot)
        elif "asset_id" in df.columns:
            depots = df["asset_id"].map(V.norm_id).map(reg_depot).fillna("not in register")
        else:
            depots = df["package_id"].map(t["packages"].set_index("package_id")["depot_after"])
        for cat, dep in zip(cats, depots):
            register.append({"rule": rule, "category": cat, "depot_id": dep})
    reg = pd.DataFrame(register)
    by_rule = reg.groupby(["category", "rule"]).size().reset_index(name="count")
    by_depot = reg.groupby(["depot_id", "category"]).size().unstack(fill_value=0).reset_index()
    audit = {
        "risk_weights": C.RISK_WEIGHTS, "depot_risk": records(risk), "selected_depots": selected,
        "top_by_score_only": risk["depot_id"].head(C.AUDIT_DEPOTS).tolist(),
        "confidence": C.AUDIT_CONFIDENCE, "tolerable_rate": C.AUDIT_TOLERABLE_RATE,
        "allowed_deviations": C.AUDIT_ALLOWED_DEVIATIONS, "sample_size_per_depot": n,
        "sample_size_table": [{"confidence": c, "tolerable_rate": r, "allowed": k, "n": S.sample_size(c, r, k)}
                              for c in (0.90, 0.95) for r in (0.10, 0.05, 0.02) for k in (0, 1)],
        "chance_of_missing": [{"true_rate": p, "probability_sample_passes": S.prob_accept(n, p, C.AUDIT_ALLOWED_DEVIATIONS)}
                              for p in (0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.10)],
        "audit_period_start": C.AUDIT_PERIOD_START.isoformat(), "population_records": int(len(pop)),
        "sample_records": int(len(sample)), "evaluation": rnd(evaluation, 5),
        "sample_deviations": int(sum(e["deviations"] for e in evaluation)),
        "sample_deviations_on_shared_ids": int(sample[sample["record_id"].isin(f["odometer_rollback"]["record_id"])]
                                               ["asset_id"].map(V.norm_id).isin(dup_ids).sum()),
        "sample_seed": C.AUDIT_SEED, "chance_a_draw_sees_none": none_seen,
        "tests_supported": int(sum(e["supported"] for e in evaluation)), "tests_total": len(evaluation),
        "population_deviations_in_audited_depots": int(sum(e["population_deviations"] for e in evaluation)),
        "targeted_buses": records(targeted[["depot_id", "registration", "propulsion", "age_years", "defects", "repeats", "score"]]),
        "findings_by_rule": records(by_rule), "findings_by_depot": records(by_depot),
        "findings_total": {c: int((reg["category"] == c).sum()) for c in ("MAJOR", "MINOR", "OBSERVATION")},
        "category_meaning": A.CATEGORY_MEANING,
    }

    plan = PR.evaluate(pd.DataFrame(read_rows(C.DATA / "plan_review_criteria.csv")), t, f, recon, by_age)
    plan_review = {"criteria": plan, "counts": {k: sum(1 for p in plan if p["result"] == k) for k in ("MET", "PARTLY", "GAP")}}

    tree = json.loads((C.SYN / "fault_tree.json").read_text(encoding="utf-8"))
    actions = read_rows(C.SYN / "preventive_actions.csv")
    incident = {"top_event": tree["name"], "top_probability_per_bus_year": FT.probability(tree),
                "minimal_cut_sets": [sorted(s) for s in FT.cut_sets(tree)],
                "tracker": FT.tracker_status(actions, C.REF_DATE), "tracker_as_at": C.REF_DATE.isoformat(),
                "label": "SYNTHETIC incident, ILLUSTRATIVE probabilities"}

    facts = read_rows(C.DATA / "facts.csv")
    chk = read_rows(C.DATA / "checklist_sources.csv")
    facts_summary = {
        "facts": len(facts), "verified": sum(r["status"] == "VERIFIED" for r in facts),
        "unverified": sum(r["status"] == "UNVERIFIED" for r in facts),
        "sources": len(read_rows(C.DATA / "sources.csv")),
        "checklist": {c: {"items": sum(r["checklist"] == c for r in chk),
                          "sourced": sum(r["checklist"] == c and r["basis"] == "SOURCED" for r in chk),
                          "assumption": sum(r["checklist"] == c and r["basis"] == "ASSUMPTION" for r in chk)}
                      for c in ("SPEC", "FAI")},
    }
    meta = {"seed": C.SEED, "reference_date": C.REF_DATE.isoformat(), "records_from": C.WINDOW_START.isoformat(),
            "transition_date": C.TRANSITION_DATE.isoformat(),
            "rows": {k: int(len(v)) for k, v in t.items()},
            "planted": {k: int(v) for k, v in key["type"].value_counts().sort_index().items()},
            "planted_total": int(len(key))}
    return {"calibration": calibration(t), "validation": rnd(validation), "reconciliation": rnd(reconciliation),
            "reliability": rnd(reliability, 3), "audit": rnd(audit, 5), "plan_review": plan_review,
            "incident": rnd(incident, 8), "facts": facts_summary, "meta": meta}


def write(results: dict) -> None:
    C.RESULTS.mkdir(exist_ok=True)
    for name, obj in results.items():
        (C.RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8", newline="\n")


def main() -> None:
    res = run()
    write(res)
    v, r = res["validation"]["totals"], res["reconciliation"]
    print(f"planted {v['planted']}, hits {v['hits']}, misses {v['misses']} (within grace {v['misses_within_grace']}), "
          f"false alarms {v['false_alarms']}")
    print(f"reconciliation: {r['accounted_for']} accounted for, {r['exceptions']} exceptions of {r['total_classified']}")


if __name__ == "__main__":
    main()
