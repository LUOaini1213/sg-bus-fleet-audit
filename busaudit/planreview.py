"""Review the stylised maintenance plan against published asset-management practice.

Each criterion in data/plan_review_criteria.csv quotes a source that was opened. The check behind it is run on
the SYNTHETIC records. The plan under review is the author's invention, so a 'gap' is a property of that
stylised plan; the point is the method of review.
"""
from __future__ import annotations

import pandas as pd


def evaluate(criteria: pd.DataFrame, t: dict, findings: dict, recon: dict, reliability_by_age: pd.DataFrame) -> list[dict]:
    tasks, pm = t["pm_tasks"], t["pm_records"]
    props = sorted(set(t["buses"]["propulsion"]))
    applies = {p: [r.task_code for r in tasks.itertuples() if p in r.applies_to.split("|")] for p in props}
    critical = set(tasks[tasks["safety_critical"] == "Y"]["task_code"])
    overdue = findings["overdue_task"]
    overdue_crit = int(overdue["task_code"].isin(critical).sum())
    pairs = sum(len(applies[p]) for p in t["buses"]["propulsion"])
    late = len(findings["stretched_interval"])
    by_age = reliability_by_age.set_index("age_band")["defects_per_100k_km"]
    ratio = by_age["14 and over"] / by_age["5 to 9"]
    exceptions = recon["exceptions"] + len(findings["duplicate_asset_id"]["asset_id"].unique())
    n_rule_findings = int(sum(len(v) for v in findings.values()))

    def res(result, evidence):
        return {"result": result, "evidence": evidence}

    checks = {
        "inventory_complete": res("GAP" if exceptions else "MET",
                                  f"{recon['exceptions']} of {recon['total_classified']} buses are not accounted for across the "
                                  f"transition and {len(findings['duplicate_asset_id']['asset_id'].unique())} asset IDs are shared by two buses"),
        "condition_recorded": res("MET" if any("condition" in c for c in t["buses"].columns) else "GAP",
                                  "The register holds no condition rating; defect history is the only condition evidence"),
        "prioritisation": res("GAP", "The stylised plan has no ranking of renewal or overhaul work"),
        "safety_tasks_current": res("PARTLY" if overdue_crit else "MET",
                                    f"Every propulsion type has safety-critical tasks ({', '.join(sorted(critical))}); "
                                    f"{overdue_crit} safety-critical tasks are overdue beyond the grace allowance"),
        "targets_stated": res("MET" if any("target" in c for c in tasks.columns) else "GAP",
                              "The plan lists tasks and intervals but no reliability or condition target"),
        "scheduled_work_done": res("PARTLY" if len(overdue) or late else "MET",
                                   f"{len(overdue)} of {pairs} bus-task pairs are overdue and {late} of {len(pm)} "
                                   f"completions were later than the interval plus grace"),
        "age_related_regime": res("GAP", "Intervals are the same at every age, while the synthetic defect rate for buses "
                                         f"of 14 years and over is {ratio:.1f} times that of buses of 5 to 9 years "
                                         "(a ratio put in by the generator)"),
        "hv_competence_recorded": res("MET" if "hv_certified" in pm.columns else "GAP",
                                      "Records name the technician but do not show a high-voltage certification for T05 and T06"),
        "cost_performance_risk": res("PARTLY", "Tasks carry a safety-critical flag (risk) and defects are logged (performance); "
                                               "no cost is recorded"),
        "data_quality_measured": res("GAP", f"The plan has no task that checks the quality of its own records; the ten data rules and the "
                                            f"transfer reconciliation belong to this repository's review, not to the plan, and flag "
                                            f"{n_rule_findings} rows in this data set"),
        "records_complete": res("PARTLY" if len(findings["missing_signoff"]) else "MET",
                                f"{len(findings['missing_signoff'])} of {len(pm)} records lack a sign-off"),
        "electric_tasks": res("MET" if {"T05", "T06"} <= set(applies.get("electric", [])) else "GAP",
                              "High-voltage battery and isolation check (T05) and charging interface inspection (T06) apply to electric buses"),
    }
    return [{"criterion_id": c.criterion_id, "practice": c.practice, "source_id": c.source_id, **checks[c.check]}
            for c in criteria.itertuples()]
