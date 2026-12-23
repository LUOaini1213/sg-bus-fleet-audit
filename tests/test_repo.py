"""Repository hygiene: sourcing, labels, generated documents, and nothing private in tracked files."""
import csv
import json
import re
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rows(rel):
    with open(ROOT / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    return [ROOT / p for p in out] or [p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts]


def test_facts_have_the_required_fields_and_sources():
    facts, src = rows("data/facts.csv"), {r["source_id"]: r for r in rows("data/sources.csv")}
    assert len(facts) >= 30 and len({r["fact_id"] for r in facts}) == len(facts)
    for r in facts:
        assert r["status"] in ("VERIFIED", "UNVERIFIED"), r["fact_id"]
        assert r["claim"] and re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["as_of"]) and r["accessed"] == "2026-11-24"
        if r["status"] == "VERIFIED":
            assert r["quote"] and r["source_id"] in src and r["url"] == src[r["source_id"]]["url"], r["fact_id"]
            assert r["url"].startswith("https://") and r["publisher"]
    for s in src.values():
        assert s["url"].startswith("https://") and s["accessed"] == "2026-11-24" and s["terms"] and re.fullmatch(r"[0-9a-f]{64}", s["sha256"])


def test_every_quote_was_found_in_its_source():
    chk = json.loads((ROOT / "results/facts_check.json").read_text(encoding="utf-8"))
    assert chk["missing"] == []
    for name in ("facts.csv", "checklist_sources.csv", "plan_review_criteria.csv"):
        table = rows(f"data/{name}")
        quoted = sum(1 for r in table if r["quote"])
        assert chk["files"][name] == {"rows": len(table), "with_quote": quoted, "quote_found_in_source": quoted,
                                      "without_quote": len(table) - quoted}, name


def test_checklist_lines_are_sourced_or_marked_assumption():
    src = {r["source_id"] for r in rows("data/sources.csv")}
    chk = rows("data/checklist_sources.csv")
    assert {r["checklist"] for r in chk} == {"SPEC", "FAI"}
    for r in chk:
        if r["basis"] == "SOURCED":
            assert r["source_id"] in src and r["quote"], r["item_id"]
        else:
            assert r["basis"] == "ASSUMPTION" and not r["source_id"] and not r["quote"], r["item_id"]
    for r in rows("data/plan_review_criteria.csv"):
        assert r["source_id"] in src and r["quote"]
    cats = {r["category"] for r in rows("data/audit_checklist.csv")}
    assert cats == {"Work Instructions", "OEM-recommended regimes", "Regulatory requirements", "Industry standards", "Contractual obligations"}
    for r in rows("data/audit_checklist.csv"):
        assert (r["basis"] == "SOURCED") == bool(r["source_id"]) and r["source_id"] in src | {""}


def test_generated_documents_are_up_to_date():
    res = subprocess.run([sys.executable, "scripts/build_docs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


def test_readme_opens_with_the_notice_and_labels_everything():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    head = text[:900]
    for phrase in ("Read this first", "Personal portfolio project", "built with AI assistance", "not affiliated",
                   "endorsed by the Land Transport Authority", "no non-public information", "SYNTHETIC", "ILLUSTRATIVE",
                   "Wenjie Luo (GitHub LUOaini1213)"):
        assert phrase in head, phrase
    for label in ("REAL", "DERIVED", "ASSUMPTION", "ILLUSTRATIVE", "SYNTHETIC"):
        assert f"| {label}" in text, label
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert lic.startswith("MIT License") and "Copyright (c) 2026 Wenjie Luo (LUOaini1213)" in lic


def test_every_document_says_the_records_are_synthetic():
    for p in sorted((ROOT / "docs").glob("*.md")):
        assert "SYNTHETIC" in p.read_text(encoding="utf-8")[:700], p.name


BAD = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|(?i:\b[a-z]:[\\/]+users\b)|(?i:(?<![a-z0-9])(?:/mnt)?/[a-z]/users/)|"
                 r"(?<![A-Za-z0-9])/Users/[A-Za-z]|(?<![A-Za-z0-9])/home/[a-z]|"
                 r"\+65[ -]?\d{4}|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}|BEGIN [A-Z ]*PRIVATE KEY")


def test_the_scan_recognises_every_form_of_a_home_path():
    for s in (r"C:\Users\x", r"C:\\Users\\x", "C:/Users/x", r"c:\users\x", "/c/Users/x", "/mnt/c/Users/x", "/Users/x", "/home/x"):
        assert BAD.search(f"see {s}/file"), s
    assert not BAD.search("https://www.lta.gov.sg/content/home/owning/users.html")


def test_no_private_details_or_local_paths_in_tracked_files():
    for p in tracked():
        if p.suffix == ".png" or not p.exists():
            continue
        if p.suffix == ".xlsx":
            with zipfile.ZipFile(p) as z:
                text = "\n".join(z.read(n).decode("utf-8", errors="ignore") for n in z.namelist())
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
        if p.name == "test_repo.py":
            continue
        m = BAD.search(text)
        assert not m, f"{p.name}: {m.group(0) if m else ''}"


def test_repository_is_small():
    size = sum(p.stat().st_size for p in tracked() if p.exists())
    assert size < 30 * 1024 * 1024


def test_mutation_record_is_complete():
    m = json.loads((ROOT / "results/mutation.json").read_text(encoding="utf-8"))
    mutate = runpy.run_path(str(ROOT / "scripts/mutate.py"))
    assert m["n_mutants"] == len(mutate["MUTANTS"])
    assert m["tests_collected"] == mutate["count_tests"]()        # the README quotes this count
    assert m["first"]["total"] >= 40 and m["final"]["total"] == m["n_mutants"]
    explained = {e["id"] for e in m["equivalent"]}
    assert all(s["id"] in explained for s in m["final"]["survivors"])
    assert m["final"]["killed"] + len(m["final"]["survivors"]) == m["final"]["total"]
