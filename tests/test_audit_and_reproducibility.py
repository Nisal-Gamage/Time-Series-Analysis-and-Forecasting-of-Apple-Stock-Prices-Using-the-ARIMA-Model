"""
Unit tests for Task 8: Programmatic Numbers, Manuscript Files, and Master Audit.
Verifies that numbers.json, paper/main.tex, paper/references.bib, AUDIT.md, and README.md
exist, are well-formed, and satisfy 100% provenance and zero-discrepancy requirements.
"""

import json
from pathlib import Path
import re
import pytest


def test_numbers_json_exists_and_populated():
    json_path = Path("results/numbers.json")
    assert json_path.exists(), "results/numbers.json does not exist"
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    assert isinstance(data, dict), "numbers.json is not a valid JSON dictionary"
    assert len(data) >= 800, f"numbers.json has too few compiled numbers: {len(data)}"
    
    # Check essential sample keys
    assert data["daily_obs"] == 6527
    assert data["weekly_obs"] == 1354
    assert data["init_train_weeks"] == 520
    assert data["final_test_weeks"] == 156


def test_manuscript_files_exist_and_clean():
    paper_dir = Path("paper")
    assert paper_dir.exists(), "paper directory does not exist"
    
    main_tex = paper_dir / "main.tex"
    ref_bib = paper_dir / "references.bib"
    macros_tex = paper_dir / "numbers_macros.tex"
    
    assert main_tex.exists(), "paper/main.tex does not exist"
    assert ref_bib.exists(), "paper/references.bib does not exist"
    assert macros_tex.exists(), "paper/numbers_macros.tex does not exist"
    
    tex_text = main_tex.read_text(encoding="utf-8")
    assert len(tex_text) > 5000, "main.tex is too short"
    assert "\\begin{abstract}" in tex_text
    assert "\\begin{document}" in tex_text
    assert "\\bibliography{references}" in tex_text
    
    # Check zero unpopulated placeholders in main.tex
    forbidden = [r"\[XX\]", r"\[\?\?\]", r"\bTBD\b", r"\bFIXME\b"]
    for pat in forbidden:
        assert not re.search(pat, tex_text), f"Forbidden pattern {pat} found in main.tex"


def test_audit_report_clean():
    audit_md = Path("AUDIT.md")
    assert audit_md.exists(), "AUDIT.md does not exist"
    
    content = audit_md.read_text(encoding="utf-8")
    assert "Discrepancies Found:** 0" in content or "Total Discrepancies Found: 0" in content
    assert "ALL AUDIT CHECKS PASSED" in content


def test_readme_exists():
    readme_path = Path("README.md")
    assert readme_path.exists(), "README.md does not exist"
    
    content = readme_path.read_text(encoding="utf-8")
    assert "Volatility-Aware and Risk-Focused Forecasting of Apple Stock" in content
    assert "python run_all.py --task all" in content
