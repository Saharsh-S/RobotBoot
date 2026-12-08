"""Spec 10: dashboard artifact loaders (present / missing / unreadable) and a headless render of every page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.artifacts import REGISTRY, Missing, Present, load, markdown_section, section_keys

ROOT = Path(__file__).resolve().parents[1]


def test_registry_paths_are_under_allowed_roots():
    allowed = ("results/", "reports/", "experiments/", "configs/", "docs/", "PROJECT_STATUS.md", "README.md")
    for a in REGISTRY.values():
        assert a.path.startswith(allowed), a.path
        assert a.kind in ("json", "jsonl", "csv", "md", "yaml", "png")


def test_missing_artifact_reports_spec_not_data(tmp_path):
    r = load("de_summary", root=tmp_path)
    assert isinstance(r, Missing) and not r.ok
    assert "Not yet run — produced by Spec 07" in r.message()


def test_present_and_unreadable_and_empty(tmp_path):
    p = tmp_path / REGISTRY["selection"].path
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"best_step": 2000}))
    r = load("selection", root=tmp_path)
    assert isinstance(r, Present) and r.data["best_step"] == 2000
    p.write_text("{not json")
    bad = load("selection", root=tmp_path)
    assert isinstance(bad, Missing) and "unreadable" in bad.reason
    c = tmp_path / REGISTRY["de_results"].path
    c.parent.mkdir(parents=True)
    c.write_text("a,b\n")  # header only
    assert isinstance(load("de_results", root=tmp_path), Missing)
    c.write_text("a,b\n1,2\n")
    assert load("de_results", root=tmp_path).data == [{"a": "1", "b": "2"}]


def test_real_core_artifacts_load():
    for k in ("validation", "compat_libero_panda", "baseline_metrics", "finetuned_metrics", "dataset_inspection"):
        assert isinstance(load(k), Present), k
    assert section_keys("demo_efficiency")


def test_markdown_section():
    md = "# T\n## 1. Spec progress\nrow\n## 2. Other\nx\n"
    assert markdown_section(md, "1. Spec progress") == "row"
    assert markdown_section(md, "nope") is None


@pytest.mark.parametrize("page", ["Overview", "Robot & compatibility", "Dataset", "Validation", "Model adaptation",
                                  "Evaluation", "Demo efficiency", "Extensions", "Export"])
def test_every_page_renders_without_exception(page):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
