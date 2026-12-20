"""Regression tests for the manuscript checks. Run with the reproducibility extra."""
from pathlib import Path
import sys
import tempfile

import pandas as pd
import pytest
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper
from figure_check import check_figure
from text import gbm_sensitivity


@pytest.mark.parametrize("row", [
    ["incorrect label", "0.91***"],
    ["row"],
    ["row", "0.91***", 0.1],
    ["row", "0.91"],
    ["row", "0.92***"],
    ["row", "0.91*** 0.0"],
])
def test_bad_row_stops_the_script(monkeypatch, row):
    monkeypatch.setitem(paper.PRINTED, "Test", [["row", "0.91***"]])
    with pytest.raises(ValueError, match="Test does not match"):
        paper.table("Test", ["name", "score"], [row])


def write_panel(path, title="factor 2", height=20, metadata="test"):
    c = canvas.Canvas(str(path), pagesize=(160, 100))
    c.setTitle(metadata)
    c.drawString(10, 78, title)
    c.rect(10, 10, 30, height, fill=1)
    c.showPage()
    c.save()


def test_pdf_checks_text_and_plot_but_allows_metadata(tmp_path):
    actual, reference = tmp_path / "plot.pdf", tmp_path / "paper.pdf"
    write_panel(reference)
    write_panel(actual, metadata="regenerated")
    assert check_figure(actual, reference) == "identical rendering"
    write_panel(actual, title="factor 3")
    with pytest.raises(ValueError, match="text differs"):
        check_figure(actual, reference)
    write_panel(actual, height=25)
    with pytest.raises(ValueError, match="artwork differs"):
        check_figure(actual, reference)
    with pytest.raises(FileNotFoundError):
        check_figure(actual, tmp_path / "missing.pdf")


def test_local_png_change(tmp_path):
    image = Image.new("RGB", (900, 600), "white")
    image.save(tmp_path / "source.png")
    ImageDraw.Draw(image).rectangle((30, 30, 39, 39), fill="red")
    image.save(tmp_path / "changed.png")
    with pytest.raises(ValueError, match="artwork differs"):
        check_figure(tmp_path / "changed.png", tmp_path / "source.png")


def test_aggregate_schema_and_reference_fit():
    data = pd.read_csv(paper.ASSOCIATIONS, sep="\t", index_col=0)
    assert data.index.tolist() == [f"factor_{i}" for i in range(1, 28)]
    assert data.columns.tolist() == ["TSS", "transcriptional_subtype", "methylation_status",
                                    "gcimp", "mgmt", "idh1", "SEX", "AGE", "OS_MONTHS",
                                    "KARNOFSKY_PERFORMANCE_SCORE"]
    assert ((data >= 0) & (data <= 1)).all().all()
    assert data.loc[["factor_2", "factor_15"], "AGE"].round(2).tolist() == [0.11, 0.10]


def test_missing_sensitivity_settings_do_not_pass(tmp_path, monkeypatch):
    partial = pd.read_csv(paper.GBM_SUMMARY / "sensitivity_by_seed.csv").iloc[:-1]
    partial.to_csv(tmp_path / "sensitivity_by_seed.csv", index=False)
    monkeypatch.setattr(gbm_sensitivity, "GBM_SUMMARY", tmp_path)
    with pytest.raises(ValueError, match="inconsistent settings"):
        gbm_sensitivity.check()


def test_bundle_ignores_local_fits(monkeypatch):
    calls = []
    monkeypatch.setattr(paper, "gbm_figure", lambda *args: calls.append(args[2]))
    with tempfile.TemporaryDirectory(dir=paper.ROOT) as tmp:
        monkeypatch.setattr(paper, "GBM", Path(tmp))
        local = Path(tmp) / "results" / "cling"
        local.mkdir(parents=True)
        (local / "seed6_assoc.tsv").touch()
        (local / "seed6.npz").touch()
        monkeypatch.setenv("CLING_CHECK_BUNDLE", "1")
        paper.gbm("Figure 3")
        paper.gbm("Figure 4")
        assert all(paper.ASSOCIATIONS in args for args in calls)
        assert paper.CONTRAST in calls[-1]
        monkeypatch.delenv("CLING_CHECK_BUNDLE")
        paper.gbm("Figure 4")
        assert local / "seed6_assoc.tsv" in calls[-1]
        assert paper.CONTRAST not in calls[-1]
