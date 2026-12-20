"""Check the exports from a fresh run of the bundled targets (make check)."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_exported_cells():
    snapshots = json.loads((ROOT / "paper_values.json").read_text())
    tables = {name: rows for name, rows in snapshots.items() if isinstance(rows, list)}
    assert len(tables) == 19
    # The fourth C.7 column contains prose rather than calculated statistics.
    tables["Table C.7"] = [row[:3] for row in tables["Table C.7"]]
    for name, rows in tables.items():
        path = ROOT / "output" / (name.replace(" ", "_").replace(".", "") + ".csv")
        with path.open(newline="") as stream:
            header, *actual = csv.reader(stream)
        # C.10 has two blocks of different widths in a single CSV.
        padded = [row + [""] * (len(header) - len(row)) for row in rows]
        assert actual == padded, name


def test_generated_figures():
    panels = "1 2 3 4 6 A2 B3 B4 B5 B6 C7 C8 C9 C10 C11 C12 C13 C15 C16 C19 D20".split()
    for panel in panels:
        path = ROOT / "output" / f"Figure_{panel}.pdf"
        assert path.stat().st_size > 0
