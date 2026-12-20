"""Figure C.11. scNMT-seq: UMAP of each embedding."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.figure_c11()
