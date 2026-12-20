"""Figure C.12. PBMC: Hallmark enrichment of the RNA loadings of factors 1 and 12."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.figure_c12()
