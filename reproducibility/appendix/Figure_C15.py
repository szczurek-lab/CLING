"""Figure C.15. GBM: factors ranked by variance explained."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.gbm("Figure C.15")
