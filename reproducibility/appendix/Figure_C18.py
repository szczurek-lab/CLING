"""Figure C.18. GBM: methylation axes in the CLING embedding."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.gbm("Figure C.18")
