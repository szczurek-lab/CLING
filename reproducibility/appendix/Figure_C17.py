"""Figure C.17. GBM: factor scores across covariate classes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.gbm("Figure C.17")
