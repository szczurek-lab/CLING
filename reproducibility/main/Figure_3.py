"""Figure 3. GBM: factor-covariate associations of a representative CLING fit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.gbm("Figure 3")
