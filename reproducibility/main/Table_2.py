"""Table 2. scNMT-seq: factor association, integration and prediction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_2()
