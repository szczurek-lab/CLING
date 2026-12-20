"""Table D.16. PBMC: cell-type recall and balanced accuracy across retention thresholds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_d16()
