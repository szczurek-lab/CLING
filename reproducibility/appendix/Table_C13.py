"""Table C.13. GBM: reproducibility of CLING programs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_c13()
