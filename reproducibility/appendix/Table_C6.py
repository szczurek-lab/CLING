"""Table C.6. Evo-Devo: per-species correlation with developmental time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_c6()
