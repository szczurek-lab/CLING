"""Table C.8. scNMT-seq: fit diagnostics and individual scIB scores."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_c8()
