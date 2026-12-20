"""Table C.9. PBMC: native embedding benchmarks and controlled resource measurements."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_c9()
