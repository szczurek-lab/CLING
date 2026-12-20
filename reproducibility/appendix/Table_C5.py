"""Table C.5. Evo-Devo: fit diagnostics, time and memory."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_c5()
