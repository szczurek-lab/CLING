"""Table C.4. Evo-Devo: samples and developmental time per species."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_c4()
