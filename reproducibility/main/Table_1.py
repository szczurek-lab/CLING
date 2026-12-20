"""Table 1. Evo-Devo: prediction of developmental stage and species."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.table_1()
