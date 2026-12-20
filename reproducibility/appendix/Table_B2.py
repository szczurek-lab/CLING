"""Table B.2. Significance tests for Figure 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.significance("Table B.2")
