"""Figure D.20. Number of CLING factors retained across the simulation settings and thresholds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.simulation_figure("Figure D.20")
