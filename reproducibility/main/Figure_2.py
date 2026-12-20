"""Figure 2. Simulation stress tests and scalability."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.simulation_figure("Figure 2")
