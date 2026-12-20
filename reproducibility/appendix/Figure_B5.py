"""Figure B.5. Simulations: fit time and memory against sample size."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.simulation_figure("Figure B.5")
