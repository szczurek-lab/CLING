"""Figure B.3. Simulations: feature recovery and fit time."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.simulation_figure("Figure B.3")
