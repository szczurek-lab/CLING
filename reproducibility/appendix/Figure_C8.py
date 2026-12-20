"""Figure C.8. Evo-Devo: developmental trajectories by method."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.evo_devo_figure("Figure C.8", "developmental_clock_by_method.pdf")
