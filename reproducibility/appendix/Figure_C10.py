"""Figure C.10. Evo-Devo: variance explained per organ."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.evo_devo_figure("Figure C.10", "factor_organ_variance.pdf")
