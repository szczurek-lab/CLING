"""Figure C.9. Evo-Devo: factor-covariate association."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.evo_devo_figure("Figure C.9", "factor_covariate_association.pdf")
