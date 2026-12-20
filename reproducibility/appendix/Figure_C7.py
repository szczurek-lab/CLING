"""Figure C.7. Evo-Devo: concentration of stage and species on single factors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paper  # noqa: E402

paper.evo_devo_figure("Figure C.7", "age_species_concentration.pdf")
