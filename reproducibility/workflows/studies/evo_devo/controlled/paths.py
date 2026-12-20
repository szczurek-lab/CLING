"""Evo-Devo settings and balanced execution order for the 25 paired seed blocks."""

import hashlib
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
WF = HERE.parents[2]
BENCH = WF / "benchmarks"
REPO = WF.parents[1]
CONFIG = BENCH / "real_evo_devo/configs/methods.yaml"
# The archived run randomized all eight configurations before applying
# the mean-K matching rule. Keep this order so each measured slot replays.
METHODS = (
    "cling", "mofa", "muvi", "pca", "mojitoo-official",
    "multigrate-16", "multigrate-26", "multigrate-25",
)
REPORTED = tuple(m for m in METHODS if m != "multigrate-26")
VIEWS = ("brain", "cerebellum", "heart", "liver", "testis")
N = 83
FEATURES = 500
SEEDS = range(25)
THREADS = 4
UPSTREAM = "1ee6af174fc8ba31641f82baaec589ec6ebb4576"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def absolute(value):
    path = Path(value)
    require(path.is_absolute(), "Use absolute paths for workflow inputs and outputs")
    return path


def run_dir():
    if os.environ.get("EVO_RUN"):
        return absolute(os.environ["EVO_RUN"])
    return absolute(os.environ["CLING_WORK"]) / "evo_native"


def data_dir():
    return absolute(os.environ.get("EVO_DATA", BENCH / "real_evo_devo/data/processed"))


def cpu_model():
    expected = os.environ.get("EVO_CPU", "6248R").strip()
    require(expected, "Specify a CPU model")
    return expected


def python_for(method):
    env = (
        "cling-multigrate"
        if method.startswith("multigrate-")
        else "cling-muvi"
        if method == "muvi"
        else "cling"
    )
    return absolute(os.environ["CLING_CONDA_ENVS"]) / env / "bin/python"


def environment(method):
    result = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
        "RAYON_NUM_THREADS",
    ):
        result[name] = str(THREADS)
    result.update(
        MKL_DYNAMIC="FALSE",
        OMP_DYNAMIC="FALSE",
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PATH=str(python_for(method).parent) + os.pathsep + result["PATH"],
    )
    result.pop("PYTHONPATH", None)
    return result


def order(seed):
    """Three full cycles of random cyclic orders plus one rotation."""
    require(seed in SEEDS, "Seed must be in 0..24")
    rng = random.Random(17122026 + sum(map(ord, "evo")))
    rows = []
    while len(rows) <= seed:
        labels = list(METHODS)
        rng.shuffle(labels)
        turns = list(range(len(labels)))
        rng.shuffle(turns)
        rows.extend(labels[k:] + labels[:k] for k in turns)
    return rows[seed]


def group(cpu):
    folder = Path("/sys/devices/system/cpu") / f"cpu{cpu}" / "topology"
    return tuple(int((folder / key).read_text()) for key in ("physical_package_id", "core_id"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, default=lambda x: x.item())


def fingerprints():
    """Compare the actual matrices, covariates and code across all blocks."""
    files = [f"view_{v}.tsv" for v in VIEWS] + ["covariates.tsv"]
    result = {name: sha(data_dir() / name) for name in files}
    code = [
        *HERE.glob("*.py"),
        HERE / "fit.sbatch",
        *(REPO / "src/cling").rglob("*.py"),
        *(BENCH / "common").rglob("*.py"),
        CONFIG,
        BENCH / "real_evo_devo/01_prepare_evodevo.py",
        WF / "analysis/official_mojitoo.R",
        WF / "analysis/multigrate_full.py",
    ]
    result.update({str(f.relative_to(REPO)): sha(f) for f in code})
    return result
