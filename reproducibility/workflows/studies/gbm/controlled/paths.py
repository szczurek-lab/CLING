"""GBM inputs, model specifications and position-balanced seed blocks."""

import hashlib
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
WF = HERE.parents[2]
BENCH = WF / "benchmarks"
REPO = WF.parents[1]
PANEL = ("cling", "mofa", "muvi", "pca", "sofa")
VIEWS = ("expression", "methylation")
N = 278
FEATURES = 5000
THREADS = 4
# Initial K and the shape and rate of every global increment.
SETTINGS = dict(
    gbm=(30, 3.0, 2.5),
    K50=(50, 3.0, 2.5),
    K75=(75, 3.0, 2.5),
    e103=(30, 20.0, 19.5),
    e105=(30, 10.0, 9.5),
    e111=(30, 5.0, 4.5),
    e147=(30, 1.47, 1.0),
    e210=(30, 2.1, 1.0),
    e310=(30, 3.1, 1.0),
)
CASE = os.environ.get("GBM_CASE", "gbm")
if CASE not in SETTINGS:
    raise ValueError(f"Unknown GBM configuration {CASE}")
METHODS = PANEL if CASE == "gbm" else ("cling",)
SEEDS = range(25 if CASE == "gbm" else 10)


def config(case):
    if case not in SETTINGS:
        raise ValueError(f"Unknown GBM configuration {case}")
    if case == "gbm":
        suffix = ""
    elif case.startswith("K"):
        suffix = "_kmax" + case[1:]
    else:
        suffix = "_shrinkage_" + case
    return BENCH / "real_gbm/configs" / ("methods" + suffix + ".yaml")


CONFIG = config(CASE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def absolute(value):
    path = Path(value)
    require(path.is_absolute(), "Use absolute paths for workflow inputs and outputs")
    return path


def experiment():
    if os.environ.get("GBM_RUN"):
        return absolute(os.environ["GBM_RUN"])
    return absolute(os.environ["CLING_WORK"]) / "gbm_controlled"


def run_dir():
    return experiment() / CASE


def data_dir():
    return absolute(os.environ.get("GBM_DATA", BENCH / "real_gbm/data/processed"))


def raw_dir():
    return absolute(os.environ.get("GBM_RAW", BENCH / "real_gbm/data/raw"))


def cpu_model():
    expected = os.environ.get("GBM_CPU", "6248R").strip()
    require(expected, "Specify a CPU model")
    return expected


def python_for(method):
    env = {"muvi": "cling-muvi", "sofa": "cling-sofa"}.get(method, "cling")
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
    """Five full cycles of random cyclic orders for the primary comparison."""
    require(seed in SEEDS, "Unknown seed for this GBM configuration")
    rng = random.Random(17122026 + sum(map(ord, CASE)))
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


def verify_inputs(digests):
    """Check the four study tables. The JSON manifest includes a fresh timestamp."""
    expected = {
        "labels.tsv": "cb7c58761b60a30d906a79c218f6a2999cb2c64e77616c3677c7d04696fd8b92",
        "view_expression.tsv": "ebd33a96f849f8936e0c00a4ed72e8f9a3a8a39fb3754e7d3a84a324046d8f66",
        "view_methylation.tsv": "5e0c632342a274ae4bbad649e7dd5c57934f3b8a62672b4ee804b3c853b1ee26",
        "covariates.tsv": "6ef7de6cf57295e2d239a0b7f5944a4f8d85892e6cc63ef1dd2c6c8025c31577",
    }
    for key, digest in expected.items():
        require(digests[key] == digest, f"Processed input differs from published cohort: {key}")


def fingerprints():
    """Compare the actual matrices, covariates and code across all blocks."""
    files = [f"view_{v}.tsv" for v in VIEWS] + ["covariates.tsv", "labels.tsv", "manifest.json"]
    result = {name: sha(data_dir() / name) for name in files}
    verify_inputs(result)
    code = [
        *HERE.glob("*.py"),
        HERE / "fit.sbatch",
        *(REPO / "src/cling").rglob("*.py"),
        *(BENCH / "common").rglob("*.py"),
        CONFIG,
        BENCH / "real_gbm/01_prepare_gbm.py",
        BENCH / "real_gbm/02_labels_gbm.py",
    ]
    result.update({str(f.relative_to(REPO)): sha(f) for f in code})
    return result
