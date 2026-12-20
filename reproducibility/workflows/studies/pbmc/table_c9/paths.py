"""Filesystem, CPU affinity and environment for the controlled PBMC runs."""

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WF = HERE.parents[2]
BENCH = WF / "benchmarks"
DATA = Path(os.environ.get("CLING_PBMC_DATA", BENCH / "real_pbmc_multiome/data/processed"))
ROOT = Path(os.environ["CLING_WORK"]) / "pbmc_native"
E = Path(os.environ["CLING_CONDA_ENVS"])
UP = Path(os.environ["MOJITOO_UPSTREAM"])
CPU = os.environ.get("CLING_PBMC_CPU", "6248R")
if not CPU.strip() or not all(p.is_absolute() for p in (DATA, ROOT, E, UP)):
    raise ValueError("Check CPU model and use absolute paths for all cluster settings")
if not __debug__:
    raise RuntimeError("Run these workflows with validation enabled (without -O)")


def py(method):
    env_name = (
        "cling-multigrate"
        if method.startswith("multigrate-")
        else "cling-muvi"
        if method == "muvi"
        else "cling"
    )
    return str(E / env_name / "bin/python")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, allow_nan=False, default=lambda x: x.item())


def group(cpu):
    folder = Path("/sys/devices/system/cpu") / f"cpu{cpu}" / "topology"
    return tuple(int((folder / entry).read_text()) for entry in ("physical_package_id", "core_id"))


def place():
    """Choose one hardware thread from each of four physical cores on one socket."""
    cpus = sorted(os.sched_getaffinity(0))
    sockets = {}
    for c in cpus:
        socket, core = group(c)
        sockets.setdefault(socket, {}).setdefault(core, c)
    chosen = sorted(max(sockets.values(), key=len).values())[:4]
    cpu = next(
        a.partition(":")[2].strip()
        for a in Path("/proc/cpuinfo").read_text().splitlines()
        if a.startswith("model name")
    )
    if CPU not in cpu:
        raise RuntimeError(f"Expected {CPU} but found {cpu}")
    rec = dict(
        name=platform.node(),
        cpu=cpu,
        allowed=cpus,
        physical={c: group(c) for c in cpus},
        chosen=chosen,
        job=os.environ["SLURM_JOB_ID"],
        array=os.getenv("SLURM_ARRAY_JOB_ID"),
        start=time.time(),
    )
    if len(chosen) == 4:
        os.sched_setaffinity(0, chosen)
        assert len({group(c)[0] for c in chosen}) == 1 and len({group(c) for c in chosen}) == 4
    return rec


def setup():
    sys.path[:0] = [str(HERE.parent), str(WF.parents[1] / "src"), str(BENCH), str(WF / "analysis")]


def fingerprints():
    """Compare locally prepared files and code across blocks, before starting timers."""
    paths = [DATA / name for name in ("view_atac.npz", "view_rna.npz", "feature_qc_selected.tsv.gz")]
    digests = {p.name: sha(p) for p in paths}
    repo = WF.parents[1]
    code = [
        *HERE.glob("*.py"),
        *(HERE.parent / "solver").glob("*.py"),
        *(repo / "src/cling").rglob("*.py"),
        *(BENCH / "common").rglob("*.py"),
        *(BENCH / "real_pbmc_multiome").glob("*.py"),
        BENCH / "real_pbmc_multiome/configs/methods.yaml",
        *(
            WF / "analysis" / name
            for name in ("official_mojitoo.R", "multigrate_full.py", "run_mojitoo.py", "single_cell.py")
        ),
    ]
    for path in code:
        digests[str(path.relative_to(repo))] = sha(path)
    return digests


def env(method):
    values = os.environ.copy()
    for key in (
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
        values[key] = "4"
    values.update(
        MKL_DYNAMIC="FALSE",
        OMP_DYNAMIC="FALSE",
        CUDA_VISIBLE_DEVICES="",
        JAX_PLATFORMS="cpu",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PATH=str(Path(py(method)).parent) + os.pathsep + values["PATH"],
    )
    values.pop("PYTHONPATH", None)
    return values
