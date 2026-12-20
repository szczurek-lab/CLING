"""Reproduce the CPU experiment, one independent (condition, seed) block per invocation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import HERE, VIEWS, digest, generate, load_np, role, save, schedule, sha

FIELDS = (
    "block,condition,family,sweep,setting,value,seed,N,true_K,role,position,method,status,"
    "K_raw,K_retained,fallback,sweeps_or_epochs,reason,converged,fit_seconds,peak_MiB,"
    "rss_samples,max_sampling_gap_s,node,cores,machine,pool_max,calibration_pre_s,"
    "calibration_post_s,fit_sha256,K_true,K_eff,matched_pairs,supported_factor_views,"
    "factor_recovery,var_expl_total,loading_jaccard,loading_precision,loading_recall,"
    "loading_f1,series"
).split(",")


def configure():
    # Set limits before importing numerical libraries in the parent and its workers.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "LOKY_MAX_CPU_COUNT", "RAYON_NUM_THREADS"):
        os.environ[key] = "4"
    os.environ.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", CUDA_VISIBLE_DEVICES="",
                      JAX_PLATFORMS="cpu", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")


def placement(unbound):
    # Use only the CPUs already assigned by the scheduler. Ignore other SMT siblings.
    if unbound:
        return [], platform.machine()
    if not sys.platform.startswith("linux"):
        raise RuntimeError("The timed protocol requires Linux. Use --unbound for local checks.")
    slots = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path("/sys/devices/system/cpu") / f"cpu{cpu}" / "topology"
        socket, core = (int((topology / name).read_text())
                        for name in ("physical_package_id", "core_id"))
        slots.setdefault(socket, {}).setdefault(core, cpu)
    chosen = sorted(max(slots.values(), key=len).values())[:4]
    if len(chosen) != 4:
        raise RuntimeError("Allocate four physical cores on one socket")
    os.sched_setaffinity(0, chosen)
    if sorted(os.sched_getaffinity(0)) != chosen:
        raise RuntimeError("Cannot pin the allocated cores")
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text()
                  .splitlines() if line.startswith("model name")), platform.processor())
    return chosen, model


def probe():
    """Median seconds for five matrix products after warm-up, outside the fit timer."""
    import numpy as np
    x = np.random.default_rng(20261217).normal(size=(1200, 1200))
    a = x @ x
    times = []
    for _ in range(5):
        start = time.perf_counter()
        np.matmul(x, x, out=a)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def rss(pid):
    """Sample resident pages of the worker and its children, including R."""
    seen, todo, total = set(), [pid], 0
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        try:
            proc = Path("/proc") / str(n)
            total += int((proc / "statm").read_text().split()[1])
            seen.add(n)
            children = proc / "task" / str(n) / "children"
            todo.extend(map(int, children.read_text().split()))
        except (FileNotFoundError, ProcessLookupError, IndexError):
            pass
    return total * os.sysconf("SC_PAGE_SIZE") / 2**20, len(seen)


def monitor(proc, reader, method, measure):
    # The worker writes '1' after loading inputs and '0' immediately after selection.
    signal, samples, peak, children = b"", 0, 0, False
    last, max_gap = None, 0.
    while proc.poll() is None:
        if signal == b"10":
            time.sleep(.01)
            continue
        if select.select([reader], [], [], .01)[0]:
            data = reader.read(24)
            if not data:
                break
            signal += data
        if measure and signal == b"1":
            size, count = rss(proc.pid)
            if size > 0:
                samples += 1
                children |= count > 1
                peak = max(peak, size)
                now = time.monotonic()
                if last is not None:
                    max_gap = max(max_gap, now - last)
                last = now
    proc.wait()
    signal += reader.read()
    if proc.returncode or signal != b"10":
        raise RuntimeError(f"Failed or incomplete {method} worker. Inspect worker.log")
    if measure and (not samples or (method == "mojitoo" and not children)):
        raise RuntimeError(f"Incomplete RSS sample for {method}")
    return dict(peak_MiB=peak or None, rss_samples=samples, max_sampling_gap_s=max_gap)


def interpreter(method):
    envvar = {"multigrate": "MULTIGRATE_PYTHON", "muvi": "MUVI_PYTHON"}.get(method)
    py = os.environ.get(envvar, sys.executable) if envvar else sys.executable
    found = shutil.which(py)
    if not found:
        raise ValueError(f"Missing interpreter for {method}")
    # Preserve the virtual environment path, even if python is a symlink.
    return Path(found).absolute()


def one(block, method, directory, data, tmp, cores):
    folder = directory / method
    folder.mkdir()
    py = interpreter(method)
    env = dict(os.environ, PATH=str(py.parent) + os.pathsep + os.environ["PATH"],
               TMPDIR=str(tmp), MPLCONFIGDIR=str(tmp / ("mpl-" + method)),
               NUMBA_CACHE_DIR=str(tmp / ("numba-" + method)))
    if method == "mojitoo":
        env["MOJITOO_UPSTREAM"] = str(Path(env["MOJITOO_UPSTREAM"]).resolve())
        rscript = shutil.which(env.get("CLING_RSCRIPT") or "Rscript")
        if not rscript:
            raise RuntimeError("Set CLING_RSCRIPT or put Rscript on PATH")
        env["CLING_RSCRIPT"] = str(Path(rscript).absolute())
    with (folder / "worker.log").open("xb") as log:
        rd, wr = os.pipe()
        with os.fdopen(rd, "rb", buffering=0) as reader:
            args = [py, "-I", "-B", "-u", HERE / "worker.py", block, method, data, cores, str(wr)]
            try:
                worker = subprocess.Popen(args, cwd=folder, env=env, pass_fds=(wr,),
                                          stdout=log, stderr=subprocess.STDOUT)
            finally:
                os.close(wr)
            with worker:
                measurements = monitor(worker, reader, method, bool(cores))
    save(folder / "resources.json", measurements)
    info = json.loads((folder / "worker.json").read_text())
    print(block, method, info["status"], f"{info['fit_s']:.3f} s", flush=True)


def score_all(case, data, directory, methods):
    """Access planted signals after all workers have finished and their timers stopped."""
    import scoring
    block = case["block"]
    views = load_np(data / (block + ".npz"))
    truth = load_np(data / (block + ".truth.npz"))
    metadata = json.loads((data / (block + ".json")).read_text())
    if ({k: digest(v) for k, v in dict(views, Z=truth["Z"]).items()} != metadata["hashes"]
            or {k: digest(v) for k, v in truth.items()} != metadata["truth"]):
        raise ValueError(f"Scoring inputs changed after generation for {block}")
    for method in methods:
        folder = directory / method
        worker = json.loads((folder / "worker.json").read_text())
        if worker["status"] == "no_embedding":
            continue
        path = folder / "fit.npz"
        if worker["fit_sha256"] != sha(path):
            raise ValueError(f"Fit digest mismatch in {folder}")
        fit = load_np(path)
        weights = {v: fit["W_" + v] for v in VIEWS} if "r2" in fit else None
        scores = scoring.score(views, truth, method, fit["Z"], weights, fit["keep"])
        if scores["K_eff"] != worker["K_retained"]:
            raise ValueError(f"Rank mismatch in {folder}")
        save(folder / "scores.json", dict(scores, fit_sha256=worker["fit_sha256"]))


def run(case, root, methods, unbound, exact):
    configure()
    cpus, machine = placement(unbound)
    cores = ",".join(map(str, cpus))
    block = case["block"]
    if methods:
        if len(set(methods)) != len(methods) or not set(methods) <= set(case["order"]):
            raise ValueError(f"Choose unique methods from {case['order']}")
        methods = [m for m in case["order"] if m in methods]
    else:
        methods = case["order"]
    if "mojitoo" in methods and not os.getenv("MOJITOO_UPSTREAM"):
        raise RuntimeError("Set MOJITOO_UPSTREAM to the pinned R source checkout")
    for method in methods:
        interpreter(method)
    import numpy as np
    views, truth, hashes = generate(case)
    matched = hashes == case["hashes"]
    if not matched:
        if exact:
            raise ValueError(f"{block} differs from the original full-precision input hashes")
        print(f"{block} matches at rounded precision only. Fitting the unrounded arrays.", flush=True)
    data = root / "data"
    directory = root / "runs" / block
    directory.mkdir(parents=True)
    data.mkdir(parents=True, exist_ok=True)
    for name, arrays in [(block, views), (block + ".truth", truth)]:
        with (data / (name + ".npz")).open("xb") as stream:
            np.savez(stream, **arrays)
    save(data / (block + ".json"), dict(hashes=hashes, exact=matched,
                                        truth={k: digest(v) for k, v in truth.items()}))
    del arrays, views, truth
    anonymous = hashlib.sha256(platform.node().encode()).hexdigest()[:16]
    info = dict(block=block, methods=methods, node=anonymous, cores=cores, machine=machine,
                exact=matched, hashes=hashes, calibration_pre_s=probe())
    save(directory / "start.json", info)
    with tempfile.TemporaryDirectory() as tmp:
        for method in methods:
            one(block, method, directory, data, Path(tmp), cores)
    info["calibration_post_s"] = probe()
    score_all(case, data, directory, methods)
    save(directory / "end.json", info)


def rows(case, directory, info, alias):
    block = case["block"]
    if (info["block"] != block or not set(info["methods"]) <= set(case["order"])
            or info["exact"] != (info["hashes"] == case["hashes"])):
        raise ValueError(f"Invalid record for {block}")
    for method in info["methods"]:
        folder = directory / method
        w = json.loads((folder / "worker.json").read_text())
        res = json.loads((folder / "resources.json").read_text())
        if (w["method"] != method or w["block"] != block or w["seed"] != case["seed"]
                or w["hashes"] != info["hashes"] or ",".join(map(str, w["cpus"])) != info["cores"]):
            raise ValueError(f"Worker provenance mismatch in {folder}")
        fit = w.get("fit", {})
        scores = {}
        if w["status"] == "returned":
            scores = json.loads((folder / "scores.json").read_text())
            if not (sha(folder / "fit.npz") == w["fit_sha256"] == scores["fit_sha256"]):
                raise ValueError(f"Fit digest mismatch in {folder}")
        elif method != "mojitoo" or w["status"] != "no_embedding" or not w.get("error"):
            raise ValueError(f"Unexpected missing embedding in {folder}")
        record = dict(case, **w, **res)
        record.update(scores)
        record.update(role=role(case["family"], method), position=case["order"].index(method),
                      sweeps_or_epochs=fit.get("n_iterations"), converged=fit.get("converged"),
                      reason=fit.get("stop_reason", fit.get("reason", w["status"])),
                      fit_seconds=w["fit_s"], node=alias, cores=info["cores"], machine=info["machine"],
                      calibration_pre_s=info["calibration_pre_s"],
                      calibration_post_s=info["calibration_post_s"], series="refit")
        yield {key: record.get(key) for key in FIELDS}


def collect(cases, root, partial):
    records, machines, used, aliases = [], set(), set(), {}
    for block, case in cases.items():
        directory = root / "runs" / block
        if partial and not directory.exists():
            continue
        info = json.loads((directory / "end.json").read_text())
        key = case["condition"], info["node"]
        if not partial and (not info["cores"] or key in used or info["methods"] != case["order"]):
            raise ValueError(f"Incomplete or unbalanced block {block}")
        machines.add(info["machine"])
        used.add(key)
        alias = aliases.setdefault(info["node"], f"node{len(aliases)+1:02d}")
        records.extend(rows(case, directory, info, alias))
    if not records or (not partial and (len(machines) != 1 or len(records) != 7850)):
        raise ValueError("Check machine models and block coverage")
    path = root / ("partial-attempts.csv" if partial else "attempts.csv")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} attempts to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Check all settings and orders without fitting")
    action.add_argument("--block", help="Run one scheduled block, e.g. B13-00")
    action.add_argument("--collect", action="store_true", help="Collect completed blocks into attempts.csv")
    parser.add_argument("--output", type=Path, help="Run directory, separate from the bundled results")
    parser.add_argument("--methods", nargs="+", help="Optional subset for a single-block check")
    parser.add_argument("--unbound", action="store_true", help="Local checks only, skip affinity and RSS")
    parser.add_argument("--require-exact", action="store_true", help="Require original byte-level input hashes")
    parser.add_argument("--partial", action="store_true", help="Collect exploratory runs separately")
    args = parser.parse_args()
    cases = schedule()
    if args.partial and not args.collect:
        parser.error("--partial requires --collect")
    if (args.methods or args.unbound or args.require_exact) and not args.block:
        parser.error("--methods, --unbound and --require-exact apply to --block")
    if args.check:
        print(f"{len(cases)} inputs and {sum(len(c['order']) for c in cases.values())} scheduled attempts")
        return
    if not args.output:
        parser.error("--output is required for fitting and collection")
    root = args.output.resolve()
    if root in (HERE, HERE.parent):
        parser.error("Choose a separate output directory")
    if args.collect:
        collect(cases, root, args.partial)
    else:
        if args.block not in cases:
            parser.error("Choose B01-00 through B40-24")
        run(cases[args.block], root, args.methods, args.unbound, args.require_exact)


if __name__ == "__main__":
    main()
