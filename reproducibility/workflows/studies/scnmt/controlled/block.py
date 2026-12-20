"""One randomized block of seven fresh workers on the same cores."""

import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from studies.scnmt.controlled import paths
from studies.scnmt.controlled.paths import THREADS, require


def choose(topology):
    """Choose one hardware thread per physical core, all on the same socket."""
    sockets = {}
    for cpu in sorted(topology):
        socket, core = topology[cpu]
        sockets.setdefault(socket, {}).setdefault(core, cpu)
    best = max(sockets.values(), key=len)
    require(len(best) >= THREADS, "Need four physical cores on one socket")
    return sorted(best.values())[:THREADS]


def placement():
    cpus = sorted(os.sched_getaffinity(0))
    physical = {c: paths.group(c) for c in cpus}
    chosen = choose(physical)
    model = next(
        a.partition(":")[2].strip()
        for a in Path("/proc/cpuinfo").read_text().splitlines()
        if a.startswith("model name")
    )
    require(paths.cpu_model() in model, f"Unexpected CPU model {model}")
    os.sched_setaffinity(0, chosen)
    require(sorted(os.sched_getaffinity(0)) == chosen, "Could not pin the requested cores")
    job = os.getenv("SLURM_JOB_ID", os.environ.get("SCNMT_BLOCK_ID"))
    require(job, "Set SCNMT_BLOCK_ID to a unique block identifier outside Slurm")
    return dict(
        name=platform.node(),
        cpu=model,
        allowed=cpus,
        physical=physical,
        chosen=chosen,
        job=job,
        start=time.time(),
    )


def tree(pid):
    """Sum current resident pages, including the R subprocess of MOJITOO."""
    seen, todo = set(), [pid]
    total = 0
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        try:
            proc = Path("/proc") / str(n)
            total += int((proc / "statm").read_text().split()[1])
            todo.extend(int(c) for c in (proc / "task" / str(n) / "children").read_text().split())
        except (FileNotFoundError, ProcessLookupError, IndexError):
            pass  # the process exited between reads
    return total * os.sysconf("SC_PAGE_SIZE") / 2**20, len(seen)


def warmup():
    """Diagnostic only. Fitting times are measured directly."""
    import numpy as np

    a = np.random.default_rng(20261217).normal(size=(1200, 1200))
    c = a @ a
    seconds = []
    for _ in range(5):
        start = time.perf_counter()
        np.matmul(a, a, out=c)
        seconds.append(time.perf_counter() - start)
    return dict(median=statistics.median(seconds), seconds=seconds, sentinel=float(c[0, 0]))


def monitor(seed, name, pos, tmp, log):
    """Read the worker's start and stop bytes while sampling RSS at about 10 ms."""
    env = paths.environment(name)
    cmd = [
        paths.python_for(name),
        "-I",
        "-B",
        "-u",
        paths.HERE / "fit.py",
        str(seed),
        name,
        str(pos),
    ]
    rd, wr = os.pipe()
    env.update(MONITOR_FD=str(wr), TMPDIR=tmp, MPLCONFIGDIR=str(Path(tmp) / f"mpl-{name}"))
    with os.fdopen(rd, "rb", buffering=0) as stream:
        os.set_blocking(rd, False)
        start = time.perf_counter()
        try:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env, pass_fds=(wr,)
            )
        finally:
            os.close(wr)
        signals = b""
        peak = fitpeak = counts = multi = max_n = 0
        with proc:
            while proc.poll() is None:
                signals += stream.read(64) or b""
                rss, n = tree(proc.pid)
                peak = max(peak, rss)
                if signals == b"1":
                    fitpeak = max(fitpeak, rss)
                    counts += 1
                    multi += int(n > 1)
                    max_n = max(n, max_n)
                time.sleep(0.01)
            signals += stream.read(64) or b""
        elapsed = time.perf_counter() - start
    return dict(
        exit=proc.returncode,
        signals=signals.decode(),
        samples=counts,
        multi=multi,
        max_n=max_n,
        peak_mib=fitpeak,
        process_tree_peak_mib=peak,
        process_seconds=elapsed,
    )


def one(root, seed, name, pos, rec, tmp):
    out = root / "runs" / str(seed)
    metrics = dict(
        position=pos, seed=seed, method=name, node=rec["name"], job=rec["job"], cores=rec["chosen"]
    )
    with (root / "logs" / f"{seed}-{name}.txt").open("xb") as log:
        metrics.update(monitor(seed, name, pos, tmp, log))
    if metrics["exit"] == 0 and (out / f"{name}.json").exists():
        info = json.loads((out / f"{name}.json").read_text())
        metrics.update(
            {
                k: info[k]
                for k in (
                    "fit_seconds",
                    "peak_self_through_fit_mib",
                    "K",
                    "N",
                    "embedding",
                    "embedding_sha",
                    "z_digest",
                    "socket",
                    "cpu_seconds",
                    "child_cpu_seconds",
                    "before_hwm_mib",
                    "pools_end",
                )
            }
        )
        solver = info.get("solver", {})
        metrics.update(
            variance_s=sum(info.get("variance_helpers_s", {}).values()),
            sweeps=solver.get("n_iterations"),
            reason=solver.get("reason"),
            epochs=info.get("epochs"),
        )
    metrics["ok"] = (
        "K" in metrics
        and metrics["signals"] == "10"
        and metrics["samples"] > 0
        and metrics["peak_mib"] > 0
        and (name != "mojitoo-official" or metrics["multi"] > 0)
    )
    paths.save(out / f"{name}.time.json", metrics)
    print(
        "result",
        seed,
        name,
        metrics["ok"],
        metrics.get("fit_seconds"),
        metrics["peak_mib"],
        flush=True,
    )
    return metrics


def main(seed):
    order = paths.order(seed)
    root = paths.run_dir()
    paths.absolute(os.environ["MOJITOO_UPSTREAM"])
    os.umask(0o077)
    for folder in ("blocks", "logs", "runs", "private"):
        (root / folder).mkdir(parents=True, mode=0o700, exist_ok=True)
    rec = placement()
    os.environ.update(paths.environment("cling"))
    rec.update(seed=seed, order=order, fingerprints=paths.fingerprints())
    out = root / "runs" / str(seed)
    out.mkdir(mode=0o700)
    (root / "private" / str(seed)).mkdir(mode=0o700)
    rec["pre"] = warmup()
    paths.save(out / "block.json", rec)
    parent = Path(os.environ.get("SLURM_TMPDIR", "/tmp"))
    if not parent.is_dir() or shutil.disk_usage(parent).free < 300 * 1024**2:
        parent = root / "blocks"
    with tempfile.TemporaryDirectory(prefix="scnmt-", dir=parent) as tmp:
        rows = [one(root, seed, name, i, rec, tmp) for i, name in enumerate(order)]
    rec.update(post=warmup(), finished=time.time(), rows=rows)
    paths.save(out / "finished.json", rec)
    require(
        all(r["ok"] for r in rows), "Incomplete block. Inspect the worker logs before retrying."
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
