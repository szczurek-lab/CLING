"""All seven methods run in randomised, position-balanced order on a single socket."""

import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))
from paths import HERE, ROOT, env, fingerprints, place, py, save
from summarize import METHODS


def order(seed):
    # Three complete permutations of seven cyclic Latin rows plus four distinct rows.
    rng = random.Random(17122026)
    rows = []
    for g in range(4):
        labels = list(METHODS)
        rng.shuffle(labels)
        turns = list(range(7))
        rng.shuffle(turns)
        for k in turns:
            rows.append(labels[k:] + labels[:k])
    return rows[seed]


def tree(pid):
    # During MOJITOO, include R under the Python launcher.
    seen = set()
    todo = [pid]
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
            pass
    return total * os.sysconf("SC_PAGE_SIZE") / 2**20, len(seen)


def warmup():
    import numpy as np

    a = np.random.default_rng(20261217).normal(size=(1200, 1200))
    c = a @ a
    v = []
    for j in range(5):
        t = time.perf_counter()
        np.matmul(a, a, out=c)
        v.append(time.perf_counter() - t)
    return dict(median=statistics.median(v), seconds=v, sentinel=float(c[0, 0]))


def one(seed, name, pos, rec, tmp):
    out = ROOT / "runs" / str(seed)
    rd, wr = os.pipe()
    os.set_blocking(rd, False)
    environment = env(name)
    environment.update(MONITOR_FD=str(wr), TMPDIR=tmp, MPLCONFIGDIR=tmp + "/mpl-" + name)
    t0 = time.perf_counter()
    with (ROOT / "logs" / f"{seed}-{name}.txt").open("xb") as log:
        proc = subprocess.Popen(
            [py(name), "-I", "-B", "-u", str(HERE / "fit.py"), str(seed), name, str(pos)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            pass_fds=(wr,),
        )
        os.close(wr)
        signals = b""
        peak = 0
        fitpeak = 0
        counts = 0
        multi = 0
        max_n = 0
        while proc.poll() is None:
            try:
                signals += os.read(rd, 64)
            except BlockingIOError:
                pass
            rss, n = tree(proc.pid)
            peak = max(peak, rss)
            if signals == b"1":
                fitpeak = max(fitpeak, rss)
                counts += 1
                multi += int(n > 1)
                max_n = max(n, max_n)
            time.sleep(0.05)
        signals += os.read(rd, 64)
        os.close(rd)
    elapsed = time.perf_counter() - t0
    metrics = dict(
        position=pos,
        seed=seed,
        method=name,
        node=rec["name"],
        job=rec["job"],
        cores=rec["chosen"],
        exit=proc.returncode,
        signals=signals.decode(),
        samples=counts,
        multi=multi,
        max_n=max_n,
        peak_mib=fitpeak,
        process_tree_peak_mib=peak,
        process_seconds=elapsed,
    )
    if proc.returncode == 0 and (out / (name + ".json")).exists():
        info = json.loads((out / (name + ".json")).read_text())
        metrics.update(
            {
                k: info[k]
                for k in [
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
                ]
            }
        )
        metrics.update(
            variance_s=sum(info.get("variance_helpers_s", {}).values()),
            sweeps=info.get("solver", {}).get("n_iterations"),
            reason=info.get("solver", {}).get("reason"),
            epochs=info.get("epochs"),
        )
    metrics["ok"] = bool(
        "K" in metrics
        and signals == b"10"
        and counts > 0
        and fitpeak > 0
        and (name != "mojitoo-official" or multi > 0)
    )
    save(out / (name + ".time.json"), metrics)
    print("result", seed, name, metrics["ok"], metrics.get("fit_seconds"), fitpeak, flush=True)
    return metrics


def main():
    seed = int(sys.argv[1])
    assert 0 <= seed <= 24
    for folder in ("blocks", "logs", "runs", "private"):
        (ROOT / folder).mkdir(parents=True, mode=0o700, exist_ok=True)
    rec = place()
    rec.update(seed=seed, order=order(seed))
    save(ROOT / "blocks" / f"placement-{seed}-{rec['job']}.json", rec)
    print("placement", rec, flush=True)
    if len(rec["chosen"]) < 4:
        sys.exit(70)
    os.environ.update(env("cling"))
    rec["fingerprints"] = fingerprints()
    out = ROOT / "runs" / str(seed)
    out.mkdir(mode=0o700)
    (ROOT / "private" / str(seed)).mkdir(mode=0o700)
    rec["pre"] = warmup()
    save(out / "block.json", rec)
    rows = []
    with tempfile.TemporaryDirectory(
        prefix="pbmc17-", dir=os.environ.get("SLURM_TMPDIR", "/tmp")
    ) as tmp:
        for i, name in enumerate(rec["order"]):
            print("start", seed, name, i, time.time(), flush=True)
            rows.append(one(seed, name, i, rec, tmp))
    rec.update(post=warmup(), finished=time.time(), rows=rows)
    save(out / "finished.json", rec)
    assert all(r["ok"] for r in rows)


if __name__ == "__main__":
    main()
