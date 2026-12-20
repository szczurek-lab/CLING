"""Validate all 200 fresh fits and write the private manifest for scoring."""

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from studies.evo_devo.controlled import paths
from studies.evo_devo.controlled.paths import METHODS, SEEDS, THREADS, require


def verify_worker(root, block, pos, worker, info):
    name = block["order"][pos]
    seed = block["seed"]
    for key, value in (
        ("job", block["job"]),
        ("node", block["name"]),
        ("seed", seed),
        ("method", name),
        ("position", pos),
        ("N", paths.N),
    ):
        require(
            worker.get(key) == info.get(key) == value, f"Inconsistent {key} in block {seed}, {name}"
        )
    require(
        worker["ok"]
        and info["setting"] == "evo"
        and info["views"] == list(paths.VIEWS)
        and worker["exit"] == 0
        and worker["signals"] == "10"
        and worker["samples"] > 0
        and (name != "mojitoo-official" or worker["multi"] > 0),
        f"Missing timing markers or samples for {name}",
    )
    require(
        worker["cores"] == block["chosen"] == info["cpus"]
        and worker["socket"] == info["socket"] == block["physical"][str(block["chosen"][0])][0],
        "Worker ran on a different socket or core set",
    )
    require(worker["K"] == info["K"] and 0 < worker["K"] <= 30, "Invalid embedding width")
    if name.startswith("multigrate-"):
        require(worker["K"] == int(name.split("-")[-1]), "Missing Multigrate coordinates")
    if name == "mojitoo-official":
        require(info["upstream"] == paths.UPSTREAM, "MOJITOO source mismatch")
    if name == "cling":
        solver = info["solver"]
        require(
            info["passed"]
            and solver["reason"] == worker["reason"]
            and solver["reason"] in ("three_blocks", "early_exit", "qualified_at_cap")
            and solver["mode"] == "complete"
            and info["nobs"] == paths.N * paths.FEATURES * len(paths.VIEWS)
            and info["prior_shape"] == 3
            and info["prior_rate"] == 2.5
            and info["initial_K"] == info["K_full"] == 30
            and len(info["kept"]) == worker["K"]
            and not info["fallback"]
            and info["ceiling"] == 48000
            and solver["quick"] == solver["n_iterations"] == worker["sweeps"]
            and 4000 <= worker["sweeps"] <= 48000
            and worker["sweeps"] % 2000 == 0
            and len(solver["trace"]) == len(solver["log"]) == worker["sweeps"] // 250
            and solver["trace"][-1]["t"] == worker["sweeps"]
            and solver["trace"][-1]["kept"] == info["kept"],
            "Invalid CLING stop or retention",
        )
    for key in ("fit_seconds", "process_seconds", "peak_mib"):
        require(math.isfinite(worker[key]) and worker[key] > 0, "Invalid fitted resources")
    require(
        worker["fit_seconds"] == info["fit_seconds"] < worker["process_seconds"]
        and worker["peak_mib"] <= worker["process_tree_peak_mib"]
        and info["start_unix"] < info["end_unix"],
        "Invalid fitting interval",
    )
    require(worker["pools_end"] == info["pools_end"], "Inconsistent thread pools")
    threads = max([int(p["threads"]) for p in info["pools_end"]], default=0)
    require(threads <= THREADS, "Worker exceeded the thread budget")
    path = Path("private") / str(seed) / f"{name}.npz"
    require(
        worker["embedding"] == info["embedding"] == str(path)
        and worker["embedding_sha"] == info["embedding_sha"] == paths.sha(root / path)
        and worker["z_digest"] == info["z_digest"],
        "Embedding changed or mismatched",
    )
    row = {k: v for k, v in worker.items() if not isinstance(v, (list, dict))}
    row.update(
        setting="evo",
        cores=".".join(map(str, worker["cores"])),
        warmup_pre=block["pre"]["median"],
        warmup_post=block["post"]["median"],
        cpu=block["cpu"],
        start_unix=info["start_unix"],
        end_unix=info["end_unix"],
        max_threads=threads,
        versions=json.dumps(info["software"], sort_keys=True),
    )
    return row


def verify_block(root, seed, files):
    folder = root / "runs" / str(seed)
    block = json.loads((folder / "finished.json").read_text())
    require(
        block["seed"] == seed
        and block["order"] == paths.order(seed)
        and paths.cpu_model() in block["cpu"]
        and len(block["rows"]) == len(METHODS),
        "Wrong hardware, seed or order",
    )
    require(block["fingerprints"] == files, "Inputs or code changed between blocks")
    ids = {tuple(block["physical"][str(c)]) for c in block["chosen"]}
    require(
        len(block["chosen"]) == len(ids) == THREADS and len({i[0] for i in ids}) == 1,
        "Expected four physical cores on one socket",
    )
    rows = {}
    previous = block["start"]
    for pos, name in enumerate(block["order"]):
        worker = json.loads((folder / f"{name}.time.json").read_text())
        require(worker == block["rows"][pos], "Timing records disagree")
        info = json.loads((folder / f"{name}.json").read_text())
        row = verify_worker(root, block, pos, worker, info)
        require(
            previous <= row["start_unix"] < row["end_unix"] <= block["finished"],
            "Overlapping workers",
        )
        previous = row["end_unix"]
        rows[name] = row
    return [rows[method] for method in METHODS]


def collect(root, files, allow_node_reuse=False):
    rows = [r for seed in SEEDS for r in verify_block(root, seed, files)]
    require(len({r["job"] for r in rows}) == len(SEEDS), "Duplicate allocation")
    require(len({r["cpu"] for r in rows}) == 1, "Multiple CPU models")
    nodes = len({r["node"] for r in rows})
    require(
        allow_node_reuse or nodes == len(SEEDS),
        "Node reuse differs from the original experiment. See --allow-node-reuse.",
    )
    for method in METHODS:
        require(
            len({r["versions"] for r in rows if r["method"] == method}) == 1,
            f"Different package versions for {method}",
        )
    print(f"Verified {len(rows)} fits across {nodes} distinct nodes.")
    return rows


def write(rows, dest):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text = buf.getvalue()
    if dest.exists():
        require(text == dest.read_text(), "Existing manifest differs from the verified records")
    else:
        with dest.open("x", newline="") as stream:
            stream.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Verify one complete allocation")
    parser.add_argument(
        "--allow-node-reuse",
        action="store_true",
        help="Allow same-model nodes to be reused across seeds",
    )
    args = parser.parse_args()
    root = paths.run_dir()
    files = paths.fingerprints()
    if args.seed is None:
        write(collect(root, files, args.allow_node_reuse), root / "manifest.csv")
    else:
        write(verify_block(root, args.seed, files), root / f"m-{args.seed}.csv")


if __name__ == "__main__":
    main()
