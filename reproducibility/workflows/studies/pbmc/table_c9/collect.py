"""Build a guarded manifest from measured blocks, never recompute training."""

import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))
from block import order
from paths import CPU, ROOT, fingerprints, sha
from summarize import METHODS


def check(seed, expected_files):
    root = ROOT / "runs" / str(seed)
    rec = json.loads((root / "finished.json").read_text())
    assert rec["seed"] == seed and rec["order"] == order(seed) and CPU in rec["cpu"]
    assert rec["fingerprints"] == expected_files
    assert len(rec["chosen"]) == 4 and len({rec["physical"][str(k)][0] for k in rec["chosen"]}) == 1
    assert len({tuple(rec["physical"][str(k)]) for k in rec["chosen"]}) == 4
    assert len(rec["rows"]) == len(METHODS)
    rows = []
    for name in METHODS:
        pos = order(seed).index(name)
        m = rec["rows"][pos]
        n = json.loads((root / (name + ".time.json")).read_text())
        info = json.loads((root / (name + ".json")).read_text())
        assert m == n and n["ok"] and n["seed"] == seed and n["method"] == name and n["position"] == pos
        if name == "cling":
            assert info["passed"] and info["solver"]["reason"] != "cap"
        assert n["node"] == rec["name"] == info["node"] and n["job"] == rec["job"] == info["job"]
        assert n["cores"] == rec["chosen"] == info["cpus"] and n["N"] == 12012 and n["K"] == info["K"]
        assert n["fit_seconds"] > 0 and n["peak_mib"] > 0 and n["fit_seconds"] < n["process_seconds"]
        assert n["embedding_sha"] == sha(ROOT / n["embedding"]) == info["embedding_sha"]
        keep = {k: v for k, v in n.items() if not isinstance(v, (list, dict))}
        keep.update(
            cores=".".join(map(str, n["cores"])),
            warmup_pre=rec["pre"]["median"],
            warmup_post=rec["post"]["median"],
            cpu=rec["cpu"],
            start_unix=info["start_unix"],
            end_unix=info["end_unix"],
            max_threads=max([int(z["threads"]) for z in n["pools_end"]] or [0]),
            versions=json.dumps(info["software"], sort_keys=True),
        )
        assert keep["max_threads"] <= 4
        rows.append(keep)
    for a, b in zip(rec["order"], rec["order"][1:]):
        assert rows[METHODS.index(a)]["end_unix"] <= rows[METHODS.index(b)]["start_unix"]
    return rows


def write(rows, dest):
    buf = io.StringIO(newline="")
    wr = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    text = buf.getvalue()
    if dest.exists():
        assert text == dest.read_text()
    else:
        with dest.open("x") as out:
            out.write(text)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        s = int(sys.argv[1])
        write(check(s, fingerprints()), ROOT / f"m-{s}.csv")
    else:
        expected_files = fingerprints()
        rows = [r for s in range(25) for r in check(s, expected_files)]
        assert len({r["cpu"] for r in rows}) == 1
        assert len({r["job"] for r in rows}) == 25
        for method in METHODS:
            assert len({r["versions"] for r in rows if r["method"] == method}) == 1
        print("Distinct nodes:", len({r["node"] for r in rows}))
        assert len(rows) == len(set((r["method"], r["seed"]) for r in rows)) == 175
        write(rows, ROOT / "manifest.csv")
