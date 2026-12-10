"""Compare two results folders on the coalitions they both ran (same members, same settings).

    python scripts/consistency_check.py --other <folder>     # writes results/analysis/consistency.csv

Used for the report's consistency note: Direction B's results live on the `architechure` branch,
in a pool whose first 8 surrogates match ours. To reproduce:
    mkdir -p /tmp/dirb && git archive origin/architechure results/architecture | tar -x -C /tmp/dirb
    python scripts/consistency_check.py --other /tmp/dirb/results/architecture

Coalitions are matched by their member names (not mask numbers), so pools with extra surrogates
compare correctly. Per matched coalition and target: share of clean-correct images whose fooled /
not-fooled outcome agrees, and the fooling-rate difference.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ensattack.results import load_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("eps", "steps", "mu", "n_images", "targets")


def by_members(folder: Path) -> dict:
    out = {}
    for p in sorted((folder / "coalitions").glob("*.npz")):
        meta, arrays = load_npz(p)
        out[tuple(sorted(meta["members"]))] = (meta, arrays["preds"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--other", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="default: <results>/analysis/consistency.csv")
    args = ap.parse_args()
    out = args.out or args.results / "analysis" / "consistency.csv"

    meta_a, clean_a = load_npz(args.results / "clean_preds.npz")
    meta_b, clean_b = load_npz(args.other / "clean_preds.npz")
    if meta_a["targets"] != meta_b["targets"] or not np.array_equal(clean_a["labels"], clean_b["labels"]):
        sys.exit("the two folders use different targets or labels")
    clean_agree = float((clean_a["target_preds"] == clean_b["target_preds"]).mean())
    labels, targets = clean_a["labels"], meta_a["targets"]
    ok = clean_a["target_preds"] == labels

    a, b = by_members(args.results), by_members(args.other)
    shared = sorted(set(a) & set(b), key=lambda m: (len(m), m))
    rows = []
    for members in shared:
        (ma, pa), (mb, pb) = a[members], b[members]
        if any(ma.get(k) != mb.get(k) for k in SETTINGS):
            sys.exit(f"{'+'.join(members)}: different attack settings in the two folders")
        fa, fb = (pa != labels) & ok, (pb != labels) & ok
        for t, target in enumerate(targets):
            fr_a, fr_b = fa[t][ok[t]].mean(), fb[t][ok[t]].mean()
            rows.append(["+".join(members), target, ma.get("device_name"), mb.get("device_name"),
                         float((fa[t] == fb[t])[ok[t]].mean()), float(fr_a), float(fr_b), float(fr_b - fr_a)])

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["members", "target", "gpu_a", "gpu_b", "outcome_agreement", "fr_a", "fr_b", "fr_diff"])
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in row] for row in rows])
    diffs = np.array([r[-1] for r in rows])
    agree = np.array([r[4] for r in rows])
    print(f"clean predictions agree on {clean_agree:.4f} of (target, image) pairs")
    print(f"{len(shared)} shared coalitions x {len(targets)} targets: |FR difference| mean {np.abs(diffs).mean():.4f}, "
          f"max {np.abs(diffs).max():.4f}; per-image outcome agreement {agree.min():.3f}-{agree.max():.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
