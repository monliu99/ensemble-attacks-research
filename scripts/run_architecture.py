"""List or execute the fixed architecture experiment plan (not all 2^11 coalitions)."""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ensattack.architecture import experiment_plan
from ensattack.models import POOLS
from ensattack.results import load_npz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--out", type=Path, default=root / "results/architecture")
    ap.add_argument("--list", action="store_true", help="print plan without loading data or weights")
    args, runner_args = ap.parse_known_args()
    if any(a.split("=")[0] in {"--pool", "--game", "--masks"} for a in runner_args):
        ap.error("pool and masks are fixed by the architecture design")
    plan = experiment_plan(POOLS["architecture"])
    masks = sorted({r["mask"] for r in plan})
    if args.list:
        for row in plan:
            print(f"{row['group']:22} k={row['size']} mask={row['mask']:4} {'+'.join(row['members'])}")
        print(f"{len(masks)} unique attacks; shared subsets run once")
        return
    if args.out.resolve() == (root / "results").resolve():
        ap.error("choose an output directory for the architecture experiment, such as results/architecture")
    clean_file = args.out / "clean_preds.npz"
    if clean_file.exists() and load_npz(clean_file)[0].get("pool") != "architecture":
        ap.error("output contains another pool's results; choose a different --out")
    subprocess.run([sys.executable, str(root / "scripts/run_coalitions.py"),
                    "--pool", "architecture", "--out", str(args.out),
                    "--masks", ",".join(map(str, masks)), "--load-per-coalition", *runner_args], check=True)


if __name__ == "__main__":
    main()
