"""List or run the controlled diversity triples for all three target families."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ensattack.controlled_diversity import POOL, experiment_plan, unique_masks
from ensattack.models import POOLS
from ensattack.results import load_npz


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--list", action="store_true", help="print triples without loading models or images")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / POOL)
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    args = ap.parse_args()
    pool = POOLS[POOL]
    masks = unique_masks(experiment_plan(pool))
    if args.list:
        for mask in masks:
            members = pool.members(mask)
            print(f"{mask:3d}  {len({s.family for s in members})} families  "
                  + " + ".join(s.name for s in members))
        print(f"{len(masks)} unique triples, each evaluated on {len(pool.targets)} targets")
        return

    out = args.out.resolve()
    if out in {(ROOT / "results").resolve(), (ROOT / "results/architecture").resolve()}:
        ap.error("choose a separate directory for controlled diversity")
    if not 1 <= args.n_images <= 1000 or args.batch_size < 1 or not 0 <= args.chunk < args.n_chunks:
        ap.error("invalid image count, batch size or chunk")
    clean = out / "clean_preds.npz"
    if clean.exists():
        meta, _ = load_npz(clean)
        if meta["pool"] != POOL or meta["n_images"] != args.n_images:
            ap.error("output contains another pool or image count; choose a different --out")
    elif (out / "coalitions").exists():
        ap.error("found coalitions without clean predictions; choose a different --out")
    command = [sys.executable, str(ROOT / "scripts/run_coalitions.py"),
               "--pool", POOL, "--out", str(out), "--device", args.device,
               "--n-images", str(args.n_images), "--batch-size", str(args.batch_size),
               "--chunk", str(args.chunk), "--n-chunks", str(args.n_chunks),
               "--load-per-coalition", "--masks", ",".join(map(str, masks))]
    if args.clean_only:
        command.append("--clean-only")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
