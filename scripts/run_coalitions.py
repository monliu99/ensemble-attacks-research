"""Attack coalitions of surrogates and score each attack on every held-out target.

Step 1 (once):   python scripts/run_coalitions.py --pool full --clean-only
Step 2 (array):  python scripts/run_coalitions.py --pool full --game all --chunk $I --n-chunks $K

Each coalition writes results/coalitions/<mask>.npz (target predictions [T, N], int16).
Finished coalitions are skipped, so a killed or timed-out task can simply be resubmitted.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ensattack.coalitions import chunk  # noqa: E402
from ensattack.evaluate import fooling_rate  # noqa: E402
from ensattack.models import POOLS, load_model  # noqa: E402
from ensattack.results import coalition_path, finished_masks, load_npz, save_npz_atomic  # noqa: E402
from ensattack.runner import (Timer, attack_and_score, environment, load_subset, peak_memory_mb,  # noqa: E402
                              pick_device, select_masks, write_clean_preds)

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=POOLS, default="full")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--clean-only", action="store_true", help="only write clean_preds.npz (run once, before the array)")
    ap.add_argument("--game", choices=["main", "null", "all"], default="all")
    ap.add_argument("--masks", help="comma-separated coalition masks (overrides --game)")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--eps", type=float, default=16 / 255)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--load-per-coalition", action="store_true",
                    help="load only the current ensemble's surrogates (lower GPU memory)")
    args = ap.parse_args()

    pool, device = POOLS[args.pool], pick_device(args.device)
    ids, labels, images = load_subset(args.n_images)
    clean_file = args.out / "clean_preds.npz"

    if args.clean_only:
        write_clean_preds(clean_file, args.pool, pool, ids, labels, images, device, args.batch_size)
        return

    if not clean_file.exists():
        sys.exit(f"missing {clean_file}: run with --clean-only first (once, before any array task)")
    clean_meta, clean = load_npz(clean_file)
    if clean_meta["pool"] != args.pool or list(clean["image_ids"]) != ids:
        sys.exit(f"{clean_file} was made for pool={clean_meta['pool']}, n_images={clean_meta['n_images']}; "
                 f"this run is pool={args.pool}, n_images={len(ids)}")

    masks = [int(m) for m in args.masks.split(",")] if args.masks else select_masks(pool, args.game)
    mine = chunk(masks, args.chunk, args.n_chunks)
    settings = {"pool": args.pool, "n_images": len(ids), "eps": args.eps, "steps": args.steps, "mu": args.mu}
    try:
        done = finished_masks(args.out, mine, settings)
    except ValueError as e:
        sys.exit(str(e))
    todo = [m for m in mine if m not in done]
    print(f"chunk {args.chunk}/{args.n_chunks}: {len(mine)} coalitions, skipped {len(mine) - len(todo)} already done")
    if not todo:
        return

    needed = {spec.name: spec for m in todo for spec in pool.members(m)}
    surrogates = {} if args.load_per_coalition else {name: load_model(spec, device) for name, spec in needed.items()}
    targets = [load_model(spec, device) for spec in pool.targets]
    target_names = [t.name for t in pool.targets]

    for mask in todo:
        names = [s.name for s in pool.members(mask)]
        if args.load_per_coalition:
            surrogates = {s.name: load_model(s, device) for s in pool.members(mask)}
        with Timer(device) as timer:
            preds = attack_and_score([surrogates[n] for n in names], targets, images, labels, device,
                                     args.batch_size, args.eps, args.steps, args.mu)
        meta = {"mask": mask, "members": names, "pool": args.pool, "targets": target_names, "n_images": len(ids),
                "eps": args.eps, "steps": args.steps, "mu": args.mu, "seconds": timer.seconds,
                "peak_memory_mb": peak_memory_mb(device), **environment(device)}
        save_npz_atomic(coalition_path(args.out, mask), meta, preds=preds)
        if args.load_per_coalition:
            surrogates.clear()
        frs = " ".join(f"{fooling_rate(clean['target_preds'][t], preds[t], labels):.2f}" for t in range(len(targets)))
        print(f"mask {mask:3d} {'+'.join(names):<60} {timer.seconds:7.1f}s  FR {frs}", flush=True)


if __name__ == "__main__":
    main()
