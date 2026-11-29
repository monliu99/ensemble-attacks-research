"""Feasibility check before the big run: clean accuracy of every model, and the measured
cost of the most expensive coalition, extrapolated to all coalitions.

Each surrogate appears in 2^(n-1) of the 2^n - 1 coalitions (128 of 255 for n = 8), and a
coalition's attack cost is the sum of its members' forward+backward costs, so

    total attack time = 2^(n-1) x (time of the full n-model coalition)

with no per-model benchmarks. Null-model runs (at most 5 models each) are bounded by the
full-coalition cost. Also writes clean_preds.npz, so it doubles as the pre-step for the array.

    python scripts/timing.py --pool full            # on a Bouchet GPU node (see slurm/timing.sbatch)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from ensattack.attack import mifgsm  # noqa: E402
from ensattack.coalitions import null_masks  # noqa: E402
from ensattack.data import to_unit  # noqa: E402
from ensattack.models import POOLS, load_model  # noqa: E402
from ensattack.runner import (Timer, environment, load_subset, peak_memory_mb, pick_device,  # noqa: E402
                              write_clean_preds)

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=POOLS, default="full")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--n-clean", type=int, default=1000, help="images for clean accuracy (= the run's --n-images)")
    ap.add_argument("--n-attack", type=int, default=100, help="images for the timed full-coalition attack")
    ap.add_argument("--n-final", type=int, default=1000, help="images the real run will use (for the estimate)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    pool, device = POOLS[args.pool], pick_device(args.device)
    ids, labels, images = load_subset(max(args.n_clean, args.n_attack))

    print(f"[1/2] clean accuracy on {args.n_clean} images ({device})", flush=True)
    accuracy = write_clean_preds(args.out / "clean_preds.npz", args.pool, pool, ids[:args.n_clean],
                                 labels[:args.n_clean], images[:args.n_clean], device, args.batch_size)

    print(f"[2/2] full {len(pool.surrogates)}-model coalition on {args.n_attack} images", flush=True)
    surrogates = [load_model(s, device) for s in pool.surrogates]
    targets = [load_model(t, device) for t in pool.targets]
    x_all, y_all = images[:args.n_attack], torch.as_tensor(labels[:args.n_attack])

    probe = to_unit(x_all[:2]).to(device).requires_grad_(True)
    gradient_ok = {}
    for spec, model in zip(pool.surrogates, surrogates):
        (g,) = torch.autograd.grad(model(probe).sum(), probe)
        gradient_ok[spec.name] = bool(g.abs().sum() > 0)

    warm_x = to_unit(x_all[:2]).to(device)  # warm-up (kernel selection, lazy init) is not timed
    mifgsm(surrogates, warm_x, y_all[:2].to(device), steps=1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    attack_s = score_s = 0.0
    for start in range(0, args.n_attack, args.batch_size):
        x = to_unit(x_all[start:start + args.batch_size]).to(device)
        y = y_all[start:start + args.batch_size].to(device)
        with Timer(device) as t_attack:
            x_adv = mifgsm(surrogates, x, y, steps=args.steps)
        with Timer(device) as t_score, torch.no_grad():
            for target in targets:
                target(x_adv).argmax(1)
        attack_s += t_attack.seconds
        score_s += t_score.seconds

    n = len(pool.surrogates)
    per_image_attack, per_image_score = attack_s / args.n_attack, score_s / args.n_attack
    n_main, n_null = 2**n - 1, len(null_masks(pool.null_partner_bits, pool.null_bit))
    hours = {
        "main_attacks": 2 ** (n - 1) * per_image_attack * args.n_final / 3600,
        "null_attacks_upper_bound": n_null * per_image_attack * args.n_final / 3600,
        "scoring": (n_main + n_null) * per_image_score * args.n_final / 3600,
    }
    hours["total"] = sum(hours.values())
    report = {
        "pool": args.pool, "batch_size": args.batch_size, "steps": args.steps, "n_attack": args.n_attack,
        "n_final": args.n_final, "clean_accuracy": accuracy, "surrogate_gradient_ok": gradient_ok,
        "full_coalition_seconds_per_image": per_image_attack, "scoring_seconds_per_image": per_image_score,
        "estimated_gpu_hours": hours, "peak_memory_mb": peak_memory_mb(device), **environment(device),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "timing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ["full_coalition_seconds_per_image", "estimated_gpu_hours",
                                             "peak_memory_mb", "device_name"]}, indent=2))
    broken = [name for name, ok in gradient_ok.items() if not ok]
    if broken:
        sys.exit(f"STOP: these surrogates pass no gradient to the image, so their coalitions would be broken: {broken}")


if __name__ == "__main__":
    main()
