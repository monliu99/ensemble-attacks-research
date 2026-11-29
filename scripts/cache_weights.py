"""Download every pretrained model in a pool so later jobs can run offline.

Run on the Bouchet login node (it has internet) after `source scripts/env.sh`:
    $PY scripts/cache_weights.py --pool full
Then check that offline loading works (what the compute nodes will do):
    HF_HUB_OFFLINE=1 $PY scripts/cache_weights.py --pool full
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import timm  # noqa: E402

from ensattack.models import POOLS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=POOLS, default="full")
    args = ap.parse_args()

    pool = POOLS[args.pool]
    print(f"HF_HOME={os.environ.get('HF_HOME', '(default ~/.cache/huggingface)')}  "
          f"TORCH_HOME={os.environ.get('TORCH_HOME', '(default ~/.cache/torch)')}  "
          f"offline={os.environ.get('HF_HUB_OFFLINE', '0')}")
    specs = [s for s in pool.surrogates + pool.targets if s.pretrained]
    for k, spec in enumerate(specs, 1):
        model = timm.create_model(spec.timm_id, pretrained=True)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[{k:2d}/{len(specs)}] {spec.timm_id:<45} {n_params:6.1f}M params  ok", flush=True)
    print(f"all {len(specs)} pretrained models load; the null model ({pool.null.name}) needs no download")


if __name__ == "__main__":
    main()
