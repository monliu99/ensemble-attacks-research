# Source from the repo root on Bouchet:  source scripts/env.sh
# Keeps model weights inside the repo folder (gitignored) so compute nodes, which may
# have no internet, find everything the login node downloaded.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="$ROOT/hf_cache"        # timm weights hosted on Hugging Face
export TORCH_HOME="$ROOT/torch_cache"  # any weights fetched through torch.hub
unset PYTHONPATH                       # the course environment sets one that shadows our venv
if [ -z "${PY:-}" ]; then              # set PY to your venv's python before sourcing
  echo "WARNING: PY is not set; using 'python'. Set PY first (see docs/bouchet.md)." >&2
  PY=python
fi
export PY
echo "HF_HOME=$HF_HOME  TORCH_HOME=$TORCH_HOME  PY=$PY"
