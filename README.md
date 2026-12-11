# Which Surrogates Matter? What Drives Success in Ensemble Transfer Attacks

CPSC 4710/5710 Trustworthy Deep Learning (Yale, Fall 2026) course project by Connor Kilrain and Mo Liu.

Transfer attacks craft adversarial examples on an ensemble of public "surrogate" models and hope they also fool an unseen target model. We share one attack pipeline (MI-FGSM on averaged logits, untargeted, L∞ ε = 16/255), model pool, and metric (fooling rate on held-out targets), and each study a different driver of transfer:

- **Direction A (Mo):** Shapley valuation of surrogates. Attack every subset of 8 surrogates (255 coalitions), score each on 6 held-out targets, and compute exact Shapley values and pairwise interactions.
- **Direction B:** architectural diversity, comparing same-family and mixed-family ensembles of equal size.

Dataset: NIPS 2017 Adversarial Learning Development Set (1,000 ImageNet-compatible images).

## Layout

| Path | Contents |
|---|---|
| `20261021_project-proposal/` | Brainstorm answers and pitch list (course handouts and the SEAA paper, our closest prior work, are kept out of the repo) |
| `20261021_project-proposal/proposal/` | Proposal source (`proposal_updated.tex`, `references.bib`, NeurIPS style), figures, and compiled PDF |
| `20261021_project-proposal/proposal/eda/` | EDA script and the dataset statistics quoted in the proposal |
| `ensattack/` | Shared pipeline: data loader (label = CSV label − 1), model pools and wrappers, MI-FGSM on averaged logits, exact Shapley and interaction values, fooling rates, result files |
| `scripts/` | `fetch_data.sh`, `run_coalitions.py` (resumable coalition runs), `timing.py` (feasibility test), `shapley_table.py`, `cache_weights.py`, `env.sh` |
| `slurm/`, `docs/bouchet.md` | Cluster job scripts and step-by-step instructions for Yale's Bouchet cluster |
| `tests/` | Unit tests (Shapley values on games with known answers, data, attack, models) and end-to-end runs with tiny models |
| `results/` | Committed outputs: `clean_preds.npz`, `timing.json`, and one `coalitions/<mask>.npz` (target predictions) per coalition |

## Running the pipeline

```bash
pip install -r requirements.txt
bash scripts/fetch_data.sh                          # dataset + class names into data/ (not committed)
pytest -m "not slow"                                # fast unit tests
pytest -m slow                                      # end-to-end with tiny models, ~2 min on a laptop CPU
```

Coalition `mask` bit *i* means surrogate *i* (in `ensattack/models.py` order) is in the ensemble: masks 1–255 are the
main game; masks with bit 8 set include the random-init "useless model" baseline. Real runs happen on a GPU: see
`docs/bouchet.md`.

## Deadlines

| Date | Deliverable |
|---|---|
| Oct 21 | Project proposal |
| Dec 16 | Final report |

## Rebuilding the EDA figures

The dataset is not committed. Download the `dataset/` folder of [ZhengyuZhao/Targeted-Transfer](https://github.com/ZhengyuZhao/Targeted-Transfer) and PyTorch Hub's [`imagenet_classes.txt`](https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt), then run:

```bash
pip install numpy pandas matplotlib pillow
python eda/eda.py <dataset_dir> <imagenet_classes.txt> figures eda/dataset_stats.md
```

from `20261021_project-proposal/proposal/`.

## Architectural diversity experiments

See [docs/architecture.md](docs/architecture.md) for the fixed architecture-comparison plan,
ensemble-size ablation, separate outputs, and bootstrap analysis.
