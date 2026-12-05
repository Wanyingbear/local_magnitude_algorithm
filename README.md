# Local Magnitude — Protein B-factor Modeling

Code and data for **"Protein B-factor modeling with local magnitude"** by Wanying Bi, Jian Liu, and Hongsong Feng.

## Overview

This repository accompanies the manuscript on modeling protein B-factors (atomic displacement) from C-alpha coordinates using **local magnitude** weighting.

Magnitude characterizes the effective size of a finite metric space. The previous global magnitude formulation requires dense linear systems whose cost grows cubically with protein size. Local magnitude instead computes a **central weight** for each C-alpha atom from a neighborhood of its at most 50 nearest neighbors, retaining residue-level structural information while reducing feature-extraction cost from O(N³) to O(Nk³), where N is the number of C-alpha atoms and k the neighborhood size.

Key results:

- **Within-protein fitting** (364 proteins, 78,403 retained C-alpha atoms): mean PCC increases from 0.725 (global magnitude) to 0.728 (local magnitude).
- **Blind prediction** (345 proteins, 74,527 residues): random forests and gradient boosting with 37 auxiliary descriptors and three validation protocols (protein ten-fold, atom ten-fold, leave-one-protein-out), each over ten random seeds (0–9) — 14,600 fitted models in total.
- **External test** (20 single-chain PDB structures released in 2025, 4,613 residues): both representations evaluated under matched, pre-registered cohort selection.
- **Timing**: local feature extraction is up to 13.2× faster on large structures (e.g., 1QKI, 3,912 C-alpha atoms).

## Method in brief

For each C-alpha center i, the neighborhood Sᵢ contains the center and its nearest neighbors (k = 50). With kernel

K(i)ₐᵦ(α, p) = exp(−α‖xₛₐ − xₛᵦ‖ᵖ), p ∈ {1, 2}, α ∈ {0.1, …, 0.6},

solve K(i)w(i) = 1 by Cholesky factorization. The first entry of the solution is the **local magnitude central weight** fᵢ used as the B-factor feature; twelve (α, p) combinations give a 12-dimensional geometric descriptor. The construction is strictly positive definite, geometrically invariant under translation, rotation and reflection, and requires no matrix inverse or diagonal jitter. See the manuscript for the full theory, positivity proofs, and error bounds.

## Repository layout

```text
algorithms/             local_ca_regular.py (local magnitude), gnm.py (GNM baseline)
pipeline/               preparation, training, auditing and plotting code
data/                   task1 (364-protein fitting cohort), task2.npz (345-protein
                        prediction cohort with 37 auxiliary descriptors), datasets.json
cache/k50/              precomputed local features and ten-seed checkpoints
matched_alpha/          within-protein fitting at matched alpha ranges (task1.py)
external_validation/    2025 PDB external cohort: selection, training and scoring
results/                blind-prediction round-2 outputs and figures
server/                 Slurm submission scripts for cluster runs
notices/                data provenance (DATA_SOURCES.md) and upstream dataset license
run_experiment.py       unified CLI: prepare / train / report / audit / all
verify_bundle.py        fixed-input hash and LU identity checks
experiment.json         unified configuration (k=50, alphas, seeds, models, protocols)
RUN_10_SEEDS.md         detailed ten-seed blind-test guide (Chinese)
```

## Requirements

Python 3.13 was used for the reported results. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Main packages: numpy, scipy, pandas, scikit-learn, threadpoolctl, matplotlib, filelock (pinned versions in `requirements.txt`).

## Quick start

Run integrity checks, then the full ten-seed blind test (training, per-fold verification, and figures). `--workers 8` can be adjusted to available CPU cores and memory:

```bash
python verify_bundle.py
python run_experiment.py all --workers 8
```

Partial runs are supported:

```bash
python run_experiment.py train --protocols protein_cv --workers 8
python run_experiment.py report --allow-partial
```

`--protocols` accepts `protein_cv`, `atom_cv`, `lopo`; `--models` accepts `RF`, `GBDT`; `--cases` accepts `local_low`, `aux37`; `--seeds` accepts any subset of 0–9. On a Slurm cluster run `bash server/submit_slurm.sh 80 8 10` from a shared directory (arguments: number of shards, CPUs per shard, max concurrent shards).

Interrupted runs resume from atomic per-fold checkpoints (`cache/k50/ten_seeds/` and `results/k50/aux37_ten_seeds/checkpoints/`).

Within-protein fitting alone: `python matched_alpha/task1.py`.

## Outputs

Results are written to `results/k50/ten_seeds/`:

| File | Content |
| --- | --- |
| `REPORT.md` | Three-decimal summary of the six blind comparisons |
| `task2/comparison_mean_sd.csv` | Paired PCC/RMSE/MAE differences, mean and sample SD over ten seeds |
| `task2/paired_by_seed.csv`, `by_seed.csv` | Per-seed paired and per-input results |
| `task2/validation.json`, `progress.csv` | Verified fold counts and completeness |
| `task2/per_protein.csv`, `fold_metrics.csv` | Per-protein and per-fold metrics |
| `task2/lopo_subsets_mean_sd.csv` | Small / Medium / Large / Superset LOPO PCCs |
| `figure5_blind_prediction.png` | Final blind-prediction figure when all seeds complete |

Scoring: the primary PCC averages the ten test-fold PCCs per seed (ten-fold protocols) or per-protein PCCs (LOPO); RMSE/MAE pool all held-out residues; final scores average the ten seeds with sample SD (denominator 9).

## Data provenance

Inputs derive from the public benchmark of Bi et al., *Topological magnitude for protein flexibility analysis*, Royal Society Open Science 12, 251599 (2025). Within-protein fitting uses 364 proteins / 78,403 C-alpha observations; internal cross-validation uses 345 proteins / 74,527 residues (archived row order, 37 auxiliary columns, archived B-factors). See `notices/DATA_SOURCES.md` and `notices/dataset_LICENSE.txt` for upstream attribution and licensing.

## Citation

If you use this code or data, please cite the manuscript:

```bibtex
@article{bi2026localmagnitude,
  author  = {Bi, Wanying and Liu, Jian and Feng, Hongsong},
  title   = {Protein {B}-factor modeling with local magnitude},
  year    = {2026},
  note    = {Manuscript; code and data at \url{https://github.com/Wanyingbear/local_magnitude_algorithm}}
}
```

(BibTeX entry will be updated with journal details upon publication.)

## License

The code is released under the MIT License (see `LICENSE`). The upstream benchmark dataset follows its own license terms, described in `notices/`.
