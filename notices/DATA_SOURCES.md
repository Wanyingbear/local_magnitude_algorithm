# Data and attribution

The inputs derive from Bi W, Feng H, Wu J, Li J and Wei G-W (2025), “Topological magnitude for protein flexibility analysis,” Royal Society Open Science 12, 251599. The source repository was obtained at commit ae22b0bb3c88f6c0508eddb62c734debc9c28d4a. The MIT license is included. [Article](https://doi.org/10.1098/rsos.251599) · [Source repository](https://github.com/Wanyingbear/B-factor) · [License](dataset_LICENSE.txt)

Task 1 retains 364 proteins and 78,403 Cα observations after removing 16 calcium ions. Task 2 uses the supplied row order, 37 auxiliary columns and B-factor labels, excluding 3P6J, for 345 proteins and 74,527 observations.

The desktop package records the origins of the historical Local seed-0 checkpoints in `cache_lineage.json`. The ten-seed server package includes the inputs and computed features. It trains both feature sets in the selected environment and records the software versions for every fold. Historical parameter selection included proteins shared between the two tasks.
