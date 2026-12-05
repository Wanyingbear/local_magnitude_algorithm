"""Classical uniform-spring Gaussian network model on C-alpha coordinates."""
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components


def gnm_fluctuations(xyz, cutoff=7.0):
    """Return diag(Gamma^+) and spectral diagnostics for a connected network.

    Gamma has -1 for distinct C-alpha pairs at distance <= cutoff (angstrom),
    and node degree on its diagonal. All nonzero modes contribute. The common
    physical prefactor is omitted because a positive scalar supplies B units.
    Disconnected networks raise an error instead of hiding extra zero modes.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        raise ValueError("xyz must contain at least two 3D coordinates")
    if not np.isfinite(xyz).all() or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Coordinates must be finite and cutoff positive")
    distances = cdist(xyz, xyz)
    np.fill_diagonal(distances, np.inf)
    if np.any(distances == 0):
        raise ValueError("Duplicate C-alpha coordinates")
    adjacency = distances <= cutoff
    components = connected_components(adjacency, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"GNM graph has {components} disconnected components")
    gamma = -adjacency.astype(float)
    np.fill_diagonal(gamma, adjacency.sum(axis=1))
    eigenvalues, eigenvectors = eigh(gamma, check_finite=False)
    tolerance = len(xyz) * np.finfo(float).eps * eigenvalues[-1]
    positive = eigenvalues > tolerance
    if np.count_nonzero(~positive) != 1 or eigenvalues[0] < -tolerance:
        raise ValueError("GNM spectrum does not have exactly one zero mode")
    fluctuations = (eigenvectors[:, positive] ** 2) @ (1 / eigenvalues[positive])
    return fluctuations, {
        "cutoff_angstrom": float(cutoff), "atoms": len(xyz),
        "contacts": int(adjacency.sum() // 2), "zero_modes": 1,
        "positive_modes": int(positive.sum()),
        "smallest_positive_eigenvalue": float(eigenvalues[positive][0]),
        "zero_mode_tolerance": float(tolerance),
    }


def calibrate_gnm(fluctuations, bfactor):
    """Fit B = scale * diag(Gamma^+) by least squares, without an intercept.

    This is an in-sample calibration of units, not a blind prediction. A
    positive scale preserves the raw GNM PCC. No cutoff search is performed.
    """
    fluctuations = np.asarray(fluctuations, dtype=float)
    bfactor = np.asarray(bfactor, dtype=float)
    if fluctuations.ndim != 1 or fluctuations.shape != bfactor.shape:
        raise ValueError("Fluctuations and B-factor must be aligned vectors")
    if not np.isfinite(fluctuations).all() or not np.isfinite(bfactor).all():
        raise ValueError("Inputs must be finite")
    denominator = float(fluctuations @ fluctuations)
    if denominator <= 0:
        raise ValueError("Fluctuations must be nonzero")
    scale = float(fluctuations @ bfactor / denominator)
    if scale <= 0:
        raise ValueError("GNM calibration requires a positive scale")
    return scale * fluctuations, scale
