"""Shared fold identities, out-of-fold scores and paired ten-seed summaries."""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as c
from matched_alpha.prepare import BANKS, LOW, HIGH, feature_path

OUTPUT = c.RESULTS / "ten_seeds"
CHECKPOINTS = c.CACHE / "ten_seeds"
CASES = {"local_low": (LOW, "local"), "local_high": (HIGH, "local")}
LOCAL = "local_low"
AUX_ONLY = "aux37"
PREDICTION_CASES = (LOCAL, AUX_ONLY)
PROTOCOLS = ("protein_cv", "atom_cv", "lopo")
MODELS = ("GBDT", "RF")
METRICS = ("primary_pcc", "pooled_pcc", "mean_protein_pcc", "rmse", "mae")


def selection(values, permitted):
    result = list(permitted if values is None else values)
    if not result or len(set(result)) != len(result) or not set(result) <= set(permitted):
        raise ValueError(f"Expected distinct members of {list(permitted)}, got {result}")
    return result


def feature_matrix(task, case, prep):
    bank, method = CASES[case]
    path = feature_path(bank, task, method)
    if c.sha(path) != prep["feature_hashes"][f"{bank}/{task}/{method}"]:
        raise ValueError(f"Feature hash mismatch: {path}")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (prep[f"{task}_rows"], 49 if task == "task2" else 12)
    if x.shape != expected or not np.isfinite(x).all():
        raise ValueError(f"Invalid feature matrix: {path}")
    return x


def fold_ids(groups, protocol, seed):
    # factorize preserves the original package's first-occurrence protein order.
    if protocol == "lopo":
        return pd.factorize(groups, sort=False)[0].astype(np.int32)
    ids = np.full(len(groups), -1, dtype=np.int32)
    for fold, train, test in c.splits(groups, protocol, seed):
        if (np.any(ids[test] >= 0) or len(train) + len(test) != len(groups)
                or np.intersect1d(train, test).size):
            raise ValueError("Invalid cross-validation partition")
        if protocol == "protein_cv" and np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("Protein leakage in cross-validation")
        ids[test] = fold
    if ids.min() != 0 or ids.max() != 9:
        raise ValueError("Incomplete ten-fold split")
    return ids


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                     dir=path.parent, suffix=".tmp", delete=False) as f:
        frame.to_csv(f, index=False)
    os.replace(f.name, path)


def protein_indices(groups):
    return pd.DataFrame({"protein": groups}).groupby("protein", sort=False).indices


def score_predictions(y, pred, folds, proteins, protocol):
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Each target must have a finite out-of-fold prediction")
    fold_rows = []
    for fold in range(int(folds.max()) + 1):
        test = folds == fold
        fold_rows.append(dict(fold=fold, **c.metrics(y[test], pred[test])))
    protein_rows = [dict(protein=p, **c.metrics(y[ix], pred[ix])) for p, ix in proteins.items()]
    per_protein = c.mean_valid([row["pcc"] for row in protein_rows])
    per_fold = c.mean_valid([row["pcc"] for row in fold_rows])
    pooled = c.metrics(y, pred)
    summary = dict(primary_pcc=per_protein if protocol == "lopo" else per_fold,
                   mean_fold_pcc=per_fold, mean_protein_pcc=per_protein, pooled_pcc=pooled["pcc"],
                   rmse=pooled["rmse"], mae=pooled["mae"], rows=len(y), proteins=len(proteins))
    return summary, pd.DataFrame(fold_rows), pd.DataFrame(protein_rows)


def mean_sd(frame, keys, metrics, seeds):
    columns = [*keys, "n_seeds", *[name + end for name in metrics for end in ("_mean", "_sd")]]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    if frame.duplicated([*keys, "seed"]).any() or not set(frame.seed) <= set(seeds):
        raise ValueError("Duplicate or unconfigured seed in aggregate")
    complete = frame.groupby(keys, sort=False)["seed"].transform("count") == len(seeds)
    if not complete.any():
        return pd.DataFrame(columns=columns)
    grouped = frame[complete].groupby(keys, sort=False)[metrics]
    averaged = grouped.agg(["mean", "std"])
    averaged.columns = [metric + ("_mean" if stat == "mean" else "_sd") for metric, stat in averaged]
    averaged["n_seeds"] = len(seeds)
    return averaged.reset_index()[columns]


def publish(task, records, requested_seeds):
    """Publish means/SD only for complete, identically paired seed sets."""
    dest = OUTPUT / task
    cols = ["protocol", "model", "case", "seed", *METRICS]
    frame = pd.DataFrame(records)
    if frame.empty:
        frame = pd.DataFrame(columns=cols)
    if frame.duplicated(["protocol", "model", "case", "seed"]).any():
        raise ValueError("Duplicate seed result")
    write_csv(frame, dest / "by_seed.csv")
    method_metrics = [m for m in [*METRICS, "mean_fold_pcc", "baseline_rmse", "baseline_mae"] if m in frame]
    write_csv(mean_sd(frame, ["protocol", "model", "case"], method_metrics, requested_seeds),
              dest / "metrics_mean_sd.csv")
    if task == "task1":
        return frame
    ids = ["protocol", "model", "seed"]
    keys = ["protocol", "model"]
    aux = frame.loc[frame["case"] == AUX_ONLY, ids + list(METRICS)]
    local = frame.loc[frame["case"] == LOCAL, ids + list(METRICS)]
    pairs = aux.merge(local, on=ids, suffixes=("_aux", "_local"), validate="one_to_one")
    values = []
    for m in METRICS:
        pairs.rename(columns={m+"_aux": "aux37_"+m, m+"_local": "local49_"+m}, inplace=True)
        pairs["delta_"+m] = pairs["local49_"+m] - pairs["aux37_"+m]
        values.extend(["aux37_"+m, "local49_"+m, "delta_"+m])
    write_csv(pairs[ids + values], dest / "paired_by_seed.csv")
    summary = mean_sd(pairs, keys, values, requested_seeds)
    write_csv(summary, dest / "comparison_mean_sd.csv")
    pcc = pairs[ids + ["aux37_primary_pcc", "local49_primary_pcc", "delta_primary_pcc"]].rename(
        columns={"aux37_primary_pcc": "aux37_pcc", "local49_primary_pcc": "local49_pcc",
                 "delta_primary_pcc": "local49_minus_aux37"})
    write_csv(pcc, dest / "ablation_pcc_by_seed.csv")
    write_csv(mean_sd(pcc, keys, ["aux37_pcc", "local49_pcc", "local49_minus_aux37"], requested_seeds),
              dest / "ablation_pcc_mean_sd.csv")
    return summary
