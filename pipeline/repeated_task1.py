"""Task 1 OLS on ten shuffled protein partitions and deterministic LOPO."""
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from threadpoolctl import threadpool_limits

from . import common as c
from . import repeated as r


def predict_ols(x_train, y_train, x_test):
    center = x_train.mean(axis=0)
    scale = np.linalg.norm(x_train - center, axis=0)
    keep = scale > 1e-12
    train = (x_train[:, keep] - center[keep]) / scale[keep]
    coef, _, _, _ = lstsq(train, y_train - y_train.mean(), cond=1e-10)
    return ((x_test[:, keep] - center[keep]) / scale[keep]) @ coef + y_train.mean()


def evaluate():
    root = c.ROOT / "matched_alpha"
    prep = c.read_json(root / "preparation.json")
    if c.sha(root / "task1_rows.npz") != prep["task1_rows_sha256"]:
        raise ValueError("Task 1 targets or row identities changed")
    with np.load(root / "task1_rows.npz", allow_pickle=False) as data:
        y, groups = data["y"], data["groups"]
    seeds = c.settings()["seeds"]
    proteins = r.protein_indices(groups)
    dest = r.OUTPUT / "task1"
    meta = c.read_json(c.DATA / "datasets.json")
    records, fold_frames, protein_frames, subset_rows = [], [], [], []
    count = 0
    for protocol in ("protein_cv", "lopo"):
        actual_seeds = seeds if protocol == "protein_cv" else [seeds[0]]
        for seed in actual_seeds:
            ids = r.fold_ids(groups, protocol, seed)
            if protocol == "lopo":
                assert all(np.unique(ids[ix]).size == 1 for ix in proteins.values())
            oof = {"fold": ids}
            for case, (bank, method) in r.CASES.items():
                x = r.feature_matrix("task1", case, prep)
                pred = np.full(len(y), np.nan)
                for fold in range(int(ids.max()) + 1):
                    test = ids == fold
                    pred[test] = predict_ols(x[~test], y[~test], x[test])
                    count += 1
                oof[case] = pred
                old = root / bank / "task1_predictions.npz"
                if (seed == 0 or protocol == "lopo") and old.exists():
                    with np.load(old, allow_pickle=False) as z:
                        np.testing.assert_array_equal(ids, z[protocol + "_fold"])
                        np.testing.assert_allclose(pred, z[f"{protocol}_{method}"], atol=1e-7, rtol=1e-8)
                score, folds, per = r.score_predictions(y, pred, ids, proteins, protocol)
                # A fixed LOPO partition and OLS are independent of every RNG.
                labels = seeds if protocol == "lopo" else [seed]
                for label in labels:
                    key = dict(protocol=protocol, model="OLS", case=case, seed=label)
                    records.append(dict(**key, **score))
                    fold_frames.append(folds.assign(**key))
                    protein_frames.append(per.assign(**key))
                    for subset, names in meta["task1_subsets"].items():
                        sample = per[per.protein.isin(names)]
                        subset_rows.append(dict(**key, subset=subset, proteins=len(sample),
                                                mean_protein_pcc=sample.pcc.mean(),
                                                rmse=np.sqrt(np.average(sample.rmse**2, weights=sample.n)),
                                                mae=np.average(sample.mae, weights=sample.n)))
            name = "deterministic" if protocol == "lopo" else f"seed_{seed:02d}"
            c.save_npz(dest / "predictions" / protocol / (name + ".npz"), **oof)
            print(f"Task 1 {protocol} {name} complete", flush=True)
    r.write_csv(pd.concat(fold_frames, ignore_index=True), dest / "fold_metrics.csv")
    r.write_csv(pd.concat(protein_frames, ignore_index=True), dest / "per_protein.csv")
    subsets = pd.DataFrame(subset_rows)
    r.write_csv(subsets, dest / "subsets_by_seed.csv")
    r.write_csv(r.mean_sd(subsets, ["protocol", "model", "case", "subset"],
                          ["mean_protein_pcc", "rmse", "mae"], seeds), dest / "subsets_mean_sd.csv")
    summary = r.publish("task1", records, seeds)
    if len(summary) != 2 * len(r.CASES) * len(seeds):
        raise ValueError("Incomplete Task 1 seed coverage")
    c.save_json(dest / "validation.json", dict(complete=True, seeds=seeds, rows=len(y),
                proteins=len(proteins), actual_ols_fits=count, lopo_distinct_partitions=1,
                lopo_distinct_fits_per_case=len(proteins), exact_test_coverage=True,
                protein_overlap=0, input_sha256=prep["task1_rows_sha256"], environment=c.environment()))
    return summary


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with threadpool_limits(limits=1):
        return evaluate()


if __name__ == "__main__":
    main()
