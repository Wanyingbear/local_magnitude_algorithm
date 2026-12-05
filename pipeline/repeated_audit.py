"""Audit actual held-out predictions and score each seed before averaging."""
import argparse
import json

import numpy as np
import pandas as pd

from . import common as c
from . import repeated as r
from .repeated_task2 import Experiment, Fold, checkpoint


def archive_seed_zero(ctx):
    """Verify the separate historical one-seed baseline when the archive is available."""
    if not (c.CACHE / "task2").is_dir():
        return
    old = pd.read_csv(c.RESULTS / "task2_metrics.csv").set_index(["protocol", "model", "case"])
    records = []
    for protocol in r.PROTOCOLS:
        for model in r.MODELS:
            for case in (r.LOCAL,):
                _, method = r.CASES[case]
                archived_case = method + "49"
                pred = np.full(len(ctx.y), np.nan)
                coverage = np.zeros(len(ctx.y), dtype=np.int8)
                for number in range(ctx.nfolds(protocol)):
                    job = Fold(0, protocol, model, case, number)
                    path = c.checkpoint_path(protocol, archived_case, model, number)
                    with np.load(path, allow_pickle=False) as z:
                        meta = json.loads(str(z["metadata"].item()))
                        expected = dict(protocol=protocol, model=model, case=archived_case, fold=number,
                                        parameters=ctx.parameters(model, 0),
                                        signature=ctx.signature(case, protocol, model, 0))
                        if any(meta.get(k) != v for k, v in expected.items()):
                            raise ValueError(f"Incorrect archived fold: {path}")
                        idx, baseline = ctx.test(job)
                        np.testing.assert_array_equal(z["test_indices"], idx)
                        np.testing.assert_allclose(float(z["training_mean"]), baseline, atol=1e-12, rtol=1e-12)
                        saved = z["prediction"]
                        if saved.shape != idx.shape:
                            raise ValueError(f"Invalid archive shape: {path}")
                        pred[idx] = saved
                        coverage[idx] += 1
                if not (coverage == 1).all():
                    raise ValueError("Incomplete archived test coverage")
                metrics, _, _ = r.score_predictions(ctx.y, pred, ctx.folds(protocol, 0), ctx.proteins, protocol)
                measured = ["primary_pcc", "rmse", "mae", "pooled_pcc"]
                np.testing.assert_allclose([metrics[k] for k in measured],
                                           old.loc[(protocol, model, archived_case), measured],
                                           atol=1e-10, rtol=1e-10)
                records.append(dict(seed=0, protocol=protocol, model=model, case=case,
                                    source="historical_archive", **metrics))
    r.write_csv(pd.DataFrame(records), r.OUTPUT / "task2" / "historical_seed0_original.csv")


def audit(allow_partial=False, archive=False, required_protocols=None, required_cases=None):
    ctx = Experiment()
    seeds = c.settings()["seeds"]
    scope = r.selection(required_protocols, r.PROTOCOLS)
    scope_cases = r.selection(required_cases, r.PREDICTION_CASES)
    dest = r.OUTPUT / "task2"
    subset_map = c.read_json(c.DATA / "datasets.json")["task2_subsets"]
    records, details, per_protein, subsets, progress = [], [], [], [], []
    environments = set()
    total_checked = imported = 0
    c.save_json(dest / "validation.json", dict(complete=False, status="auditing", seeds=seeds))
    for protocol in r.PROTOCOLS:
        expected = ctx.nfolds(protocol)
        for seed in seeds:
            folds = ctx.folds(protocol, seed)
            for model in r.MODELS:
                for case in r.PREDICTION_CASES:
                    key = dict(seed=seed, protocol=protocol, model=model, case=case)
                    path = checkpoint(Fold(seed, protocol, model, case, 0)).parent
                    files = sorted(path.glob("fold_*.npz")) if path.is_dir() else []
                    progress.append(dict(**key, verified_folds=len(files), expected_folds=expected))
                    if not files:
                        continue
                    pred = np.full(len(ctx.y), np.nan)
                    baseline = np.full(len(ctx.y), np.nan)
                    covered = np.zeros(len(ctx.y), dtype=bool)
                    for file in files:
                        number = int(file.stem.removeprefix("fold_"))
                        job = Fold(seed, protocol, model, case, number)
                        if not 0 <= number < expected or file != checkpoint(job):
                            raise ValueError(f"Unexpected checkpoint: {file}")
                        idx, values, mu, meta = ctx.read(job)
                        if covered[idx].any():
                            raise ValueError(f"Repeated test rows: {file}")
                        covered[idx] = True
                        pred[idx], baseline[idx] = values, mu
                        environments.add(json.dumps(meta["environment"], sort_keys=True))
                        imported += meta["origin"] == "verified_seed0_refit"
                        total_checked += 1
                    if len(files) != expected:
                        continue
                    if not covered.all():
                        raise ValueError(f"Incomplete coverage: {key}")
                    measured, per_fold, per = r.score_predictions(ctx.y, pred, folds, ctx.proteins, protocol)
                    b = c.metrics(ctx.y, baseline)
                    records.append(dict(**key, **measured, baseline_rmse=b["rmse"], baseline_mae=b["mae"]))
                    details.append(per_fold.assign(**key))
                    per_protein.append(per.assign(**key))
                    if protocol == "lopo":
                        for name, ids in subset_map.items():
                            sample = per[per.protein.isin(ids)]
                            subsets.append(dict(**key, subset=name, proteins=len(sample),
                                                mean_protein_pcc=sample.pcc.mean()))
    if len(environments) > 1:
        raise ValueError("Different training software/platforms found across checkpoints. "
                         "Keep an independent result directory for each training environment.")
    prog = pd.DataFrame(progress)
    r.write_csv(prog, dest / "progress.csv")
    for name, frames, body in [("fold_metrics", details, "fold"), ("per_protein", per_protein, "protein")]:
        frame = (pd.concat(frames, ignore_index=True) if frames else
                 pd.DataFrame(columns=[body, "n", "pcc", "rmse", "mae", "seed", "protocol", "model", "case"]))
        r.write_csv(frame, dest / (name + ".csv"))
    subset_table = pd.DataFrame(subsets, columns=["seed","protocol","model","case","subset","proteins","mean_protein_pcc"])
    r.write_csv(subset_table, dest / "lopo_subsets_by_seed.csv")
    r.write_csv(r.mean_sd(subset_table, ["protocol","model","case","subset"], ["mean_protein_pcc"], seeds),
                dest / "lopo_subsets_mean_sd.csv")
    summary = r.publish("task2", records, seeds)
    expected_total = int(prog.expected_folds.sum())
    complete = total_checked == expected_total
    if archive:
        archive_seed_zero(ctx)
    c.save_json(dest / "validation.json", dict(complete=complete, status="complete" if complete else "partial",
                configured_protocols=list(r.PROTOCOLS), seeds=seeds, expected_folds=expected_total,
                verified_folds=total_checked, verified_seed0_refits=imported,
                complete_ten_seed_pairs=len(summary), expected_ten_seed_pairs=len(r.PROTOCOLS)*len(r.MODELS),
                rows=len(ctx.y), proteins=len(ctx.proteins), training_environments=[json.loads(e) for e in environments],
                coverage_rule="every target exactly once per completed seed/model/case/protocol",
                historical_folds_in_ten_seed_results=0))
    print(f"Task 2: verified {total_checked}/{expected_total} folds; "
          f"{len(summary)}/6 complete ten-seed Local49 vs Aux37 comparisons.", flush=True)
    selected = prog[prog.protocol.isin(scope) & prog["case"].isin(scope_cases)]
    if not allow_partial and (selected.verified_folds != selected.expected_folds).any():
        raise RuntimeError(f"Incomplete requested protocols {scope} and inputs {scope_cases}. See {dest/'progress.csv'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--archive", action="store_true", help="Also verify historical seed-0 original configurations")
    parser.add_argument("--protocols", nargs="+", choices=r.PROTOCOLS)
    parser.add_argument("--cases", nargs="+", choices=r.PREDICTION_CASES,
                        help="Require full coverage for these inputs; all available predictions are reported")
    args = parser.parse_args()
    return audit(args.allow_partial, args.archive, args.protocols, args.cases)


if __name__ == "__main__":
    main()
