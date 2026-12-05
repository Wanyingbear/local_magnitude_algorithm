"""Audit the archived errors and score matched whole-protein out-of-fold predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import common as c
from . import repeated as r
from .repeated_task2 import Fold, checkpoint
from .round2 import CASES, CHECKPOINTS, DEST, MODELS, PROTOCOL, MatchedExperiment


SEEDS = list(range(10))
BOOT_SEED = 2026
REPLICATES = 10_000
MEASURES = ["primary_pcc", "rmse", "mae", "baseline_rmse", "baseline_mae"]
CONTRASTS = ((r.LOCAL, "global49"), ("local12", "global12"),
             (r.LOCAL, r.AUX_ONLY), ("global49", r.AUX_ONLY))
ARCHIVE = c.ROOT.parent / "lm_ten_seeds" / "task2"
LEGACY = c.ROOT.parent / "local_magnitude_original"


def protein_draws(proteins):
    rng = np.random.default_rng(BOOT_SEED)
    return rng.multinomial(proteins, np.full(proteins, 1.0 / proteins),
                           size=REPLICATES).astype(float)


def audit_archive(archive):
    valid = c.read_json(archive / "validation.json")
    data = c.dataset()
    y, groups = data["y"], data["groups"]
    proteins = r.protein_indices(groups)
    folds = pd.read_csv(archive / "fold_metrics.csv")
    runs = pd.read_csv(archive / "by_seed.csv")
    per = pd.read_csv(archive / "per_protein.csv")
    keys = ["protocol", "model", "case", "seed"]
    expected = pd.MultiIndex.from_product(
        [r.PROTOCOLS, MODELS, (r.LOCAL, r.AUX_ONLY), SEEDS], names=keys)
    expected_folds = 2 * 2 * len(SEEDS) * (10 + 10 + len(proteins))
    if (not valid["complete"] or valid["verified_folds"] != expected_folds or
            len(folds) != expected_folds or folds.duplicated(keys + ["fold"]).any()
            or per.duplicated(keys + ["protein"]).any() or len(per) != len(expected) * len(proteins)
            or not runs.set_index(keys).index.sort_values().equals(expected.sort_values())):
        raise ValueError("Incomplete or duplicate archived results")
    fold_rows = folds.groupby(keys)
    protein_rows = per.groupby(keys)
    run_index = runs.set_index(keys)
    for protocol in r.PROTOCOLS:
        for seed in SEEDS:
            fid = r.fold_ids(groups, protocol, seed)
            nfolds = int(fid.max()) + 1
            counts = np.bincount(fid)
            sums = np.bincount(fid, weights=y)
            baseline = ((y.sum() - sums) / (len(y) - counts))[fid]
            base = c.metrics(y, baseline)
            for model in MODELS:
                for case in (r.LOCAL, r.AUX_ONLY):
                    key = (protocol, model, case, seed)
                    f = fold_rows.get_group(key).sort_values("fold")
                    p = protein_rows.get_group(key)
                    np.testing.assert_array_equal(f.fold.to_numpy(), np.arange(nfolds))
                    np.testing.assert_array_equal(f.n, counts)
                    np.testing.assert_array_equal(p.n, [len(proteins[i]) for i in p.protein])
                    pcc = p.pcc.mean() if protocol == "lopo" else f.pcc.mean()
                    rmse = np.sqrt(np.average(f.rmse**2, weights=f.n))
                    mae = np.average(f.mae, weights=f.n)
                    row = run_index.loc[key]
                    np.testing.assert_allclose(row[MEASURES].to_numpy(dtype=float),
                                               [pcc, rmse, mae, base["rmse"], base["mae"]],
                                               rtol=1e-11, atol=1e-11)
                    if int(row.rows) != len(y) or int(row.proteins) != len(proteins):
                        raise ValueError("Incorrect archived test coverage")
    summary = r.mean_sd(runs, keys[:3], MEASURES, SEEDS)
    recorded = pd.read_csv(archive / "metrics_mean_sd.csv").set_index(keys[:3])
    ref = summary.set_index(keys[:3]).sort_index()
    np.testing.assert_allclose(ref, recorded.loc[ref.index, ref.columns], rtol=1e-11, atol=1e-11)
    r.write_csv(summary, DEST / "archived_metrics.csv")

    # For LOPO the primary statistic is the equally weighted per-protein PCC.
    # The Linux archive contains per-protein scores for the auxiliary contrast.
    paired = []
    weights = protein_draws(len(proteins))
    for model in MODELS:
        scores = per.query("protocol == 'lopo' and model == @model").pivot(
            index="protein", columns=["seed", "case"], values="pcc").reindex(list(proteins))
        estimates = []
        point = []
        for seed in SEEDS:
            cells = scores.loc[:, seed]
            pcc = cells[[r.LOCAL, r.AUX_ONLY]].to_numpy()
            eligible = np.isfinite(pcc)
            denominator = weights @ eligible.astype(float)
            if (denominator <= 0).any():
                raise ValueError("No defined protein PCC for a bootstrap sample")
            boot_means = (weights @ np.where(eligible, pcc, 0)) / denominator
            estimates.append(boot_means[:, 0] - boot_means[:, 1])
            point.append(float(np.nanmean(pcc[:, 0]) - np.nanmean(pcc[:, 1])))
        ci = np.quantile(np.mean(estimates, axis=0), [.025, .975])
        paired.append(dict(protocol="lopo", model=model, first=r.LOCAL, second=r.AUX_ONLY,
                           n_seeds=len(SEEDS), mean=np.mean(point), sd=np.std(point, ddof=1),
                           lower=ci[0], upper=ci[1], replicates=REPLICATES, bootstrap_seed=BOOT_SEED))
    r.write_csv(pd.DataFrame(paired), DEST / "archived_lopo_paired_pcc.csv")
    c.save_json(DEST / "archived_validation.json", dict(complete=True, checked_fold_metrics=len(folds),
                seed_runs=len(runs), proteins=len(proteins), rows=len(y),
                source_environment=valid["training_environments"],
                source_files={p: c.sha(archive / p) for p in
                              ("validation.json", "by_seed.csv", "fold_metrics.csv",
                               "per_protein.csv", "metrics_mean_sd.csv")}))
    print(f"Audited {len(folds)} archived folds, {len(runs)} seed results and all training means.")


def fold_source(job, legacy):
    if checkpoint(job, CHECKPOINTS).is_file():
        return CHECKPOINTS
    if job.case == r.LOCAL:
        return legacy / "cache/k50/ten_seeds"
    if job.case == r.AUX_ONLY:
        return legacy / "results/k50/aux37_ten_seeds/checkpoints"
    return CHECKPOINTS


def read_run(ctx, job, legacy, environments):
    prediction = np.full(len(ctx.y), np.nan)
    baseline = np.full(len(ctx.y), np.nan)
    for i in range(10):
        fold = job._replace(number=i)
        source = fold_source(fold, legacy)
        test, values, mean, meta = ctx.read(fold, source_root=source)
        if np.isfinite(prediction[test]).any():
            raise ValueError("Test residue scored more than once")
        prediction[test], baseline[test] = values, mean
        environments.add(json.dumps(meta["environment"], sort_keys=True))
    if not np.isfinite(prediction).all() or not np.isfinite(baseline).all():
        raise ValueError("A held-out residue has no prediction")
    return prediction, c.metrics(ctx.y, baseline)


def corr_from_moments(shared, predicted):
    n, sy, syy = shared.T
    sp, spp, syp = predicted.T
    cov = syp - sy * sp / n
    denom = (syy - sy**2 / n) * (spp - sp**2 / n)
    if np.any(denom <= 0) or not np.isfinite(denom).all():
        raise ValueError("Undefined test-fold correlation")
    return cov / np.sqrt(denom)


def analyze_protein(legacy, existing_only=False):
    ctx = MatchedExperiment()
    cases = (r.AUX_ONLY, r.LOCAL) if existing_only else CASES
    out = DEST / "existing_protein" if existing_only else DEST
    identifiers, names = pd.factorize(ctx.groups, sort=False)
    weights = protein_draws(len(names))
    y = ctx.y.astype(float)
    def sums(values):
        return np.bincount(identifiers, weights=values, minlength=len(names))
    base_moments = np.column_stack((sums(np.ones(len(y))), sums(y), sums(y*y)))
    _, first_row = np.unique(identifiers, return_index=True)
    records, seed_deltas, fold_data = [], [], []
    environments = set()
    boot = {(model, case): np.zeros(REPLICATES) for model in MODELS for case in cases}
    predictions = None if existing_only else np.empty((len(MODELS), len(cases), len(SEEDS), len(y)))
    for seed_index, seed in enumerate(SEEDS):
        fold_ids = ctx.folds(PROTOCOL, seed)
        protein_folds = fold_ids[first_row]
        np.testing.assert_array_equal(protein_folds[identifiers], fold_ids)
        selections = []
        for f in range(10):
            selected = np.flatnonzero(protein_folds == f)
            counts = weights[:, selected].copy(order="C")
            shared = counts @ base_moments[selected]
            if (shared[:, 0] == 0).any():
                raise ValueError("Empty resampled test fold")
            selections.append((selected, counts, shared))
        for model_index, model in enumerate(MODELS):
            scores = {}
            for case_index, case in enumerate(cases):
                key = dict(protocol=PROTOCOL, seed=seed, model=model, case=case)
                job = Fold(seed, PROTOCOL, model, case, 0)
                pred, base = read_run(ctx, job, legacy, environments)
                if predictions is not None:
                    predictions[model_index, case_index, seed_index] = pred
                score, folds, _ = r.score_predictions(y, pred, fold_ids, ctx.proteins, PROTOCOL)
                fold_data.append(folds.assign(**key))
                scores[case] = score["primary_pcc"]
                records.append(dict(**key, **score, baseline_rmse=base["rmse"], baseline_mae=base["mae"]))
                moments = np.column_stack((sums(pred), sums(pred*pred), sums(y*pred)))
                for i, (idx, counts, shared) in enumerate(selections):
                    plain = corr_from_moments(base_moments[idx].sum(axis=0, keepdims=True),
                                              moments[idx].sum(axis=0, keepdims=True))[0]
                    np.testing.assert_allclose(plain, folds.pcc.iat[i], atol=1e-11, rtol=1e-11)
                    boot[model, case] += corr_from_moments(shared, counts @ moments[idx]) / (10 * len(SEEDS))
            for a, b in CONTRASTS:
                if a in cases and b in cases:
                    seed_deltas.append(dict(model=model, seed=seed, first=a, second=b, delta_pcc=scores[a]-scores[b]))
    if len(environments) != 1:
        raise ValueError(f"Mixed training environments in controlled comparison: {environments}")
    paired = []
    deltas = pd.DataFrame(seed_deltas)
    for (model, a, b), sub in deltas.groupby(["model", "first", "second"], sort=False):
        ci = np.quantile(boot[model, a] - boot[model, b], [.025, .975])
        paired.append(dict(model=model, first=a, second=b, n_seeds=len(SEEDS), mean=sub.delta_pcc.mean(),
                           sd=sub.delta_pcc.std(ddof=1), lower=ci[0], upper=ci[1],
                           replicates=REPLICATES, bootstrap_seed=BOOT_SEED))
    frame = pd.DataFrame(records)
    summary = r.mean_sd(frame, ["protocol", "model", "case"], MEASURES, SEEDS)
    r.write_csv(frame, out / "by_seed.csv")
    r.write_csv(pd.concat(fold_data, ignore_index=True), out / "fold_metrics.csv")
    r.write_csv(summary, out / "metrics_mean_sd.csv")
    r.write_csv(deltas, out / "paired_by_seed.csv")
    r.write_csv(pd.DataFrame(paired), out / "paired_pcc.csv")
    if predictions is not None:
        # The axes and row identities travel with the predictions, including
        # the two previously fitted arms whose checkpoints live in the archive.
        c.save_npz(out / "oof_predictions.npz", prediction=predictions,
                   axes=np.array(["model", "case", "seed", "row"]), models=np.array(MODELS),
                   cases=np.array(cases), seeds=np.array(SEEDS), y=y, groups=ctx.groups,
                   source_rows=ctx.data["source_rows"],
                   fold_ids=np.stack([ctx.folds(PROTOCOL, s) for s in SEEDS]).astype(np.uint8))
    c.save_json(out / "validation.json", dict(complete=True, cases=list(cases), models=MODELS,
                seeds=SEEDS, rows=len(y), proteins=len(names), verified_folds=10 * len(frame),
                input_signatures={key: ctx.inputs[key] for key in cases},
                fold_assignment_hashes={str(s): c.array_hash(ctx.folds(PROTOCOL, s)) for s in SEEDS},
                training_environment=json.loads(next(iter(environments))), bootstrap_seed=BOOT_SEED,
                bootstrap_replicates=REPLICATES, bootstrap_unit="protein, synchronized across seeds and models",
                bootstrap_target="mean across seeds of the mean of ten test-fold PCCs, conditional on saved fits"))
    print(f"Verified and summarized {10 * len(frame)} whole-protein folds. Results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["archive", "existing", "protein"])
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--legacy-root", type=Path, default=LEGACY)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "archive":
            audit_archive(args.archive)
        else:
            analyze_protein(args.legacy_root, existing_only=args.action == "existing")
