"""Score the ten external runs with paired whole-protein resampling."""
import json

import numpy as np
import pandas as pd

from fetch_catalog import HERE, read_json, sha
from run_ten_seeds import OUT, SITE_KEYS, JOBS, checkpoint, read_checkpoint
from score_external import MODELS, aggregate, interval, mean_finite, protein_stats
from pipeline import common as c, repeated as r


METRICS = ("mean_protein_pcc","pooled_pcc","rmse_A2","mae_A2")
STAT_COLS = "n y p yy pp yp sse sae pcc rmse_A2 mae_A2".split()


def summarize(draws_by_seed):
    """Column zero is the observed test set. Each other column is one paired resample."""
    summary = {}
    for metric in METRICS:
        observed_and_boot = np.stack([v[metric] for v in draws_by_seed])
        over_seeds = observed_and_boot.mean(axis=0)
        observed = observed_and_boot[:,0]
        summary[metric+"_mean"] = over_seeds[0]
        summary[metric+"_sd"] = (0. if np.all(observed==observed[0]) else observed.std(ddof=1))
        summary[metric+"_lo"],summary[metric+"_hi"] = interval(over_seeds[1:])
    return summary


def main():
    run = read_json(OUT/"run.json")
    source = HERE/"results/scored_residues.csv.gz"
    pilot = read_json(HERE/"results/evaluation.json")
    if sha(source)!=pilot["sha256"][source.name] or run["cohort_lock_sha256"]!=sha(HERE/"cohort_lock.json"):
        raise ValueError("Pilot scores or external cohort changed")
    raw = pd.read_csv(source,keep_default_na=False,float_precision="round_trip")
    order = pd.read_csv(HERE/"results/predictions.csv.gz",usecols=SITE_KEYS,keep_default_na=False)
    if not raw[SITE_KEYS].equals(order[SITE_KEYS]) or raw[SITE_KEYS].duplicated().any():
        raise ValueError("External site order changed")
    valid = raw.valid_target.to_numpy(dtype=bool)
    kept = raw.loc[valid].reset_index(drop=True)
    if len(kept)!=pilot["scored_sites"] or len(raw)!=run["test_rows"]:
        raise ValueError("Target coverage mismatch")
    y = kept.experimental_B.to_numpy()
    ids = pd.read_csv(HERE/"cohort.csv").pdb.tolist()
    groups = [np.flatnonzero(kept.pdb.to_numpy()==p) for p in ids]
    rng = np.random.default_rng(2025)
    draws = np.vstack([np.arange(len(ids)),rng.integers(0,len(ids),size=(10000,len(ids)))])
    all_methods = {m:[] for m in MODELS}
    all_pairs = {"RF":[],"GBDT":[]}
    seed_rows, pair_rows, protein_rows, residue_rows = [], [], [], []
    for seed in run["seeds"]:
        stats_by_method = {}
        residues = raw[["pdb","chain","seq_id","auth_chain","auth_seq_id","ins_code",
                        "residue","alt","atom_id","experimental_B","valid_target"]].copy()
        residues.insert(0,"seed",seed)
        for name in MODELS:
            if name == "Train_mean":
                pred = np.full(len(raw),run["training_mean"])
            else:
                bank,model = name.split("_")
                pred = read_checkpoint((seed,bank,model),run)
            if seed == 0:
                np.testing.assert_array_equal(pred,raw[name].to_numpy())
            residues[name] = pred
            p = pred[valid]
            stats = pd.DataFrame([protein_stats(y[ix],p[ix]) for ix in groups],columns=STAT_COLS,index=ids)
            stats_by_method[name] = stats
            scores = aggregate(stats,draws,name=="Train_mean")
            all_methods[name].append(scores)
            seed_rows.append(dict(seed=seed,model=name,proteins=len(ids),residues=len(y),
                                  defined_pcc=int(stats.pcc.notna().sum()),**{m:scores[m][0] for m in METRICS}))
            protein_rows.append(stats[["n","pcc","rmse_A2","mae_A2"]].rename_axis("pdb").reset_index().assign(
                seed=seed,model=name))
        residue_rows.append(residues)
        for model in all_pairs:
            local,glob = "Local_"+model,"Global_"+model
            paired_pcc = (stats_by_method[local].pcc-stats_by_method[glob].pcc).to_numpy()
            paired = {m:all_methods[local][-1][m]-all_methods[glob][-1][m] for m in METRICS}
            paired["mean_protein_pcc"] = mean_finite(paired_pcc[draws],axis=1)
            all_pairs[model].append(paired)
            pair_rows.append(dict(seed=seed,model=model,higher_pcc_proteins=int((paired_pcc>0).sum()),
                                  defined_pairs=int(np.isfinite(paired_pcc).sum()),
                                  **{m:paired[m][0] for m in METRICS}))

    summary = pd.DataFrame([dict(model=name,n_seeds=len(run["seeds"]),**summarize(draws_by_seed))
                            for name,draws_by_seed in all_methods.items()])
    paired_summary = pd.DataFrame([dict(model=name,n_seeds=len(run["seeds"]),
                                        positive_seeds=sum(int(s["mean_protein_pcc"][0]>0) for s in draws_by_seed),
                                        **summarize(draws_by_seed)) for name,draws_by_seed in all_pairs.items()])
    by_seed = pd.DataFrame(seed_rows)
    pilot_summary = pd.read_csv(HERE/"results/summary.csv").set_index("model")
    for row in by_seed[by_seed.seed==0].itertuples():
        np.testing.assert_allclose([getattr(row,m) for m in METRICS],pilot_summary.loc[row.model,list(METRICS)],
                                   atol=1e-12,rtol=0,equal_nan=True)
    tables = {"by_seed.csv":by_seed, "paired_by_seed.csv":pd.DataFrame(pair_rows),
              "summary.csv":summary,"paired.csv":paired_summary,"per_protein_by_seed.csv":pd.concat(protein_rows)}
    for name, frame in tables.items():
        r.write_csv(frame,OUT/name)
    preds = OUT/"residue_predictions.csv.gz"
    tmp = preds.with_suffix(".part")
    pd.concat(residue_rows,ignore_index=True).to_csv(tmp,index=False,compression={"method":"gzip","mtime":0})
    tmp.replace(preds)
    c.save_json(OUT/"validation.json",dict(fits=len(JOBS),imported_seed_zero=4,new_fits=36,
               seeds=run["seeds"],test_proteins=len(ids),scored_residues=len(y),
               predicted_residue_rows=len(raw)*len(run["seeds"]),bootstrap_draws=len(draws)-1,
               bootstrap_seed=2025,seed_sd_ddof=1, run_sha256=sha(OUT/"run.json"),
               pilot_scored_residues_sha256=sha(source),
               checkpoint_sha256={str(checkpoint(j).relative_to(OUT).as_posix()):sha(checkpoint(j)) for j in JOBS},
               sha256={key:sha(OUT/key) for key in [*tables,preds.name]}))
    print(summary[["model","mean_protein_pcc_mean","mean_protein_pcc_sd","pooled_pcc_mean","rmse_A2_mean","mae_A2_mean"]].to_string(index=False))
    print(paired_summary[["model","positive_seeds","mean_protein_pcc_mean","mean_protein_pcc_sd",
                          "mean_protein_pcc_lo","mean_protein_pcc_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
