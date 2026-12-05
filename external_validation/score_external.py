"""Unblind the deposited B factors after verifying saved external predictions."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fetch_catalog import HERE, SOURCE, read_json, sha, write_json
from select_cohort import mmcif

DEST = HERE/"results"
MODELS = ["Train_mean","Global_RF","Local_RF","Global_GBDT","Local_GBDT"]


def join_observations():
    lock = read_json(DEST/"prediction_lock.json")
    predicted = DEST/"predictions.csv.gz"
    if (lock["predictions_sha256"] != sha(predicted) or lock["cohort_sha256"] != sha(HERE/"cohort_lock.json")
            or lock["training_sha256"] != sha(HERE/"models/training.json")):
        raise ValueError("Frozen predictions, cohort or training changed")
    pred = pd.read_csv(predicted,keep_default_na=False,float_precision="round_trip")
    cohort = pd.read_csv(HERE/"cohort.csv")
    joined = []
    for entry in cohort.itertuples():
        path = SOURCE/"structures"/f"{entry.pdb}.cif.gz"
        if sha(path) != entry.structure_sha256:
            raise ValueError(f"Structure snapshot changed: {entry.pdb}")
        cif = mmcif(path)
        atom_ids = {int(serial):i for i,serial in enumerate(cif["_atom_site.id"])}
        frame = pred.loc[pred.pdb == entry.pdb].copy()
        idx = [atom_ids[i] for i in frame.atom_id]
        if (len(idx) != entry.residues or any(cif["_atom_site.label_atom_id"][i]!="CA" for i in idx)
                or [int(cif["_atom_site.label_seq_id"][i]) for i in idx]!=frame.seq_id.tolist()
                or [cif["_atom_site.label_asym_id"][i] for i in idx]!=frame.chain.tolist()):
            raise ValueError(f"Atom alignment failed for {entry.pdb}")
        target = pd.to_numeric([cif["_atom_site.B_iso_or_equiv"][i] for i in idx],errors="coerce")
        frame["experimental_B"] = target
        frame["valid_target"] = np.isfinite(target) & (target>0)
        joined.append(frame)
    labels = pd.concat(joined,ignore_index=True)
    coords = pd.read_csv(HERE/"test_sites.csv.gz",usecols=["pdb","atom_id","x","y","z"],float_precision="round_trip")
    labels = labels.merge(coords,on=["pdb","atom_id"],validate="one_to_one",how="left")
    if not np.isfinite(labels[["x","y","z"]].to_numpy()).all():
        raise ValueError("Missing coordinates after matching predictions and observations")
    return labels, cohort.pdb.tolist()


def protein_stats(y, p):
    n = len(y)
    if not n:
        return [0]*8 + [np.nan,np.nan,np.nan]
    error = p-y
    pcc = (np.corrcoef(y,p)[0,1] if n>=2 and np.ptp(y)>1e-12 and np.ptp(p)>1e-12 else np.nan)
    return [n,y.sum(),p.sum(),y@y,p@p,y@p,error@error,np.abs(error).sum(),
            pcc,np.sqrt(np.mean(error**2)),np.mean(np.abs(error))]


def mean_finite(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values,axis=axis),count,out=np.full(np.shape(count),np.nan),where=count>0)


def aggregate(stats, draws, constant):
    values = stats[["n","y","p","yy","pp","yp","sse","sae"]].to_numpy()
    n,y,p,yy,pp,yp,sse,sae = values[draws].sum(axis=1).T
    vx,vy = np.maximum(pp-p*p/n,0),np.maximum(yy-y*y/n,0)
    den = np.sqrt(vx*vy)
    pooled = np.full(len(draws),np.nan)
    if not constant:
        np.divide(yp-y*p/n,den,out=pooled,where=den>0)
    return {"mean_protein_pcc":mean_finite(stats.pcc.to_numpy()[draws],1),
            "pooled_pcc":pooled, "rmse_A2":np.sqrt(sse/n), "mae_A2":sae/n}


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)


def main():
    raw, ids = join_observations()
    raw.to_csv(DEST/"scored_residues.csv.gz",index=False)
    kept = raw[raw.valid_target]
    if kept.empty:
        raise ValueError("External structures have no usable experimental labels")
    observed_ids = np.arange(len(ids))[None,:]
    bootstrap = np.random.default_rng(2025).integers(0,len(ids),size=(10000,len(ids)))
    draws = np.vstack([observed_ids,bootstrap])
    per_protein, summary, paired = [], [], []
    samples, per_method = {}, {}
    for method in MODELS:
        records = []
        for pdb in ids:
            g = kept[kept.pdb==pdb]
            records.append(protein_stats(g.experimental_B.to_numpy(),g[method].to_numpy()))
        stats = pd.DataFrame(records,columns="n y p yy pp yp sse sae pcc rmse_A2 mae_A2".split(),index=ids)
        per_method[method] = stats.pcc.to_numpy()
        per_protein.append(stats[["n","pcc","rmse_A2","mae_A2"]].assign(model=method).rename_axis("pdb").reset_index())
        samples[method] = aggregate(stats,draws,method=="Train_mean")
        out = dict(model=method, scored_residues=len(kept), test_proteins=len(ids), defined_pcc=int(stats.pcc.notna().sum()))
        for metric,values in samples[method].items():
            out[metric] = values[0]
            out[metric+"_lo"],out[metric+"_hi"] = interval(values[1:])
        summary.append(out)
    for estimator in ("RF","GBDT"):
        local,glob = "Local_"+estimator,"Global_"+estimator
        individual = per_method[local]-per_method[glob]
        record = dict(estimator=estimator, comparison="Local minus Global",
                      higher_pcc_proteins=int((individual>0).sum()), defined_pcc=int(np.isfinite(individual).sum()))
        for metric in samples[local]:
            values = (mean_finite(individual[draws],1) if metric=="mean_protein_pcc"
                      else samples[local][metric]-samples[glob][metric])
            record[metric] = values[0]
            record[metric+"_lo"],record[metric+"_hi"] = interval(values[1:])
        paired.append(record)
    pd.concat(per_protein,ignore_index=True).to_csv(DEST/"per_protein.csv",index=False)
    pd.DataFrame(summary).to_csv(DEST/"summary.csv",index=False)
    pd.DataFrame(paired).to_csv(DEST/"paired.csv",index=False)
    write_json(DEST/"evaluation.json",dict(scored_utc=datetime.now(timezone.utc).isoformat(),
               total_sites=len(raw), scored_sites=len(kept), excluded_missing_or_nonpositive=len(raw)-len(kept),
               proteins=len(ids),bootstrap_draws=10000,bootstrap_seed=2025,training_seed=0,
               sha256={f:sha(DEST/f) for f in ("prediction_lock.json","scored_residues.csv.gz","per_protein.csv",
                                                "summary.csv","paired.csv")}))
    print(pd.DataFrame(summary)[["model","defined_pcc","mean_protein_pcc","pooled_pcc","rmse_A2","mae_A2"]].to_string(index=False))
    print(pd.DataFrame(paired)[["estimator","mean_protein_pcc","mean_protein_pcc_lo","mean_protein_pcc_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
