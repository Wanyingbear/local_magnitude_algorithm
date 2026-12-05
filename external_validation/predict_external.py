"""Predict from the frozen C-alpha coordinates and models, without reading labels."""
from datetime import datetime, timezone
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fetch_catalog import HERE, read_json, sha, write_json
sys.path.insert(0, str(HERE.parent))
from algorithms.local_ca_regular import local_ca_regular
from pipeline.round2 import matched_global


def main():
    lock = read_json(HERE/"cohort_lock.json")
    training = read_json(HERE/"models/training.json")
    if sha(HERE/"models/training.json") != lock["frozen_model_manifest_sha256"]:
        raise ValueError("Model manifest differs from the one frozen before cohort selection")
    for name, expected in lock["input_sha256"].items():
        if sha(HERE/name) != expected:
            raise ValueError(f"Locked external input changed: {name}")
    if training["protocol_sha256"] != lock["input_sha256"]["protocol.md"]:
        raise ValueError("Training and cohort selection protocols differ")
    sites = pd.read_csv(HERE/"test_sites.csv.gz", keep_default_na=False)
    cohort = pd.read_csv(HERE/"cohort.csv")
    if set(sites.pdb) != set(cohort.pdb) or set(sites.pdb) & set(training["excluded_ids"]):
        raise ValueError("Unexpected test cohort or PDB overlap")
    rows = []
    models = {}
    for filename, expected in training["model_sha256"].items():
        path = HERE/"models"/filename
        if sha(path) != expected:
            raise ValueError(f"Frozen model changed: {filename}")
        models[path.stem] = joblib.load(path)
    with threadpool_limits(limits=1):
        for entry in cohort.itertuples():
            group = sites.loc[sites.pdb == entry.pdb]
            if len(group) != entry.residues or group.atom_id.duplicated().any():
                raise ValueError("Residue alignment error")
            xyz = group[["x","y","z"]].to_numpy()
            alphas = tuple(training["alphas"])
            features = {"Local":local_ca_regular(xyz,k=training["k"],alphas=alphas),
                        "Global":matched_global(xyz,alphas)[0]}
            out = group[["pdb","chain","seq_id","auth_chain","auth_seq_id","ins_code",
                         "residue","alt","atom_id"]].copy()
            out["Train_mean"] = training["training_mean"]
            for name, model in models.items():
                x = np.asarray(features[name.split("_")[0]],dtype=np.float32)
                pred = model.predict(x)
                if pred.shape != (len(group),) or not np.isfinite(pred).all():
                    raise ValueError(f"Incomplete predictions for {entry.pdb}")
                out[name] = pred
            rows.append(out)
    dest = HERE/"results"
    dest.mkdir(exist_ok=True)
    result = dest/"predictions.csv.gz"
    pd.concat(rows, ignore_index=True).to_csv(result,index=False)
    write_json(dest/"prediction_lock.json", dict(
        written_utc=datetime.now(timezone.utc).isoformat(), rows=len(sites), proteins=len(cohort),
        predictions_sha256=sha(result), cohort_sha256=sha(HERE/"cohort_lock.json"),
        training_sha256=sha(HERE/"models/training.json")))
    print(f"Saved predictions for {len(sites)} residues in {len(cohort)} proteins.")


if __name__ == "__main__":
    main()
