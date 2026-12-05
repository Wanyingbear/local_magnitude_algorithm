"""Repeat the frozen geometry-only external experiment for estimator seeds 0–9."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

from filelock import FileLock
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fetch_catalog import HERE, read_json, sha
sys.path.insert(0, str(HERE.parent))
from algorithms.local_ca_regular import local_ca_regular
from pipeline import common as c, repeated as r
from pipeline.round2 import matched_global


OUT = HERE / "ten_seeds"
JOBS = [(seed, bank, model) for seed in range(10)
        for bank in ("Global","Local") for model in ("RF","GBDT")]
SITE_KEYS = ["pdb","chain","seq_id","atom_id"]


def inputs():
    trained = read_json(HERE / "models/training.json")
    cohort_lock = read_json(HERE / "cohort_lock.json")
    pilot = read_json(HERE / "results/prediction_lock.json")
    if (sha(HERE/"models/training.json") != cohort_lock["frozen_model_manifest_sha256"]
            or pilot["training_sha256"] != cohort_lock["frozen_model_manifest_sha256"]
            or pilot["cohort_sha256"] != sha(HERE/"cohort_lock.json")
            or c.environment() != trained["environment"]):
        raise ValueError("Training, cohort or runtime differs from the frozen pilot")
    for name, digest in cohort_lock["input_sha256"].items():
        if sha(HERE/name) != digest:
            raise ValueError(f"Frozen cohort file changed: {name}")
    data = c.dataset()
    if (c.sha(c.DATA/"task2.npz") != trained["data_sha256"]
            or sorted(set(data["groups"])) != trained["prediction_ids"]
            or len(data["y"]) != trained["training_rows"]
            or any(c.model_spec(model,0)!=trained["settings"][model] for model in ("RF","GBDT"))):
        raise ValueError("Training inputs or hyperparameters differ from the pilot")
    prep = c.read_json(c.ROOT/"matched_alpha/preparation.json")
    train = {"Local":np.ascontiguousarray(r.feature_matrix("task2",r.LOCAL,prep)[:,:12]),
             "Global":np.load(c.ROOT/"results/round2_protein_cv/global12.npy")}
    for k,x in train.items():
        if c.array_hash(x)!=trained["bank_sha256"][k]:
            raise ValueError(f"Training bank changed: {k}")

    sites = pd.read_csv(HERE/"test_sites.csv.gz",keep_default_na=False)
    cohort = pd.read_csv(HERE/"cohort.csv")
    test = {k:[] for k in train}
    for entry in cohort.itertuples():
        where = sites.loc[sites.pdb == entry.pdb]
        xyz = where[["x","y","z"]].to_numpy()
        if len(xyz)!=entry.residues or entry.pdb in trained["excluded_ids"]:
            raise ValueError("External residue count or development exclusion failed")
        alphas = tuple(trained["alphas"])
        test["Local"].append(local_ca_regular(xyz,k=trained["k"],alphas=alphas))
        test["Global"].append(matched_global(xyz,alphas)[0])
    test = {k:np.array(np.concatenate(v),dtype=np.float32,order="C") for k,v in test.items()}
    if list(sites.pdb.drop_duplicates())!=list(cohort.pdb):
        raise ValueError("Test proteins are no longer in the archived order")
    if sha(HERE/"results/predictions.csv.gz")!=pilot["predictions_sha256"]:
        raise ValueError("Seed-zero predictions changed")
    original = pd.read_csv(HERE/"results/predictions.csv.gz",float_precision="round_trip",keep_default_na=False)
    if not original[SITE_KEYS].equals(sites[SITE_KEYS]) or len(sites)!=pilot["rows"]:
        raise ValueError("External residue alignment failed")
    for bank in train:
        for model in ("RF","GBDT"):
            name = f"{bank}_{model}"
            saved = HERE/"models"/(name+".joblib")
            if sha(saved)!=trained["model_sha256"][saved.name]:
                raise ValueError(f"Seed-zero model hash mismatch: {name}")
            prediction = joblib.load(saved).predict(test[bank])
            np.testing.assert_allclose(prediction,original[name],rtol=0,atol=1e-11)

    run = dict(seeds=list(range(10)), cohort_lock_sha256=pilot["cohort_sha256"],
               pilot_training_sha256=pilot["training_sha256"], seed_zero_predictions_sha256=pilot["predictions_sha256"],
               extension_protocol_sha256=sha(OUT/"protocol.md"), train_bank_sha256=trained["bank_sha256"],
               evaluation_bank_sha256={k:c.array_hash(v) for k,v in test.items()},
               training_proteins=len(trained["prediction_ids"]), training_rows=len(data["y"]),
               test_proteins=len(cohort), test_rows=len(sites), training_mean=float(data["y"].mean()),
               settings_seed_zero=trained["settings"], environment=c.environment())
    return run, data["y"], train, test, original


def checkpoint(job):
    seed, bank, model = job
    return OUT/"predictions"/f"seed_{seed:02d}"/f"{bank}_{model}.npz"


def read_checkpoint(job, run):
    seed,bank,model = job
    with np.load(checkpoint(job),allow_pickle=False) as z:
        pred = z["prediction"]
        meta = json.loads(str(z["metadata"].item()))
    if (meta["run_signature"]!=c.signature(run) or meta["seed"]!=seed or meta["bank"]!=bank
            or meta["model"]!=model or meta["parameters"]!=c.model_spec(model,seed)
            or pred.shape!=(run["test_rows"],) or not np.isfinite(pred).all()
            or meta["prediction_sha256"]!=c.array_hash(pred)):
        raise ValueError(f"Invalid checkpoint: {job}")
    return pred


def main():
    with threadpool_limits(limits=1), FileLock(str(OUT/"training.lock"),timeout=0):
        run, y, train, test, original = inputs()
        manifest = OUT/"run.json"
        if manifest.exists() and read_json(manifest)!=run:
            raise ValueError("Existing output belongs to a different run")
        c.save_json(manifest,run)
        signature = c.signature(run)

        def fit(job):
            seed,bank,model = job
            start = time.monotonic()
            path = checkpoint(job)
            if path.exists():
                read_checkpoint(job,run)
                return job
            if seed == 0:
                prediction = original[f"{bank}_{model}"].to_numpy()
            else:
                fitted = c.make_model(model,seed)
                if model == "RF":
                    fitted.set_params(n_jobs=3)
                fitted.fit(train[bank],y)
                if model == "RF":
                    fitted.set_params(n_jobs=1)
                prediction = fitted.predict(test[bank])
            meta = dict(run_signature=signature,seed=seed,bank=bank,model=model,
                        parameters=c.model_spec(model,seed), prediction_sha256=c.array_hash(prediction),
                        origin="archived seed zero" if seed==0 else "full training cohort refit",
                        elapsed_seconds=round(time.monotonic()-start,3))
            c.save_npz(path,prediction=prediction,metadata=np.array(json.dumps(meta)))
            read_checkpoint(job,run)
            return job

        for job in JOBS[:4]:
            fit(job)
        print("4/40 seed-zero predictions verified against the original models",flush=True)
        with ThreadPoolExecutor(max_workers=4) as forests, ThreadPoolExecutor(max_workers=6) as boosts:
            tasks = [(forests if job[2]=="RF" else boosts).submit(fit, job) for job in JOBS[4:]]
            for done, task in enumerate(as_completed(tasks),5):
                print(f"{done}/40  {task.result()}",flush=True)


if __name__ == "__main__":
    main()
