"""Train and freeze the four geometry-only models without accessing external data."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pipeline import common as c, repeated as r


def main():
    dest = HERE / "models"
    dest.mkdir(exist_ok=True)
    data = c.dataset()
    prep = c.read_json(c.ROOT / "matched_alpha/preparation.json")
    if c.sha(c.DATA / "task2.npz") != prep["task2_data_sha256"]:
        raise ValueError("Training data fingerprint mismatch")
    local = r.feature_matrix("task2", r.LOCAL, prep)
    folder = c.ROOT / "results/round2_protein_cv"
    meta = c.read_json(folder / "global12.json")
    for source, key in [("xyz","xyz_hash"), ("groups","groups_hash"), ("source_rows","row_hash")]:
        if c.array_hash(data[source]) != meta[key]:
            raise ValueError("Training coordinates or row identity mismatch")
    if c.sha(folder / "global12.npy") != meta["file_hash"] or meta["alphas"] != [.1,.2,.3,.4,.5,.6]:
        raise ValueError("Global bank fingerprint or scales changed")
    banks = {"Local": np.ascontiguousarray(local[:, :12]), "Global": np.load(folder / "global12.npy")}
    y = data["y"]
    ids = set(data["groups"])
    original = set(c.read_json(c.DATA / "datasets.json")["task1_proteins"])
    if len(original) != 364 or len(ids) != 345 or not ids <= original or len(y) != 74527:
        raise ValueError("Development cohort mismatch")
    if any(x.shape != (len(y), 12) or not np.isfinite(x).all() for x in banks.values()):
        raise ValueError("Invalid training features")

    def fit(job):
        bank, estimator = job
        model = c.make_model(estimator, seed=0)
        if estimator == "RF":
            model.set_params(n_jobs=5)
        model.fit(banks[bank], y)
        if estimator == "RF":
            model.set_params(n_jobs=1)
        path = dest / f"{bank}_{estimator}.joblib"
        temporary = path.with_suffix(".part")
        joblib.dump(model, temporary, compress=3)
        temporary.replace(path)
        print(f"Froze {bank} {estimator}", flush=True)
        return path.name, c.sha(path)

    jobs = [(bank, estimator) for bank in banks for estimator in ("RF", "GBDT")]
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(fit, jobs))
    c.save_json(dest / "training.json", dict(
        data_sha256=prep["task2_data_sha256"], prediction_ids=sorted(ids), excluded_ids=sorted(original),
        training_rows=len(y), training_mean=float(y.mean()), seed=0, k=50, alphas=meta["alphas"],
        powers=[1,2], settings={m:c.model_spec(m,0) for m in ("RF","GBDT")},
        bank_sha256={name:c.array_hash(x) for name,x in banks.items()},
        model_sha256=hashes, environment=c.environment(),
        protocol_sha256=hashlib.sha256((HERE/"protocol.md").read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
